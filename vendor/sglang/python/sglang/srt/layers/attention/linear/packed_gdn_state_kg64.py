"""Physically packed checkpoint storage for GDN ReplaySSM checkpoints.

This object owns persistent checkpoint payloads only.  It deliberately has no
BF16 temporal member and does not own the high-precision ReplaySSM rings or an
active compute workspace.
"""

from __future__ import annotations

from typing import Any

import torch

from sglang.srt.layers.attention.fla.replayssm_state_codec import (
    QuantizedState,
    ReplaySSMStateCodec,
)


class PackedGDNState:
    """Layer/slot indexed authoritative packed checkpoint payload.

    The logical state remains ``[HV, V, K]``.  K-axis codecs keep that layout
    in storage; V-axis codecs move V to the contiguous quantization axis.  No
    BF16 persistent temporal tensor is allocated in either case.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        num_slots: int,
        num_value_heads: int,
        value_dim: int,
        key_dim: int,
        device: torch.device | str,
        mode: str = "int4-kg64-sym",
    ) -> None:
        dimensions = {
            "num_layers": num_layers,
            "num_slots": num_slots,
            "num_value_heads": num_value_heads,
            "value_dim": value_dim,
            "key_dim": key_dim,
        }
        for name, value in dimensions.items():
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        self.num_layers = num_layers
        self.num_slots = num_slots
        self.num_value_heads = num_value_heads
        self.value_dim = value_dim
        self.key_dim = key_dim
        self.device = torch.device(device)
        self.codec = ReplaySSMStateCodec(mode)
        self.mode = self.codec.config.canonical_name.lower()
        cfg = self.codec.config
        axis_len = value_dim if cfg.axis == "V" else key_dim
        if axis_len % cfg.group_size != 0:
            raise ValueError(f"{cfg.axis}-axis length {axis_len} must be divisible by group_size {cfg.group_size}")
        if cfg.bits == 4 and axis_len % 2 != 0:
            raise ValueError("packed INT4 quantization axis must be even")
        transformed_tail = (key_dim, value_dim) if cfg.axis == "V" else (value_dim, key_dim)
        q_last = axis_len if cfg.bits == 8 else axis_len // 2
        q_shape = (num_layers, num_slots, num_value_heads, *transformed_tail[:-1], q_last)
        s_shape = (num_layers, num_slots, num_value_heads, *transformed_tail[:-1], axis_len // cfg.group_size)
        q_dtype = torch.int8 if cfg.bits == 8 else torch.uint8
        self.qdata = torch.zeros(q_shape, dtype=q_dtype, device=self.device)
        self.scale = torch.ones(s_shape, dtype=torch.bfloat16, device=self.device)
        self.zero_point = (torch.zeros(s_shape, dtype=torch.uint8, device=self.device) if cfg.zero_point_dtype is not None else None)
        self.dequant_call_count = 0
        self.dequant_active_slot_count = 0
        self.dequant_bytes = 0
        self.workspace_bytes = 0
        self.peak_workspace_bytes = 0
        self.fused_readout_count = 0
        self.packed_writeback_count = 0
        self.authoritative_checkpoint_event_count = 0
        self.full_bf16_persistent_writeback_count = 0
        self.checkpoint_events: list[dict[str, Any]] = []

    @property
    def logical_row_shape(self) -> tuple[int, int, int]:
        return self.num_value_heads, self.value_dim, self.key_dim

    def _layer(self, layer: int) -> int:
        if not isinstance(layer, int) or not 0 <= layer < self.num_layers:
            raise IndexError(
                f"layer must be in [0, {self.num_layers}), got {layer!r}"
            )
        return layer

    def _slots(self, slots: torch.Tensor) -> torch.Tensor:
        if not isinstance(slots, torch.Tensor) or slots.ndim != 1:
            raise ValueError("slots must be a 1D tensor")
        indices = slots.to(device=self.device, dtype=torch.long)
        if indices.numel() and (
            bool((indices < 0).any().item())
            or bool((indices >= self.num_slots).any().item())
        ):
            raise IndexError(
                f"slot indices must be in [0, {self.num_slots}), got {indices.tolist()}"
            )
        return indices

    def _quantized_rows(self, layer: int, slots: torch.Tensor) -> QuantizedState:
        layer = self._layer(layer)
        indices = self._slots(slots)
        batch = int(indices.numel())
        return QuantizedState(
            qdata=self.qdata[layer].index_select(0, indices),
            scale=self.scale[layer].index_select(0, indices),
            zero_point=(self.zero_point[layer].index_select(0, indices) if self.zero_point is not None else None),
            original_shape=(batch,) + self.logical_row_shape,
            original_dtype=torch.bfloat16,
            config=self.codec.config,
            mode=self.mode,
        )

    @torch.no_grad()
    def load_rows(
        self,
        layer: int,
        slots: torch.Tensor,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Materialize only the requested rows into a transient tensor."""
        if dtype != torch.bfloat16:
            raise ValueError(
                "Phase B is locked to a BF16 active workspace; "
                f"got dtype={dtype}"
            )
        packed = self._quantized_rows(layer, slots)
        workspace = self.codec.dequantize(packed, dtype=dtype)
        packed_bytes = int(
            packed.qdata.numel() * packed.qdata.element_size()
            + packed.scale.numel() * packed.scale.element_size()
        )
        workspace_bytes = int(workspace.numel() * workspace.element_size())
        self.dequant_call_count += 1
        self.dequant_active_slot_count += int(workspace.shape[0])
        self.dequant_bytes += packed_bytes
        self.workspace_bytes = workspace_bytes
        self.peak_workspace_bytes = max(
            self.peak_workspace_bytes, workspace_bytes
        )
        return workspace

    def reset_read_instrumentation(self) -> None:
        self.dequant_call_count = 0
        self.dequant_active_slot_count = 0
        self.dequant_bytes = 0
        self.workspace_bytes = 0
        self.peak_workspace_bytes = 0
        self.fused_readout_count = 0

    def note_fused_readout(self, count: int = 1) -> None:
        """Record direct packed consumer reads without a BF16 reconstruction."""
        self.fused_readout_count += int(count)

    def read_instrumentation(self) -> dict[str, int]:
        return {
            "DEQUANT_CALL_COUNT": self.dequant_call_count,
            "DEQUANT_ACTIVE_SLOT_COUNT": self.dequant_active_slot_count,
            "DEQUANT_BYTES": self.dequant_bytes,
            "WORKSPACE_BYTES": self.workspace_bytes,
            "PEAK_WORKSPACE_BYTES": self.peak_workspace_bytes,
            "FUSED_READOUT_COUNT": self.fused_readout_count,
        }

    @torch.no_grad()
    def store_rows(
        self, layer: int, slots: torch.Tensor, rows: torch.Tensor
    ) -> None:
        """Quantize BF16 rows and overwrite their authoritative packed slots."""
        layer = self._layer(layer)
        indices = self._slots(slots)
        expected = (int(indices.numel()),) + self.logical_row_shape
        if tuple(rows.shape) != expected:
            raise ValueError(f"rows must have shape {expected}, got {tuple(rows.shape)}")
        if rows.dtype != torch.bfloat16:
            raise ValueError(f"rows must be BF16, got {rows.dtype}")
        if rows.device != self.qdata.device:
            raise ValueError(
                f"rows must be on {self.qdata.device}, got {rows.device}"
            )
        packed = self.codec.quantize(rows)
        self.qdata[layer].index_copy_(0, indices, packed.qdata)
        self.scale[layer].index_copy_(0, indices, packed.scale)
        if self.zero_point is not None:
            assert packed.zero_point is not None
            self.zero_point[layer].index_copy_(0, indices, packed.zero_point)

    @torch.no_grad()
    def commit_checkpoint_rows(
        self,
        layer: int,
        slots: torch.Tensor,
        rows: torch.Tensor,
        *,
        reason: str,
        step: int,
    ) -> int:
        """Atomically replace packed authority for registered checkpoint events."""
        if reason not in ("prefill", "natural", "force"):
            raise ValueError(f"unsupported checkpoint reason {reason!r}")
        indices = self._slots(slots)
        self.store_rows(layer, indices, rows)
        count = int(indices.numel())
        self.packed_writeback_count += count
        self.authoritative_checkpoint_event_count += count
        for slot in indices.detach().cpu().tolist():
            self.checkpoint_events.append(
                {
                    "event_index": len(self.checkpoint_events),
                    "layer": int(layer),
                    "slot": int(slot),
                    "reason": reason,
                    "step": int(step),
                }
            )
        return count

    @torch.no_grad()
    def note_direct_checkpoint_rows(
        self,
        layer: int,
        slots: torch.Tensor,
        *,
        reason: str,
        step: int,
    ) -> int:
        """Record rows already quantized by the fused device flush kernel."""
        layer = self._layer(layer)
        if reason not in ("prefill", "natural", "force"):
            raise ValueError(f"unsupported checkpoint reason {reason!r}")
        indices = self._slots(slots)
        count = int(indices.numel())
        self.packed_writeback_count += count
        self.authoritative_checkpoint_event_count += count
        for slot in indices.detach().cpu().tolist():
            self.checkpoint_events.append(
                {
                    "event_index": len(self.checkpoint_events),
                    "layer": int(layer),
                    "slot": int(slot),
                    "reason": reason,
                    "step": int(step),
                    "device_fused": True,
                }
            )
        return count

    def writeback_instrumentation(self) -> dict[str, int]:
        # Small deterministic payload checksums are useful for validating that
        # a fused device writeback produces the same authority bytes as the
        # reference BF16-staging codec.  They are sampled from layer/slot zero
        # only and are diagnostic metadata, not part of the runtime path.
        payload = self.qdata[0, 0]
        scale = self.scale[0, 0]
        debug = {
            "debug_qdata_sum": int(payload.to(torch.int64).sum().item()),
            "debug_scale_sum_bits": int(
                scale.view(torch.uint16).to(torch.int64).sum().item()
            ),
        }
        if self.zero_point is not None:
            debug["debug_zero_point_sum"] = int(
                self.zero_point[0, 0].to(torch.int64).sum().item()
            )
        return {
            "PACKED_WRITEBACK_COUNT": self.packed_writeback_count,
            "AUTHORITATIVE_CHECKPOINT_EVENT_COUNT": (
                self.authoritative_checkpoint_event_count
            ),
            "FULL_BF16_PERSISTENT_WRITEBACK_COUNT": (
                self.full_bf16_persistent_writeback_count
            ),
            **debug,
        }

    @torch.no_grad()
    def copy_slots(
        self, destination_slots: torch.Tensor, source_slots: torch.Tensor
    ) -> None:
        """Copy packed checkpoint ownership across all layers."""
        destination = self._slots(destination_slots)
        source = self._slots(source_slots)
        if destination.shape != source.shape:
            raise ValueError("source and destination slots must have equal shapes")
        # Gather first so overlapping/permuted copies have snapshot semantics.
        q_source = self.qdata.index_select(1, source)
        s_source = self.scale.index_select(1, source)
        self.qdata.index_copy_(1, destination, q_source)
        self.scale.index_copy_(1, destination, s_source)
        if self.zero_point is not None:
            self.zero_point.index_copy_(1, destination, self.zero_point.index_select(1, source))

    @torch.no_grad()
    def clear_slots(self, slots: torch.Tensor) -> None:
        """Reset packed rows to the exact codec representation of zero state."""
        indices = self._slots(slots)
        self.qdata.index_fill_(1, indices, 0)
        self.scale.index_fill_(1, indices, 1)
        if self.zero_point is not None:
            self.zero_point.index_fill_(1, indices, 0)

    def storage_bytes(self) -> int:
        return int(
            self.qdata.numel() * self.qdata.element_size()
            + self.scale.numel() * self.scale.element_size()
            + (self.zero_point.numel() * self.zero_point.element_size() if self.zero_point is not None else 0)
        )

    def allocation_audit(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "mode": self.mode,
            "logical_shape": [
                self.num_layers,
                self.num_slots,
                *self.logical_row_shape,
            ],
            "qdata_shape": list(self.qdata.shape),
            "qdata_dtype": str(self.qdata.dtype),
            "qdata_bytes": int(self.qdata.numel() * self.qdata.element_size()),
            "scale_shape": list(self.scale.shape),
            "scale_dtype": str(self.scale.dtype),
            "scale_bytes": int(self.scale.numel() * self.scale.element_size()),
            "zero_point": (list(self.zero_point.shape) if self.zero_point is not None else None),
            "zero_point_bytes": (int(self.zero_point.numel() * self.zero_point.element_size()) if self.zero_point is not None else 0),
            "persistent_tensor_names": ["qdata", "scale"] + (["zero_point"] if self.zero_point is not None else []),
            "persistent_fp_temporal": None,
            "NO_GDN_PERSISTENT_FP_SHADOW": True,
            "total_storage_bytes": self.storage_bytes(),
            "fused_readout_count": self.fused_readout_count,
        }


# Backward-compatible import name for the frozen KG64 implementation.
PackedGDNStateKG64 = PackedGDNState
