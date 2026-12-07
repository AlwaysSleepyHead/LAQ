"""Physically packed checkpoint storage for GDN ReplaySSM checkpoints.

This object owns persistent checkpoint payloads only.  It deliberately has no
BF16 temporal member and does not own the high-precision ReplaySSM rings or an
active compute workspace.
"""

from __future__ import annotations

import os
from typing import Any
import warnings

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
        rounding: str = "nearest",
        rounding_seed: int = 0,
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
        self.codec = ReplaySSMStateCodec(
            mode, rounding=rounding, rounding_seed=rounding_seed
        )
        self.mode = self.codec.config.canonical_name.lower()
        self.frozen_scale_path: str | None = None
        self.frozen_scale_manifest: dict[str, Any] = {}
        self.zero_point_v = None
        self.value_fwht_layers: frozenset[int] = frozenset()
        cfg = self.codec.config
        if cfg.axis == "DUAL" and self.device.type == "cuda":
            cfg.require_signed_s4_writeback()
        if cfg.axis == "DUAL":
            if key_dim % 2 != 0:
                raise ValueError("packed INT4 dual-axis K dimension must be even")
            self.qdata = torch.zeros(
                (num_layers, num_slots, num_value_heads, value_dim, key_dim // 2),
                dtype=torch.uint8,
                device=self.device,
            )
            self.scale = None
            frozen_scale_path = os.environ.get("REPLAYSSM_DUAL_SCALE_PATH")
            if not frozen_scale_path:
                raise RuntimeError(
                    "int4-dual-axis-sym requires offline FP32 scales; set "
                    "REPLAYSSM_DUAL_SCALE_PATH to a calibrated artifact"
                )
            artifact = torch.load(
                frozen_scale_path, map_location="cpu", weights_only=False
            )
            if not isinstance(artifact, dict):
                raise ValueError("frozen DUAL scale artifact must be a dictionary")
            scale_v = artifact.get("scale_v")
            scale_k = artifact.get("scale_k")
            self.quant_group_size = int(artifact.get("group_size", key_dim))
            self.quant_symmetric = bool(artifact.get("symmetric", False))
            if self.quant_group_size not in (32, 64, 128) or key_dim % self.quant_group_size:
                raise ValueError("unsupported grouped dual-axis granularity")
            if self.quant_symmetric != (os.environ.get("REPLAYSSM_GROUPED_SYMMETRIC") == "1"):
                raise ValueError("artifact symmetric contract disagrees with runtime")
            from dataclasses import replace
            self.codec.config = replace(self.codec.config, group_size=self.quant_group_size)
            self.codec.group_size = self.quant_group_size
            cfg = self.codec.config
            groups = key_dim // self.quant_group_size
            expected_v_tail = (num_value_heads, value_dim) + ((groups,) if artifact.get("group_size") else ())
            expected_k_tail = (num_value_heads, key_dim)
            if not isinstance(scale_v, torch.Tensor) or scale_v.ndim != len(expected_v_tail)+1 or tuple(scale_v.shape[1:]) != expected_v_tail:
                raise ValueError(
                    f"offline scale_v must have shape [L,{expected_v_tail[0]},{expected_v_tail[1]}], got "
                    f"{None if not isinstance(scale_v, torch.Tensor) else tuple(scale_v.shape)}"
                )
            if not isinstance(scale_k, torch.Tensor) or scale_k.ndim != 3 or tuple(scale_k.shape[1:]) != expected_k_tail:
                raise ValueError(
                    f"offline scale_k must have shape [L,{expected_k_tail[0]},{expected_k_tail[1]}], got "
                    f"{None if not isinstance(scale_k, torch.Tensor) else tuple(scale_k.shape)}"
                )
            layer_offset = int(os.environ.get("REPLAYSSM_DUAL_SCALE_LAYER_OFFSET", "0"))
            if layer_offset < 0 or layer_offset + num_layers > scale_v.shape[0] or scale_v.shape[0] != scale_k.shape[0]:
                raise ValueError(
                    f"offline scale layer range [{layer_offset},{layer_offset + num_layers}) "
                    f"is incompatible with artifact layers {scale_v.shape[0]}/{scale_k.shape[0]}"
                )
            rotated = artifact.get("value_hadamard_decoder_layers", [])
            if rotated:
                mapping = [layer for layer in range(32) if layer % 4 != 3]
                if (rotated != [17] or artifact.get("decoder_layer_ids") != mapping
                    or artifact.get("codec_contract") != "value_fwht_sylvester_128_fp32_v1"
                    or layer_offset != 0 or num_layers != 24
                    or value_dim != 128 or key_dim != 128 or self.quant_group_size != 32
                    or artifact.get("layer_group_sizes", [128] * 24)[mapping.index(17)] != 32
                    or cfg.scheme != "asymmetric" or not self.quant_symmetric
                    or self.codec.rounding != "stochastic"):
                    raise ValueError("Unexpected Value FWHT layer or INT4 checkpoint contract")
                self.value_fwht_layers = frozenset({mapping.index(17)})
            scale_v = scale_v[layer_offset : layer_offset + num_layers].to(dtype=torch.float32).contiguous()
            scale_k = scale_k[layer_offset : layer_offset + num_layers].to(dtype=torch.float32).contiguous()
            if not torch.isfinite(scale_v).all() or not torch.isfinite(scale_k).all():
                raise ValueError("offline DUAL scales must be finite")
            if not (scale_v > 0).all() or not (scale_k > 0).all():
                raise ValueError("offline DUAL scales must be positive")
            # Immutable, slot-shared FP32 metadata.  Online checkpoint updates
            # write qdata only; they never initialize, solve, normalize, or
            # overwrite these tensors.
            self.scale_v = scale_v.to(device=self.device)
            self.scale_k = scale_k.to(device=self.device)
            self.layer_group_sizes = tuple(
                artifact.get("layer_group_sizes", [self.quant_group_size] * artifact["scale_v"].shape[0])
                [layer_offset:layer_offset + num_layers]
            )
            if len(self.layer_group_sizes) != num_layers or any(g not in (32, 64, 128) or key_dim % g or g < self.quant_group_size for g in self.layer_group_sizes):
                raise ValueError("Invalid per-layer dual-axis scale groups")
            self._layer_scale_v = tuple(
                self.scale_v[i][..., :key_dim // g].contiguous()
                for i, g in enumerate(self.layer_group_sizes)
            )

            mapping = artifact["key_group_map"]
            if mapping.dtype != torch.int32 or mapping.shape != (artifact["scale_v"].shape[0], num_value_heads, key_dim):
                raise ValueError("Invalid Key group map shape or dtype")
            self.replay_key_group_maps = tuple(
                mapping[layer_offset+i].contiguous().to(self.device)
                if group == 32 else None for i, group in enumerate(self.layer_group_sizes)
            )
            if cfg.scheme == "asymmetric":
                if key_dim != 128:
                    raise ValueError("affine DUAL row contract requires K=128")
                from sglang.srt.layers.attention.fla.dual_axis_affine_int4 import CONTRACT
                if artifact.get("contract") != CONTRACT:
                    raise ValueError("affine DUAL requires an explicitly versioned affine calibration artifact")
                z = artifact.get("zero_point_v")
                if not isinstance(z, torch.Tensor) or z.dtype != torch.int8 or tuple(z.shape) != tuple(artifact["scale_v"].shape):
                    raise ValueError("zero_point_v must be INT8 [L,H,V] matching scale_v")
                z = z[layer_offset:layer_offset + num_layers].contiguous()
                if ((z < -8) | (z > 7)).any():
                    raise ValueError("affine zero points must be in [-8,7]")
                if self.quant_symmetric and torch.count_nonzero(z):
                    raise ValueError("symmetric parameters must have exactly zero offset")
                self.zero_point_v = z.to(self.device)
                self._layer_zero_point_v = tuple(
                    self.zero_point_v[i][..., :key_dim // g].contiguous()
                    for i, g in enumerate(self.layer_group_sizes)
                )

                # Zero code depends on the layer's real groups and Key map.
                self.qdata.copy_(self._zero_payload()[:, None])
            self.frozen_scale_path = os.path.abspath(frozen_scale_path)
            self.frozen_scale_manifest = dict(artifact.get("manifest", {}))
            self.zero_point = None
        else:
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
            self.scale_v = None
            self.scale_k = None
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
        # CUDA-graph telemetry is device-resident so capture/replay never
        # performs Python list mutation or host synchronization.  These are
        # diagnostic counters, separate from checkpoint authority but included
        # in total resident tensor storage accounting.
        self.graph_event_counter = torch.zeros((), dtype=torch.int64, device=self.device)
        self.graph_event_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.graph_writeback_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.graph_last_event_id = torch.full(
            (num_layers, num_slots), -1, dtype=torch.int64, device=self.device
        )
        self.graph_last_reason = torch.zeros(
            (num_layers, num_slots), dtype=torch.uint8, device=self.device
        )
        self.graph_last_effective_seed = torch.full(
            (num_layers, num_slots), -1, dtype=torch.int64, device=self.device
        )
        self.graph_last_objective = torch.zeros(
            (num_layers, num_slots), dtype=torch.float32, device=self.device
        )
        self.fused_dual_axis_writeback = False
        self.fused_dual_axis_writeback_error: str | None = None
        if (
            cfg.axis == "DUAL"
            and self.device.type == "cuda"
            and os.environ.get("REPLAYSSM_FUSED_DUAL_WRITEBACK", "1") != "0"
        ):
            try:
                # Compile/load before CUDA graph capture.  Calling a lazy JIT
                # loader for the first time from inside capture invalidates
                # the graph even when the kernel itself is capture-safe.
                from sglang.srt.mem_cache.dual_axis_int4_cuda import (
                    load_dual_axis_int4_cuda,
                )

                load_dual_axis_int4_cuda()
                self.fused_dual_axis_writeback = True
            except Exception as exc:
                self.fused_dual_axis_writeback_error = repr(exc)
                warnings.warn(
                    "ReplaySSM fused Dual-Axis writeback is unavailable; "
                    f"falling back to the graph-safe PyTorch reference: {exc!r}",
                    RuntimeWarning,
                )
        if cfg.axis == "DUAL" and cfg.scheme == "asymmetric" and self.device.type == "cuda" and not self.fused_dual_axis_writeback:
            raise RuntimeError("affine online serving requires fused writeback; refusing Torch quantization fallback")

    def _expanded_dual_metadata(self, layer, tensor):
        """Expand row/group metadata in physical Key order for this layer."""
        if tensor.ndim == 2:
            return tensor[..., None].expand(-1, -1, self.key_dim)
        maps = getattr(self, "replay_key_group_maps", None)
        mapping = None if maps is None else maps[layer]
        if mapping is not None:
            return tensor.gather(-1, mapping.long()[:, None, :].expand(
                -1, self.value_dim, -1))
        return tensor.repeat_interleave(self.key_dim // tensor.shape[-1], dim=-1)

    def _zero_payload(self):
        """Encode zero with actual layer groups, including nonadjacent maps."""
        layers = []
        for layer in range(self.num_layers):
            z = self._expanded_dual_metadata(layer, self._layer_zero_point_v[layer])
            nibbles = z.to(torch.int16) & 15
            layers.append((nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).to(torch.uint8))
        return torch.stack(layers)

    @property
    def logical_row_shape(self) -> tuple[int, int, int]:
        return self.num_value_heads, self.value_dim, self.key_dim

    def uses_value_fwht(self, layer: int | None) -> bool:
        return layer in self.value_fwht_layers

    def _decode_checkpoint(self, packed, layer, dtype):
        if not self.uses_value_fwht(layer):
            return self.codec.dequantize(packed, dtype=dtype)
        from sglang.srt.mem_cache.checkpoint_value_fwht import value_fwht
        raw = self.codec.dequantize(packed, dtype=torch.float32)
        return value_fwht(raw).to(dtype)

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
        qdata = self.qdata[layer].index_select(0, indices)
        if self.codec.config.axis == "DUAL":
            assert self.scale_v is not None and self.scale_k is not None
            scale_v = self._expanded_dual_metadata(layer, self._layer_scale_v[layer]).unsqueeze(0).expand((batch,)+tuple(self._expanded_dual_metadata(layer, self._layer_scale_v[layer]).shape))
            scale_k = self.scale_k[layer].unsqueeze(0).expand(batch, -1, -1)
            return QuantizedState(
                qdata=qdata,
                scale=scale_v,
                zero_point=(None if self.zero_point_v is None else self._expanded_dual_metadata(layer, self._layer_zero_point_v[layer]).unsqueeze(0).expand((batch,)+tuple(self._expanded_dual_metadata(layer, self._layer_zero_point_v[layer]).shape))),
                original_shape=(batch,) + self.logical_row_shape,
                original_dtype=torch.float32,
                config=self.codec.config,
                mode=self.mode,
                scale_v=scale_v,
                scale_k=scale_k,
            )
        assert self.scale is not None
        return QuantizedState(
            qdata=qdata,
            scale=self.scale[layer].index_select(0, indices),
            zero_point=(self.zero_point[layer].index_select(0, indices) if self.zero_point is not None else None),
            original_shape=(batch,) + self.logical_row_shape,
            original_dtype=torch.float32,
            config=self.codec.config,
            mode=self.mode,
        )

    @torch.no_grad()
    def load_rows(
        self,
        layer: int,
        slots: torch.Tensor,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Materialize only the requested rows into a transient tensor."""
        if dtype != torch.float32:
            raise ValueError(
                "Checkpoint reconstruction requires a FP32 active workspace; "
                f"got dtype={dtype}"
            )
        layer = self._layer(layer)
        packed = self._quantized_rows(layer, slots)
        workspace = self._decode_checkpoint(packed, layer, dtype)
        packed_bytes = int(packed.qdata.numel() * packed.qdata.element_size())
        if packed.config.axis == "DUAL":
            assert packed.scale_v is not None and packed.scale_k is not None
            packed_bytes += int(
                packed.scale_v.numel() * packed.scale_v.element_size()
                + packed.scale_k.numel() * packed.scale_k.element_size()
            )
        else:
            packed_bytes += int(packed.scale.numel() * packed.scale.element_size())
        workspace_bytes = int(workspace.numel() * workspace.element_size())
        self.dequant_call_count += 1
        self.dequant_active_slot_count += int(workspace.shape[0])
        self.dequant_bytes += packed_bytes
        self.workspace_bytes = workspace_bytes
        self.peak_workspace_bytes = max(
            self.peak_workspace_bytes, workspace_bytes
        )
        return workspace

    @torch.no_grad()
    def load_rows_graph(self, layer: int, slots: torch.Tensor) -> torch.Tensor:
        """Capture-safe DUAL read; slots are prevalidated device indices."""
        if self.codec.config.axis != "DUAL":
            raise ValueError("load_rows_graph is only defined for DUAL")
        indices = slots.to(device=self.device, dtype=torch.long)
        qdata = self.qdata[layer].index_select(0, indices)
        assert self.scale_v is not None and self.scale_k is not None
        scale_v = self._expanded_dual_metadata(layer, self._layer_scale_v[layer]).unsqueeze(0).expand((indices.shape[0],)+tuple(self._expanded_dual_metadata(layer, self._layer_scale_v[layer]).shape))
        scale_k = self.scale_k[layer].unsqueeze(0).expand(indices.shape[0], -1, -1)
        packed = QuantizedState(
            qdata=qdata,
            scale=scale_v,
            zero_point=(None if self.zero_point_v is None else self._expanded_dual_metadata(layer, self._layer_zero_point_v[layer]).unsqueeze(0).expand((indices.shape[0],)+tuple(self._expanded_dual_metadata(layer, self._layer_zero_point_v[layer]).shape))),
            original_shape=(indices.shape[0],) + self.logical_row_shape,
            original_dtype=torch.float32,
            config=self.codec.config,
            mode=self.mode,
            scale_v=scale_v,
            scale_k=scale_k,
        )
        return self._decode_checkpoint(packed, layer, torch.float32)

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
        if self.uses_value_fwht(layer):
            raise ValueError("A rotated checkpoint must use commit_checkpoint_rows")
        expected = (int(indices.numel()),) + self.logical_row_shape
        if tuple(rows.shape) != expected:
            raise ValueError(f"rows must have shape {expected}, got {tuple(rows.shape)}")
        if rows.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"rows must be FP32 or legacy BF16, got {rows.dtype}")
        if rows.device != self.qdata.device:
            raise ValueError(
                f"rows must be on {self.qdata.device}, got {rows.device}"
            )
        if self.codec.config.axis == "DUAL":
            assert self.scale_v is not None and self.scale_k is not None
            packed = self.codec.quantize_with_fixed_dual_scales(
                rows, self._layer_scale_v[layer], self.scale_k[layer],
                zero_point_v=(None if self.zero_point_v is None else self._layer_zero_point_v[layer]),
            )
        else:
            packed = self.codec.quantize(rows)
        self.qdata[layer].index_copy_(0, indices, packed.qdata)
        if self.codec.config.axis == "DUAL":
            # Frozen FP32 scale metadata is immutable and shared by all slots.
            pass
        else:
            assert self.scale is not None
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
        if self.codec.config.axis == "DUAL" and rows.dtype != torch.float32:
            raise ValueError("DUAL checkpoint writeback requires native FP32 input, not BF16 staging")
        indices = self._slots(slots)
        layer = self._layer(layer)
        rotated_rows = None
        if self.uses_value_fwht(layer):
            if not (rows.is_cuda and rows.is_contiguous() and rows.dtype == torch.float32
                    and self.fused_dual_axis_writeback and self.zero_point_v is not None):
                raise ValueError("Rotated prefill requires the fused grouped INT4 packer")
            from sglang.srt.mem_cache.checkpoint_value_fwht import value_fwht
            rotated_rows = value_fwht(rows)
        # Prefill is the one eager path that materializes a fresh checkpoint
        # for every active request.  Reuse the already-loaded fused fixed-scale
        # CUDA packer here, so online work is only INT4 quantize+pack with the
        # immutable FP32 Dual-Axis scales.  This avoids the temporary qstate,
        # reconstruction, and Python/Torch pack path without creating a
        # persistent BF16/FP32 shadow.  Keep the reference path for CPU,
        # unsupported layouts, and legacy codecs.
        if (
            self.codec.config.axis == "DUAL"
            and rows.is_cuda
            and rows.is_contiguous()
            and rows.dtype == torch.float32
            and self.fused_dual_axis_writeback
        ):
            from sglang.srt.mem_cache.dual_axis_int4_cuda import (
                masked_dual_axis_writeback,
            )

            assert self.scale_v is not None and self.scale_k is not None
            flush_mask = torch.ones(
                (indices.shape[0],), dtype=torch.bool, device=indices.device
            )
            force_mask = torch.zeros_like(flush_mask)
            masked_dual_axis_writeback(
                rows=rows,
                slots=indices,
                flush_mask=flush_mask,
                force_mask=force_mask,
                qdata=self.qdata[layer],
                scale_v=self._layer_scale_v[layer],
                scale_k=self.scale_k[layer],
                zero_point_v=(None if self.zero_point_v is None else self._layer_zero_point_v[layer]),
                graph_event_counter=self.graph_event_counter,
                graph_event_count=self.graph_event_count,
                graph_writeback_count=self.graph_writeback_count,
                graph_last_reason=self.graph_last_reason,
                graph_last_event_id=self.graph_last_event_id,
                graph_last_effective_seed=self.graph_last_effective_seed,
                graph_last_objective=self.graph_last_objective[layer],
                layer=layer,
                rounding=self.codec.rounding,
                rounding_seed=self.codec.rounding_seed,
                write_qdata=True,
                track_objective=False,
                pack_rows_fp32=rotated_rows,
            )
        else:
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
                    "rounding": self.codec.rounding,
                    "rounding_seed": int(self.codec.rounding_seed),
                    "effective_rounding_seed": self.codec.effective_rounding_seed,
                    "mode": self.mode,
                    "optimizer_iters": 0 if self.codec.config.axis == "DUAL" else None,
                    "scale_source": self.frozen_scale_path if self.codec.config.axis == "DUAL" else None,
                    "objective": self.codec.quantize_objective,
                }
            )
        return count

    @torch.no_grad()
    def _commit_checkpoint_rows_graph_torch(
        self, layer, slots, rows, flush_mask, *, reason_code,
        force_mask=None, qdata_already_written=False,
    ) -> None:
        """Fixed-shape fallback; one event per call, matching CUDA finalization.

        Padding never owns a destination. For repeated active valid slots the
        last batch row wins deterministically; normal callers supply unique
        active slots, as required by the fused writer.
        """
        if self.codec.config.axis != "DUAL":
            raise ValueError("graph-safe checkpoint writeback requires DUAL")
        if reason_code not in (1, 2):
            raise ValueError("reason_code must be 1 (natural) or 2 (force)")
        layer = self._layer(layer)
        raw = slots.to(device=self.device, dtype=torch.long).reshape(-1)
        indices = raw.clamp(0, self.num_slots - 1)
        active = flush_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
        if active.shape != raw.shape:
            raise ValueError("slots and flush mask must have equal sizes")
        active = active & (raw >= 0) & (raw < self.num_slots)
        forced = (torch.full_like(active, reason_code == 2) if force_mask is None
                  else force_mask.to(device=self.device, dtype=torch.bool).reshape(-1))
        if forced.shape != raw.shape:
            raise ValueError("slots and force mask must have equal sizes")
        batch = raw.numel()
        event_id = self.graph_event_counter.clone()
        event_seed = self.codec.rounding_seed + event_id + indices + layer * self.num_slots
        # Reduce into unique destinations instead of writing duplicate clamped
        # indices. Shapes do not depend on masks, including during capture.
        winners = torch.full((self.num_slots,), -1, device=self.device, dtype=torch.long)
        source = torch.where(active, torch.arange(batch, device=self.device), -1)
        winners.scatter_reduce_(0, indices, source, reduce="amax", include_self=True)
        changed = winners >= 0
        selected = winners.clamp_min(0)
        if not qdata_already_written:
            if rows.dtype != torch.float32:
                raise ValueError("DUAL checkpoint writeback requires FP32 rows")
            if rows.shape != (batch, *self.logical_row_shape):
                raise ValueError("checkpoint rows must match slots and logical row shape")
            qstate = self.codec.quantize_with_fixed_dual_scales(
                rows,
                self._expanded_dual_metadata(layer, self._layer_scale_v[layer]),
                self.scale_k[layer],
                seed_rows=event_seed[:, None].expand(batch, self.num_value_heads).reshape(-1),
                validate_finite=False,
                zero_point_v=(None if self.zero_point_v is None else
                    self._expanded_dual_metadata(layer, self._layer_zero_point_v[layer])),
            )
            if batch:
                self.qdata[layer].copy_(torch.where(changed[:, None, None, None],
                    qstate.qdata.index_select(0, selected), self.qdata[layer]))
            objective = qstate.objective_tensor.reshape(batch, self.num_value_heads).mean(1)
        else:
            # Metadata-only calls may supply a one-row dummy workspace. Never
            # read or quantize it and never rewrite an existing packed payload.
            objective = torch.full((batch,), -1., device=self.device)
        if batch:
            reasons = torch.where(forced, 2, 1).to(self.graph_last_reason.dtype)
            effective = event_seed if self.codec.rounding == "stochastic" else torch.full_like(event_seed, -1)
            for target, value in (
                (self.graph_last_reason[layer], reasons),
                (self.graph_last_effective_seed[layer], effective),
                (self.graph_last_objective[layer], objective),
            ):
                target.copy_(torch.where(changed, value.index_select(0, selected), target))
            target = self.graph_last_event_id[layer]
            target.copy_(torch.where(changed, event_id, target))
        count = changed.to(torch.int64).sum()
        self.graph_event_count.add_(count)
        self.graph_writeback_count.add_(count)
        # CUDA advances exactly once even for an all-false mask. Do not make
        # future SR seeds depend on which of natural/force happened to fire.
        self.graph_event_counter.add_(1)

    @torch.no_grad()
    def commit_checkpoint_rows_graph_combined(
        self,
        layer: int,
        slots: torch.Tensor,
        rows: torch.Tensor,
        natural_mask: torch.Tensor,
        force_mask: torch.Tensor,
        *,
        qdata_already_written: bool = False,
    ) -> None:
        """Capture-safe single masked writeback for natural and force flushes.

        The fused CUDA path performs a device-side early return for every
        non-flushing row. It either writes qdata with immutable FP32 scales or,
        when the recurrent kernel already wrote qdata, updates only telemetry.
        There is no full-batch QuantizedState staging tensor.
        """
        if self.codec.config.axis != "DUAL":
            raise ValueError("graph-safe checkpoint writeback requires DUAL")
        layer = self._layer(layer)
        raw_indices = slots.to(device=self.device, dtype=torch.long).reshape(-1)
        indices = raw_indices.clamp(0, self.num_slots - 1)
        valid = (raw_indices >= 0) & (raw_indices < self.num_slots)
        natural_mask = natural_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
        force_mask = force_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
        if natural_mask.shape != raw_indices.shape or force_mask.shape != raw_indices.shape:
            raise ValueError("slots and masks must have equal sizes")
        natural_mask = natural_mask & valid
        force_mask = force_mask & valid
        flush_mask = natural_mask | force_mask
        if self.uses_value_fwht(layer) and not qdata_already_written:
            raise ValueError("Rotated decode requires in-kernel FP32 checkpoint writeback")
        if (
            self.fused_dual_axis_writeback
            and rows.is_cuda
            and rows.is_contiguous()
            and rows.ndim == 4
            and rows.shape[-2] <= 128
            and rows.shape[-1] <= 128
        ):
            from sglang.srt.mem_cache.dual_axis_int4_cuda import (
                masked_dual_axis_writeback,
            )

            assert self.scale_v is not None and self.scale_k is not None
            masked_dual_axis_writeback(
                rows=rows,
                slots=indices,
                flush_mask=flush_mask,
                force_mask=force_mask,
                qdata=self.qdata[layer],
                scale_v=self._layer_scale_v[layer],
                scale_k=self.scale_k[layer],
                key_group_map=self.replay_key_group_maps[layer],
                zero_point_v=(None if self.zero_point_v is None else self._layer_zero_point_v[layer]),
                graph_event_counter=self.graph_event_counter,
                graph_event_count=self.graph_event_count,
                graph_writeback_count=self.graph_writeback_count,
                graph_last_reason=self.graph_last_reason,
                graph_last_event_id=self.graph_last_event_id,
                graph_last_effective_seed=self.graph_last_effective_seed,
                graph_last_objective=self.graph_last_objective[layer],
                layer=layer,
                rounding=self.codec.rounding,
                rounding_seed=self.codec.rounding_seed,
                write_qdata=not qdata_already_written,
                track_objective=os.environ.get(
                    "REPLAYSSM_WRITEBACK_TRACK_OBJECTIVE", "0"
                )
                == "1",
            )
            return

        if self.uses_value_fwht(layer):
            raise ValueError("Rotated checkpoint telemetry requires the fused finalizer")
        # One combined reference operation preserves the fused event schedule.
        self._commit_checkpoint_rows_graph_torch(
            layer, raw_indices, rows, flush_mask, reason_code=1,
            force_mask=force_mask, qdata_already_written=qdata_already_written,
        )

    @torch.no_grad()
    def commit_checkpoint_rows_graph(
        self,
        layer: int,
        slots: torch.Tensor,
        rows: torch.Tensor,
        flush_mask: torch.Tensor,
        *,
        reason_code: int,
    ) -> None:
        """Backward-compatible one-reason wrapper around combined writeback."""
        if reason_code not in (1, 2):
            raise ValueError("reason_code must be 1 (natural) or 2 (force)")
        empty = torch.zeros_like(flush_mask, dtype=torch.bool)
        natural = flush_mask if reason_code == 1 else empty
        forced = flush_mask if reason_code == 2 else empty
        self.commit_checkpoint_rows_graph_combined(
            layer, slots, rows, natural, forced
        )

    def graph_telemetry_snapshot(self) -> dict[str, Any]:
        """Synchronize graph telemetry after replay, never during capture."""
        return {
            "mode": self.mode,
            "rounding": self.codec.rounding,
            "rounding_seed": int(self.codec.rounding_seed),
            "optimizer_iters": 0 if self.codec.config.axis == "DUAL" else None,
            "quant_group_size": getattr(self,"quant_group_size",None),
            "quant_symmetric": getattr(self,"quant_symmetric",None),
            "scale_source": self.frozen_scale_path,
            "scale_dtype": "FP32" if self.codec.config.axis == "DUAL" else None,
            "scale_update_online": False if self.codec.config.axis == "DUAL" else None,
            "event_counter": int(self.graph_event_counter.detach().cpu().item()),
            "event_count": int(self.graph_event_count.detach().cpu().item()),
            "writeback_count": int(self.graph_writeback_count.detach().cpu().item()),
            "last_event_id": self.graph_last_event_id.detach().cpu().tolist(),
            "last_reason": self.graph_last_reason.detach().cpu().tolist(),
            "last_effective_seed": self.graph_last_effective_seed.detach().cpu().tolist(),
            "last_objective": self.graph_last_objective.detach().cpu().tolist(),
        }

    def dump_graph_telemetry(self, path: str) -> None:
        """Dump post-replay graph telemetry and authority checksums.

        This is intentionally an eager/out-of-capture diagnostic hook.  It is
        called after request slot release, never from the CUDA graph body.
        """
        import json

        payload = self.graph_telemetry_snapshot()
        payload.update(
            {
                "authority_qdata_sum": int(self.qdata.to(torch.int64).sum().item()),
                "authority_storage_bytes": self.storage_bytes(),
                "writeback_instrumentation": self.writeback_instrumentation(),
            }
        )
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, sort_keys=True) + "\n")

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
                    "rounding": self.codec.rounding,
                    "rounding_seed": int(self.codec.rounding_seed),
                    "effective_rounding_seed": None,
                    "mode": self.mode,
                    "optimizer_iters": 0 if self.codec.config.axis == "DUAL" else None,
                    "scale_source": self.frozen_scale_path if self.codec.config.axis == "DUAL" else None,
                    "objective": None,
                    "device_fused": True,
                }
            )
        return count

    def writeback_instrumentation(self) -> dict[str, int]:
        # Small deterministic payload checksums are useful for validating that
        # a fused device writeback produces the same authority bytes as the
        # reference BF16-staging codec.  They cover layer zero only and are
        # diagnostic metadata, not part of the runtime path.
        payload = self.qdata[0]
        debug = {
            "debug_qdata_sum": int(payload.to(torch.int64).sum().item()),
        }
        if self.codec.config.axis == "DUAL":
            assert self.scale_v is not None and self.scale_k is not None
            debug["debug_scale_v_sum_bits"] = int(
                self.scale_v[0].view(torch.int32).to(torch.int64).sum().item()
            )
            debug["debug_scale_k_sum_bits"] = int(
                self.scale_k[0].view(torch.int32).to(torch.int64).sum().item()
            )
        else:
            assert self.scale is not None
            debug["debug_scale_sum_bits"] = int(
                self.scale[0].view(torch.uint16).to(torch.int64).sum().item()
            )
        if self.zero_point is not None:
            debug["debug_zero_point_sum"] = int(
                self.zero_point[0].to(torch.int64).sum().item()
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
        self.qdata.index_copy_(1, destination, q_source)
        if self.codec.config.axis == "DUAL":
            # Frozen scale metadata has no slot dimension and no ownership to copy.
            pass
        else:
            assert self.scale is not None
            s_source = self.scale.index_select(1, source)
            self.scale.index_copy_(1, destination, s_source)
        if self.zero_point is not None:
            self.zero_point.index_copy_(1, destination, self.zero_point.index_select(1, source))

    @torch.no_grad()
    def clear_slots(self, slots: torch.Tensor) -> None:
        """Reset packed rows to the exact codec representation of zero state."""
        indices = self._slots(slots)
        if self.zero_point_v is None:
            self.qdata.index_fill_(1, indices, 0)
        else:
            self.qdata[:, indices] = self._zero_payload()[:, None]
        if self.codec.config.axis == "DUAL":
            # Frozen scale metadata is immutable; clearing a slot clears qdata only.
            pass
        else:
            assert self.scale is not None
            self.scale.index_fill_(1, indices, 1)
        if self.zero_point is not None:
            self.zero_point.index_fill_(1, indices, 0)

    def tensor_storage_inventory(self) -> list[dict[str, Any]]:
        """Unique resident tensor storages, including views' full backing storage.

        Excludes allocator reservation/rounding, CUDA contexts and external
        workspaces. Aliases are reported but charged only once.
        """
        inventory = {}
        def visit(value, path):
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                key = (str(value.device), storage.data_ptr(), storage.nbytes())
                if key not in inventory:
                    inventory[key] = dict(device=str(value.device), bytes=storage.nbytes(), aliases=[])
                inventory[key]["aliases"].append(path)
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    visit(item, f"{path}[{i}]")
            elif isinstance(value, dict):
                for name, item in value.items():
                    visit(item, f"{path}.{name}")
        for name, value in vars(self).items():
            visit(value, name)
        return list(inventory.values())

    def storage_bytes(self) -> int:
        """Object-owned resident tensor bytes, not CUDA allocator total memory."""
        return sum(item["bytes"] for item in self.tensor_storage_inventory())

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
            "scale_shape": (None if self.codec.config.axis == "DUAL" else list(self.scale.shape)),
            "scale_dtype": ("FP32" if self.codec.config.axis == "DUAL" else str(self.scale.dtype)),
            "scale_bytes": (0 if self.codec.config.axis == "DUAL" else int(self.scale.numel() * self.scale.element_size())),
            "scale_v_shape": (list(self.scale_v.shape) if self.scale_v is not None else None),
            "scale_v_dtype": (str(self.scale_v.dtype) if self.scale_v is not None else None),
            "scale_v_bytes": (int(self.scale_v.numel() * self.scale_v.element_size()) if self.scale_v is not None else 0),
            "scale_k_shape": (list(self.scale_k.shape) if self.scale_k is not None else None),
            "scale_k_dtype": (str(self.scale_k.dtype) if self.scale_k is not None else None),
            "scale_k_bytes": (int(self.scale_k.numel() * self.scale_k.element_size()) if self.scale_k is not None else 0),
            "scale_granularity": ("per-layer/value-head/value-row + per-layer/value-head/key-column, shared across slots" if self.codec.config.axis == "DUAL" else None),
            "quant_group_size": getattr(self,"quant_group_size",None),
            "quant_symmetric": getattr(self,"quant_symmetric",None),
            "scale_source": self.frozen_scale_path,
            "scale_update_online": False if self.codec.config.axis == "DUAL" else None,
            "zero_point": (list(self.zero_point.shape) if self.zero_point is not None else None),
            "zero_point_bytes": (int(self.zero_point.numel() * self.zero_point.element_size()) if self.zero_point is not None else 0),
            "zero_point_v_shape": None if self.zero_point_v is None else list(self.zero_point_v.shape),
            "zero_point_v_bytes": 0 if self.zero_point_v is None else self.zero_point_v.numel(),
            "quantized_range": [-8, 7] if self.codec.config.axis == "DUAL" else None,
            "zero_point_update_online": False if self.zero_point_v is not None else None,
            "authority_tensor_names": (["qdata", "scale_v", "scale_k"] + (["zero_point_v"] if self.zero_point_v is not None else []) if self.codec.config.axis == "DUAL" else ["qdata", "scale"] + (["zero_point"] if self.zero_point is not None else [])),
            "persistent_fp_temporal": None,
            "NO_GDN_PERSISTENT_FP_SHADOW": True,
            "persistent_tensor_names": [name for item in self.tensor_storage_inventory() for name in item["aliases"]],
            "storage_scope": "unique object-owned tensor storages; excludes allocator reservation and external workspaces",
            "tensor_storage_inventory": self.tensor_storage_inventory(),
            "total_storage_bytes": self.storage_bytes(),
            "fused_readout_count": self.fused_readout_count,
        }


# Backward-compatible import name for the frozen KG64 implementation.
PackedGDNStateKG64 = PackedGDNState
