from typing import Optional, Tuple, Union

import os
import json
import torch

from sglang.srt.layers.attention.fla.fused_gdn_gating import fused_gdn_gating
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnKernelBackend,
    get_linear_attn_decode_backend,
    get_linear_attn_prefill_backend,
)
from sglang.srt.layers.attention.mamba.causal_conv1d_triton import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.utils import is_cpu, is_cuda, is_npu
from sglang.srt.utils.common import rank0_log

if not is_cpu():
    from sglang.srt.layers.attention.fla.chunk_delta_h import (
        CHUNK_SIZE as FLA_CHUNK_SIZE,
    )

if is_cuda():
    from sglang.srt.layers.attention.mamba.causal_conv1d import (
        causal_conv1d_fn as causal_conv1d_fn_cuda,
    )

    causal_conv1d_fn = causal_conv1d_fn_cuda
elif is_npu():
    from sgl_kernel_npu.fla.fused_gdn_gating import fused_gdn_gating_npu
    from sgl_kernel_npu.mamba.causal_conv1d import (
        causal_conv1d_fn_npu,
        causal_conv1d_update_npu,
    )

    fused_gdn_gating = fused_gdn_gating_npu
    causal_conv1d_fn = causal_conv1d_fn_npu
    causal_conv1d_update = causal_conv1d_update_npu
elif is_cpu():
    from sgl_kernel.mamba import causal_conv1d_fn_cpu, causal_conv1d_update_cpu

    causal_conv1d_fn = causal_conv1d_fn_cpu
    causal_conv1d_update = causal_conv1d_update_cpu
    fused_gdn_gating = torch.ops.sgl_kernel.fused_gdn_gating_cpu


class GDNKernelDispatcher:
    """Dispatches GDN kernel calls to the appropriate backend per mode."""

    def __init__(
        self,
        decode_backend: LinearAttnKernelBackend,
        prefill_backend: LinearAttnKernelBackend,
    ):
        triton_kernel = TritonGDNKernel()

        if decode_backend.is_triton():
            self.decode_kernel = triton_kernel
        elif decode_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("GDN CuTe DSL backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
                CuteDSLGDNKernel,
            )

            self.decode_kernel = CuteDSLGDNKernel()
        elif decode_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                FlashInferGDNKernel,
            )

            flashinfer_kernel = FlashInferGDNKernel()
            self.decode_kernel = flashinfer_kernel
        else:
            raise ValueError(f"Unsupported GDN decode backend: {decode_backend}")

        if prefill_backend.is_triton():
            self.extend_kernel = triton_kernel
        elif prefill_backend.is_cutedsl():
            raise ValueError(
                "CuTe DSL backend only supports decode, not prefill. "
                "Use --linear-attn-prefill-backend triton instead."
            )
        elif prefill_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            # Reuse the FlashInfer kernel if already created for decode
            if decode_backend.is_flashinfer():
                self.extend_kernel = flashinfer_kernel
            else:
                from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                    FlashInferGDNKernel,
                )

                flashinfer_kernel = FlashInferGDNKernel()
                self.extend_kernel = flashinfer_kernel
        else:
            raise ValueError(f"Unsupported GDN prefill backend: {prefill_backend}")

        # Verify kernel: use FlashInfer if either decode or prefill selected it
        if decode_backend.is_flashinfer() or prefill_backend.is_flashinfer():
            self.verify_kernel = flashinfer_kernel
        else:
            self.verify_kernel = triton_kernel

        self.supports_packed_decode = getattr(
            self.decode_kernel, "supports_packed_decode", False
        )

        rank0_log(
            f"GDN kernel dispatcher: decode={self.decode_kernel.__class__.__name__}, "
            f"extend={self.extend_kernel.__class__.__name__}, "
            f"verify={self.verify_kernel.__class__.__name__} "
            f"packed_decode={self.supports_packed_decode}"
        )

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        """Attempt packed decode. Returns output tensor or None if
        the decode kernel does not support packed decode."""
        if not self.supports_packed_decode:
            return None
        return self.decode_kernel.packed_decode(
            mixed_qkv,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            **kwargs,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self.decode_kernel.decode(
            q,
            k,
            v,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> tuple:
        return self.extend_kernel.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self.verify_kernel.target_verify(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )


class GDNAttnBackend(MambaAttnBackendBase):
    """Attention backend for GDN (Gated Delta Network) linear attention."""

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        self.conv_states_shape = (
            model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape
        )
        if not is_cpu() and not is_npu():
            assert (
                self.conv_states_shape[-1] < FLA_CHUNK_SIZE
            ), f"{self.conv_states_shape[-1]=} should be less than {FLA_CHUNK_SIZE}"

        decode_backend = get_linear_attn_decode_backend()
        prefill_backend = get_linear_attn_prefill_backend()
        self.kernel_dispatcher = GDNKernelDispatcher(decode_backend, prefill_backend)
        self.gdn_state_interface_mode = str(
            model_runner.server_args.gdn_state_interface_mode
        ).lower()
        self._gdn_active_workspace = None
        self._gdn_graph_dummy_workspace = None
        self._gdn_workspace_address_captured = False
        self._gdn_index_address_captured = False
        self._gdn_active_row_ids = None
        self._gdn_active_local_indices = None
        self._gdn_active_global_slots = None
        self.gdn_active_workspace_capacity = 0
        self.gdn_active_workspace_shape = None
        self.gdn_active_workspace_bytes = 0
        if self.gdn_state_interface_mode in (
            "active_workspace_proto",
            "packed_authority",
        ):
            # Bound the reusable buffer by CUDA-graph active capacity, not by
            # the persistent request pool. Eager-only execution starts at one
            # row and grows to the largest active batch observed.
            graph_capacity = (
                1
                if model_runner.server_args.disable_cuda_graph
                else int(model_runner.server_args.cuda_graph_max_bs or 1)
            )
            mamba_pool = model_runner.req_to_token_pool.mamba_pool
            if self.gdn_state_interface_mode == "packed_authority":
                packed = mamba_pool.gdn_packed_state
                if packed is None or mamba_pool.mamba_cache.temporal is not None:
                    raise RuntimeError(
                        "packed_authority requires packed storage and temporal=None"
                    )
                direct_dual_workspace_bypass = (
                    packed.codec.config.axis == "DUAL"
                    and packed.fused_dual_axis_writeback
                    and os.environ.get("REPLAYSSM_DIRECT_DUAL_PACKED_READ", "1")
                    != "0"
                    and os.environ.get(
                        "REPLAYSSM_DIRECT_DUAL_PACKED_WRITEBACK", "1"
                    )
                    != "0"
                    and graph_capacity
                    <= int(
                        os.environ.get(
                            "REPLAYSSM_DIRECT_DUAL_PACKED_WRITEBACK_MAX_BATCH",
                            "128",
                        )
                    )
                )
                self._allocate_gdn_active_workspace(
                    1 if direct_dual_workspace_bypass else graph_capacity,
                    packed.logical_row_shape,
                    torch.bfloat16,
                    packed.qdata.device,
                    index_capacity=graph_capacity,
                )
                rank0_log("BF16_TEMPORAL_AUTHORITATIVE = false")
                rank0_log("PHYSICAL_PACKED_AUTHORITY = true")
                rank0_log("NO_GDN_PERSISTENT_FP_SHADOW = true")
            else:
                temporal_template = mamba_pool.mamba_cache.temporal[0]
                self._allocate_gdn_active_workspace(
                    graph_capacity,
                    tuple(temporal_template.shape[1:]),
                    temporal_template.dtype,
                    temporal_template.device,
                )
            rank0_log("PROTO_H0_SOURCE = ACTIVE_WORKSPACE")
            rank0_log("PROTO_HT_DESTINATION = ACTIVE_WORKSPACE")
        self.verify_intermediate_state_indices = torch.arange(
            self.req_to_token_pool.size, dtype=torch.int32, device=model_runner.device
        )

    def _allocate_gdn_active_workspace(
        self,
        capacity: int,
        state_shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        *,
        index_capacity: Optional[int] = None,
    ) -> None:
        """Allocate the B1 FP32 state adapter, bounded by active batch capacity."""
        if getattr(self, '_gdn_workspace_address_captured', False):
            raise RuntimeError('Cannot replace GDN workspace after its address was captured')
        dtype = torch.float32  # Never downcast reconstructed checkpoint state.
        if capacity < 1:
            raise ValueError(f"active workspace capacity must be >= 1, got {capacity}")
        self._gdn_active_workspace = torch.empty(
            (capacity,) + tuple(state_shape),
            dtype=dtype,
            device=device,
        )
        if getattr(self, '_gdn_graph_dummy_workspace', None) is None:
            self._gdn_graph_dummy_workspace = self._gdn_active_workspace[:1]
        index_capacity = capacity if index_capacity is None else index_capacity
        if index_capacity < capacity:
            raise ValueError(
                "active index capacity cannot be smaller than workspace capacity"
            )
        if self._gdn_active_local_indices is None or self._gdn_active_local_indices.numel() < index_capacity:
            if getattr(self, '_gdn_index_address_captured', False):
                raise RuntimeError('Cannot replace GDN indices after CUDA Graph capture')
            self._gdn_active_row_ids = torch.arange(index_capacity, dtype=torch.int32, device=device)
            self._gdn_active_local_indices = torch.empty(index_capacity, dtype=torch.int32, device=device)
            self._gdn_active_global_slots = torch.empty(index_capacity, dtype=torch.long, device=device)
        self.gdn_active_workspace_capacity = capacity
        self.gdn_active_workspace_shape = tuple(self._gdn_active_workspace.shape)
        self._affine_natural = torch.empty(index_capacity, dtype=torch.bool, device=device)
        self._affine_forced = torch.empty(index_capacity, dtype=torch.bool, device=device)
        self._affine_metadata_key = None
        self.gdn_active_workspace_bytes = (
            self._gdn_active_workspace.numel()
            * self._gdn_active_workspace.element_size()
        )
        # Expose the reusable per-layer transient footprint for the formal
        # memory audit.  It is a flush destination only for direct V-axis
        # packed reads, not a persistent checkpoint authority.
        mamba_pool = self.req_to_token_pool.mamba_pool
        mamba_pool.gdn_active_workspace_bytes_per_layer = int(
            self.gdn_active_workspace_bytes
        )

    def _gather_gdn_active_workspace(
        self, ssm_states: torch.Tensor, global_slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather current-layer global rows and return local state indices.

        ``global_slots`` remains the ring ownership vector. The returned local
        indices are used only for h0/ht. Negative padded rows remain negative
        for the kernel while their physical gather uses the padded slot 0.
        """
        batch_size = int(global_slots.shape[0])
        if batch_size > self.gdn_active_workspace_capacity:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "active_workspace_proto cannot grow during CUDA graph capture; "
                    f"capacity={self.gdn_active_workspace_capacity}, batch={batch_size}."
                )
            self._allocate_gdn_active_workspace(
                batch_size,
                tuple(ssm_states.shape[1:]),
                ssm_states.dtype,
                ssm_states.device,
            )

        workspace = self._gdn_active_workspace[:batch_size]
        local_indices = self._gdn_active_local_indices[:batch_size]
        safe_global_slots = self._gdn_active_global_slots[:batch_size]
        safe_global_slots.copy_(global_slots)
        safe_global_slots.clamp_(min=0)
        torch.index_select(ssm_states, 0, safe_global_slots, out=workspace)
        local_indices.copy_(self._gdn_active_row_ids[:batch_size])
        local_indices.masked_fill_(global_slots < 0, -1)
        return workspace, local_indices, safe_global_slots

    def _prepare_gdn_packed_workspace(
        self,
        layer_id: int,
        global_slots: torch.Tensor,
        *,
        load_checkpoint: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Prepare compact BF16 rows without constructing a global FP shadow."""
        packed = self.req_to_token_pool.mamba_pool.gdn_packed_state
        if packed is None:
            raise RuntimeError("packed_authority storage is missing")
        batch_size = int(global_slots.shape[0])
        direct_vaxis_read = (
            packed.codec.config.axis == "V"
            and packed.codec.config.group_size == 32
            and packed.codec.rounding == "nearest"
            and load_checkpoint
            and os.environ.get("REPLAYSSM_DIRECT_PACKED_WRITEBACK", "1") != "0"
        )
        direct_dual_read = (
            packed.codec.config.axis == "DUAL"
            and load_checkpoint
            and os.environ.get("REPLAYSSM_DIRECT_DUAL_PACKED_READ", "1") != "0"
        )
        direct_dual_writeback = (
            direct_dual_read
            and packed.fused_dual_axis_writeback
            and batch_size
            <= int(
                os.environ.get(
                    "REPLAYSSM_DIRECT_DUAL_PACKED_WRITEBACK_MAX_BATCH", "128"
                )
            )
            and os.environ.get("REPLAYSSM_DIRECT_DUAL_PACKED_WRITEBACK", "1")
            != "0"
            and os.environ.get("REPLAYSSM_GRAPH_FLUSH_VARIANT") != "0"
        )
        direct_packed_read = direct_vaxis_read or direct_dual_read
        direct_workspace_bypass = (
            direct_vaxis_read
            or direct_dual_writeback
            or (
                direct_dual_read
                and os.environ.get("REPLAYSSM_GRAPH_FLUSH_VARIANT") == "0"
            )
        )
        if torch.cuda.is_current_stream_capturing():
            self._gdn_index_address_captured = True
            if not direct_workspace_bypass:
                self._gdn_workspace_address_captured = True
        if direct_workspace_bypass:
            # Decode reads the packed authority directly. Keep one dummy BF16
            # row only because the common kernel ABI still carries h0/ht;
            # all real rows are addressed by ring_state_indices in qdata.
            # Retain the maximum transient destination and all captured
            # addresses across mixed B<=128 fused and B512 dedicated graphs.
                # A backend assembled directly by a graph test may already own
                # a larger workspace.  It is ABI-only on this route, so capture
                # can safely retain the allocation and address row zero without
                # a forbidden allocator call.  Production construction above
                # allocates exactly one row before graph capture starts.
            if batch_size > self._gdn_active_local_indices.numel():
                if torch.cuda.is_current_stream_capturing() or self._gdn_index_address_captured:
                    raise RuntimeError("packed_authority index buffers cannot grow in capture")
                self._gdn_active_local_indices = torch.empty(
                    batch_size, dtype=torch.int32, device=packed.qdata.device
                )
                self._gdn_active_global_slots = torch.empty(
                    batch_size, dtype=torch.long, device=packed.qdata.device
                )
        elif batch_size > self.gdn_active_workspace_capacity:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("packed_authority workspace cannot grow in capture")
            self._allocate_gdn_active_workspace(
                batch_size,
                packed.logical_row_shape,
                torch.bfloat16,
                packed.qdata.device,
            )
        workspace = self._gdn_graph_dummy_workspace if direct_workspace_bypass else self._gdn_active_workspace[:batch_size]
        local_indices = self._gdn_active_local_indices[:batch_size]
        safe_global_slots = self._gdn_active_global_slots[:batch_size]
        capturing = torch.cuda.is_current_stream_capturing()
        graph_metadata = os.environ.get("REPLAYSSM_AFFINE_GRAPH_METADATA_FUSION", "0") == "1"
        affine_fast = (packed.codec.config.scheme == "asymmetric"
            and direct_dual_read
            and (direct_dual_writeback or graph_metadata)
            and (not capturing or graph_metadata)
            and os.environ.get("REPLAYSSM_AFFINE_METADATA_FUSION", "1") == "1")
        self._affine_metadata_ready = False
        if affine_fast:
            if batch_size > self._affine_natural.numel():
                raise RuntimeError("affine metadata exceeds preallocated capacity")
            positions = self.forward_metadata.replayssm_write_pos
            forced = self.forward_metadata.replayssm_force_flush
            # Capture and warmup can reuse the same metadata tensor objects.
            # Emit the producer on the first GDN layer of EVERY forward,
            # including repeated capture of the same shape. Graph replay then
            # reruns that node with device-resident slots/cursors/masks.
            key = (id(global_slots), id(positions), id(forced), batch_size,
                   capturing, direct_workspace_bypass)
            if layer_id == 0 or self._affine_metadata_key != key:
                from sglang.srt.layers.attention.linear.kernels.affine_decode_metadata import prepare_affine_metadata
                prepare_affine_metadata(global_slots, positions, forced, local_indices,
                    safe_global_slots, self._affine_natural[:batch_size], self._affine_forced[:batch_size],
                    zero_local=direct_workspace_bypass)
                self._affine_metadata_key = key
            self._affine_metadata_ready = True
            return workspace, local_indices, safe_global_slots, layer_id
        safe_global_slots.copy_(global_slots)
        safe_global_slots.clamp_(min=0)
        # Direct packed read/write uses the workspace only as an ABI placeholder.
        # Other routes retain a full compact BF16 flush destination.
        if load_checkpoint and not direct_packed_read:
            if torch.cuda.is_current_stream_capturing():
                workspace.copy_(packed.load_rows_graph(layer_id, safe_global_slots))
            else:
                workspace.copy_(packed.load_rows(layer_id, safe_global_slots))
        elif not direct_dual_read:
            workspace.zero_()
        if not direct_dual_read:
            workspace[global_slots < 0] = 0
        if direct_workspace_bypass:
            local_indices.zero_()
        else:
            local_indices.copy_(self._gdn_active_row_ids[:batch_size])
        local_indices.masked_fill_(global_slots < 0, -1)
        return workspace, local_indices, safe_global_slots, layer_id

    def _commit_gdn_packed_flushes(
        self,
        *,
        packed_layer_id: int,
        global_slots: torch.Tensor,
        workspace: torch.Tensor,
        write_pos: torch.Tensor,
        force_flush: Optional[torch.Tensor],
        step: int,
    ) -> int:
        if (
            torch.cuda.is_current_stream_capturing()
            and os.environ.get("REPLAYSSM_GRAPH_FLUSH_VARIANT") == "0"
        ):
            # The host selected the D16 non-flush graph from CPU sequence
            # lengths.  Omit the writeback and telemetry nodes entirely.
            return 0
        packed = self.req_to_token_pool.mamba_pool.gdn_packed_state
        assert packed is not None
        direct_dual_writeback = (
            packed.codec.config.axis == "DUAL"
            and packed.fused_dual_axis_writeback
            and int(global_slots.numel())
            <= int(
                os.environ.get(
                    "REPLAYSSM_DIRECT_DUAL_PACKED_WRITEBACK_MAX_BATCH", "128"
                )
            )
            and os.environ.get("REPLAYSSM_DIRECT_DUAL_PACKED_WRITEBACK", "1")
            != "0"
            and os.environ.get("REPLAYSSM_GRAPH_FLUSH_VARIANT") != "0"
        )
        capturing = torch.cuda.is_current_stream_capturing()
        graph_metadata = os.environ.get("REPLAYSSM_AFFINE_GRAPH_METADATA_FUSION", "0") == "1"
        if (packed.codec.config.scheme == "asymmetric" and getattr(self, "_affine_metadata_ready", False)
                and self._affine_metadata_key is not None
                and (not capturing or graph_metadata)):
            n = global_slots.numel()
            packed.commit_checkpoint_rows_graph_combined(packed_layer_id,
                self._gdn_active_global_slots[:n], workspace,
                self._affine_natural[:n], self._affine_forced[:n],
                qdata_already_written=direct_dual_writeback)
            return 0
        positions = write_pos.reshape(-1)
        forced = (
            torch.zeros_like(positions, dtype=torch.bool)
            if force_flush is None
            else force_flush.reshape(-1).bool()
        )
        valid = global_slots.reshape(-1) >= 0
        natural = (positions == 15) & valid & ~forced
        forced = forced & valid
        if torch.cuda.is_current_stream_capturing() or packed.codec.config.scheme == "asymmetric":
            packed.commit_checkpoint_rows_graph_combined(
                packed_layer_id,
                global_slots,
                workspace,
                natural,
                forced,
                qdata_already_written=direct_dual_writeback,
            )
            return 0
        count = 0
        for reason, mask in (("natural", natural), ("force", forced)):
            rows = torch.where(mask)[0]
            if rows.numel() == 0:
                continue
            selected_slots = global_slots.long().index_select(0, rows)
            if (
                direct_dual_writeback
                or (
                    packed.codec.config.axis == "V"
                    and packed.codec.config.group_size == 32
                    and packed.codec.rounding == "nearest"
                    and os.environ.get("REPLAYSSM_DIRECT_PACKED_WRITEBACK", "1")
                    != "0"
                )
            ):
                count += packed.note_direct_checkpoint_rows(
                    packed_layer_id,
                    selected_slots,
                    reason=reason,
                    step=step,
                )
            else:
                count += packed.commit_checkpoint_rows(
                    packed_layer_id,
                    selected_slots,
                    workspace.index_select(0, rows),
                    reason=reason,
                    step=step,
                )
        return count

    @staticmethod
    def _scatter_gdn_active_workspace(
        ssm_states: torch.Tensor,
        workspace: torch.Tensor,
        safe_global_slots: torch.Tensor,
    ) -> None:
        """Scatter B1 workspace rows back to their matched global slots."""
        ssm_states.index_copy_(0, safe_global_slots, workspace)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        super().init_forward_metadata(forward_batch)
        self._affine_metadata_key = None
        if self.forward_metadata.has_mamba_track_mask:
            self.forward_metadata.mamba_track_mask_indices = (
                forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
            )
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[
                    self.forward_metadata.mamba_track_mask_indices
                ]
            )

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices
        # GDN ReplaySSM (slice 1a): per-layer ring slices + the once-per-forward
        # per-row write cursor. All None unless --enable-linear-replayssm, so the
        # legacy dispatch below is byte-identical when the flag is off.
        replayssm_write_pos = self.forward_metadata.replayssm_write_pos
        # GDN ReplaySSM (slice 2b): per-row force-flush at radix track
        # boundaries (None unless --enable-linear-replayssm). When present the
        # kernel folds the ring into temporal[slot] on the snapshot steps.
        replayssm_force_flush = self.forward_metadata.replayssm_force_flush
        replayssm_d = layer_cache.replayssm_d
        replayssm_k = layer_cache.replayssm_k
        replayssm_g = layer_cache.replayssm_g

        kernel_ssm_states = ssm_states
        kernel_cache_indices = cache_indices
        replayssm_ring_indices = None
        workspace_global_slots = None
        packed_layer_id = None
        if self.gdn_state_interface_mode == "active_workspace_proto":
            if any(
                value is None
                for value in (
                    replayssm_d,
                    replayssm_k,
                    replayssm_g,
                    replayssm_write_pos,
                )
            ):
                raise RuntimeError(
                    "active_workspace_proto requires the GDN ReplaySSM decode path; "
                    "enable --enable-linear-replayssm explicitly."
                )
            (
                kernel_ssm_states,
                kernel_cache_indices,
                workspace_global_slots,
            ) = self._gather_gdn_active_workspace(ssm_states, cache_indices)
            replayssm_ring_indices = cache_indices
        elif self.gdn_state_interface_mode == "packed_authority":
            if any(
                value is None
                for value in (
                    replayssm_d,
                    replayssm_k,
                    replayssm_g,
                    replayssm_write_pos,
                )
            ):
                raise RuntimeError("packed_authority requires the ReplaySSM path")
            if ssm_states is not None:
                raise RuntimeError("packed_authority detected a persistent FP shadow")
            if self.forward_metadata.has_mamba_track_mask:
                raise RuntimeError("packed_authority does not support radix state tracking")
            packed_layer_id = self.req_to_token_pool.mamba_map[layer.layer_id]
            (
                kernel_ssm_states,
                kernel_cache_indices,
                workspace_global_slots,
                _,
            ) = self._prepare_gdn_packed_workspace(
                packed_layer_id, cache_indices, load_checkpoint=True
            )
            replayssm_ring_indices = cache_indices

        assert isinstance(mixed_qkv, torch.Tensor)
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_states,
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=cache_indices,
        )

        # Skip split + reshape + separate gating kernel by consuming
        # the packed mixed_qkv directly in a single fused Triton kernel.
        if self.kernel_dispatcher.supports_packed_decode:
            core_attn_out = self.kernel_dispatcher.packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=kernel_ssm_states,
                cache_indices=kernel_cache_indices,
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
                replayssm_d=replayssm_d,
                replayssm_k=replayssm_k,
                replayssm_g=replayssm_g,
                replayssm_write_pos=replayssm_write_pos,
                replayssm_force_flush=replayssm_force_flush,
                replayssm_ring_indices=replayssm_ring_indices,
                packed_authority=(
                    self.req_to_token_pool.mamba_pool.gdn_packed_state
                    if self.gdn_state_interface_mode == "packed_authority"
                    else None
                ),
                packed_layer_id=packed_layer_id,
            )
            if (
                workspace_global_slots is not None
                and self.gdn_state_interface_mode == "active_workspace_proto"
            ):
                self._scatter_gdn_active_workspace(
                    ssm_states, kernel_ssm_states, workspace_global_slots
                )
            mamba_pool = self.req_to_token_pool.mamba_pool
            if self.gdn_state_interface_mode == "packed_authority":
                packed = mamba_pool.gdn_packed_state
                if (
                    packed is not None
                    and (
                        packed.codec.config.axis == "DUAL"
                        or (
                            packed.codec.config.axis == "V"
                            and packed.codec.config.group_size == 32
                            and packed.codec.rounding == "nearest"
                        )
                    )
                ):
                    packed.note_fused_readout()
                qdq_count = self._commit_gdn_packed_flushes(
                    packed_layer_id=packed_layer_id,
                    global_slots=cache_indices,
                    workspace=kernel_ssm_states,
                    write_pos=replayssm_write_pos,
                    force_flush=replayssm_force_flush,
                    step=getattr(mamba_pool, "replayssm_decode_step", 0),
                )
            else:
                qdq_count = mamba_pool.shadow_qdq_checkpoints(
                    ssm_states,
                    cache_indices,
                    replayssm_write_pos,
                    replayssm_force_flush,
                    layer_id=layer.layer_id,
                    kind="gdn",
                    step=getattr(mamba_pool, "replayssm_decode_step", 0),
                )
            lifecycle_path = os.environ.get("REPLAYSSM_LIFECYCLE_PATH")
            if (
                lifecycle_path
                and not torch.cuda.is_current_stream_capturing()
                and layer.layer_id == 0
                and replayssm_write_pos is not None
            ):
                before = replayssm_write_pos.detach().reshape(-1).cpu().tolist()
                after = mamba_pool.replayssm_write_pos[cache_indices.to(torch.long)].detach().reshape(-1).cpu().tolist()
                ff = replayssm_force_flush.detach().reshape(-1).cpu().tolist() if replayssm_force_flush is not None else [0] * len(before)
                for bi, (bp, ap) in enumerate(zip(before, after)):
                    row = {
                        "decode_step": int(getattr(mamba_pool, "replayssm_decode_step", 0)),
                        "layer": 0,
                        "write_pos_before": int(bp),
                        "write_pos_after": int(ap),
                        "ring_position": int(bp),
                        "natural_flush": bool(int(bp) == int(mamba_pool.linear_replayssm_cache_len) - 1),
                        "force_flush": bool(int(ff[bi]) != 0),
                        "checkpoint_write": bool(int(qdq_count) > 0),
                        "qdq_event": bool(int(qdq_count) > 0),
                        "qdq_mode": str(getattr(mamba_pool, "replayssm_state_qdq_mode", "none")),
                    }
                    with open(lifecycle_path, "a", encoding="utf-8") as lf:
                        lf.write(json.dumps(row, sort_keys=True) + chr(10))
            if self.gdn_state_interface_mode != "packed_authority":
                self._track_mamba_state_decode(
                    forward_batch, conv_states, ssm_states, cache_indices
                )
            return core_attn_out

        if self.gdn_state_interface_mode == "packed_authority":
            raise RuntimeError(
                "packed_authority requires the packed Triton ReplaySSM decode kernel"
            )
        query, key, value = torch.split(
            mixed_qkv,
            [layer.q_dim, layer.k_dim, layer.v_dim],
            dim=-1,
        )
        # Reshape from [bs, h*d] to [1, bs, h, d]
        bs = forward_batch.batch_size
        query = query.view(1, bs, layer.num_q_heads, layer.head_q_dim)
        key = key.view(1, bs, layer.num_k_heads, layer.head_k_dim)
        value = value.view(1, bs, layer.num_v_heads, layer.head_v_dim)

        core_attn_out = self.kernel_dispatcher.decode(
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
        )

        self._track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices
        )

        return core_attn_out

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        assert isinstance(mixed_qkv, torch.Tensor)
        seq_len = mixed_qkv.shape[0]

        is_target_verify = forward_batch.forward_mode.is_target_verify()
        forward_metadata = self.forward_metadata

        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices
        retrieve_next_token = forward_metadata.retrieve_next_token
        retrieve_next_sibling = forward_metadata.retrieve_next_sibling
        retrieve_parent_token = forward_metadata.retrieve_parent_token

        mamba_cache_params = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal
        if is_target_verify:
            assert isinstance(mamba_cache_params, MambaPool.SpeculativeState)
            intermediate_state_cache = mamba_cache_params.intermediate_ssm
            intermediate_conv_window_cache = (
                mamba_cache_params.intermediate_conv_window[0]
            )
            intermediate_state_indices = self.verify_intermediate_state_indices
        else:
            has_initial_states = forward_batch.extend_prefix_lens > 0

        kernel_ssm_states = ssm_states
        kernel_cache_indices = cache_indices
        packed_layer_id = None
        if self.gdn_state_interface_mode == "packed_authority":
            if is_target_verify:
                raise RuntimeError("packed_authority does not support target verify")
            if forward_metadata.has_mamba_track_mask:
                raise RuntimeError("packed_authority does not support radix state tracking")
            if bool(has_initial_states.any().item()):
                raise RuntimeError("packed_authority requires zero-prefix prefill")
            if ssm_states is not None:
                raise RuntimeError("packed_authority detected a persistent FP shadow")
            packed_layer_id = self.req_to_token_pool.mamba_map[layer.layer_id]
            (
                kernel_ssm_states,
                kernel_cache_indices,
                _,
                _,
            ) = self._prepare_gdn_packed_workspace(
                packed_layer_id, cache_indices, load_checkpoint=False
            )

        if is_target_verify:
            batch_size = seq_len // forward_batch.spec_info.draft_token_num
            draft_token_num = forward_batch.spec_info.draft_token_num
            mixed_qkv_reshaped = mixed_qkv.view(
                batch_size, draft_token_num, -1
            ).transpose(1, 2)
            mixed_qkv_processed = causal_conv1d_update(
                mixed_qkv_reshaped,
                conv_states,
                layer.conv_weights,
                layer.bias,
                layer.activation,
                conv_state_indices=cache_indices[:batch_size],
                intermediate_conv_window=intermediate_conv_window_cache,
                intermediate_state_indices=intermediate_state_indices[:batch_size],
                retrieve_next_token=retrieve_next_token,
                retrieve_next_sibling=retrieve_next_sibling,
                retrieve_parent_token=retrieve_parent_token,
            )
            mixed_qkv = mixed_qkv_processed.transpose(1, 2).view(seq_len, -1)
        else:
            mixed_qkv = mixed_qkv.transpose(0, 1)
            if forward_metadata.has_mamba_track_mask:
                mixed_qkv_to_track = mixed_qkv[
                    :, forward_metadata.track_conv_indices
                ].transpose(0, 1)
                conv_states[forward_metadata.conv_states_mask_indices] = (
                    mixed_qkv_to_track
                )

            mixed_qkv = causal_conv1d_fn(
                mixed_qkv,
                layer.conv_weights,
                layer.bias,
                activation=layer.activation,
                conv_states=conv_states,
                has_initial_state=has_initial_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            ).transpose(0, 1)[:seq_len]

        query, key, value = torch.split(
            mixed_qkv,
            [layer.q_dim, layer.k_dim, layer.v_dim],
            dim=-1,
        )

        actual_seq_len = query.shape[0]
        query = query.view(1, actual_seq_len, layer.num_q_heads, layer.head_q_dim)
        key = key.view(1, actual_seq_len, layer.num_k_heads, layer.head_k_dim)
        value = value.view(1, actual_seq_len, layer.num_v_heads, layer.head_v_dim)

        if is_target_verify:
            core_attn_out = self.kernel_dispatcher.target_verify(
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                q=query,
                k=key,
                v=value,
                a=a,
                b=b,
                ssm_states=kernel_ssm_states,
                cache_indices=kernel_cache_indices,
                query_start_loc=query_start_loc,
                intermediate_states_buffer=intermediate_state_cache,
                intermediate_state_indices=intermediate_state_indices,
                cache_steps=forward_batch.spec_info.draft_token_num,
                retrieve_parent_token=retrieve_parent_token,
            )
        else:
            g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)
            core_attn_out, last_recurrent_state, h = self.kernel_dispatcher.extend(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                ssm_states=kernel_ssm_states,
                cache_indices=kernel_cache_indices,
                query_start_loc=query_start_loc,
            )

            if (is_npu() or is_cpu()) and last_recurrent_state is not None:
                last_recurrent_state = last_recurrent_state.to(
                    kernel_ssm_states.dtype, copy=False
                )
                kernel_ssm_states[kernel_cache_indices] = last_recurrent_state

            if h is not None and self.gdn_state_interface_mode != "packed_authority":
                self._track_mamba_state_extend(
                    forward_batch, h, ssm_states, forward_metadata
                )
            # Prefill/initial state is an authoritative checkpoint write. It is
            # force-materialized once; no replay ring is touched in this path.
            mamba_pool = self.req_to_token_pool.mamba_pool
            if self.gdn_state_interface_mode == "packed_authority":
                packed = mamba_pool.gdn_packed_state
                assert packed is not None and packed_layer_id is not None
                valid_rows = torch.where(cache_indices >= 0)[0]
                packed.commit_checkpoint_rows(
                    packed_layer_id,
                    cache_indices.long().index_select(0, valid_rows),
                    kernel_ssm_states.index_select(0, valid_rows),
                    reason="prefill",
                    step=getattr(mamba_pool, "replayssm_decode_step", 0),
                )
            elif getattr(mamba_pool, "replayssm_state_qdq_mode", "none") != "none":
                mamba_pool.shadow_qdq_checkpoints(
                    ssm_states,
                    cache_indices,
                    torch.zeros_like(cache_indices),
                    torch.ones_like(cache_indices),
                    layer_id=layer.layer_id,
                    kind="gdn_prefill",
                    step=getattr(mamba_pool, "replayssm_decode_step", 0),
                )

        return core_attn_out
