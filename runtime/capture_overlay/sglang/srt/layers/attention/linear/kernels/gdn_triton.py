import os

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import is_cpu, is_npu

if not is_cpu():
    from sglang.srt.layers.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.srt.layers.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from sglang.srt.layers.attention.fla.fused_recurrent_linear_replayssm import (
        fused_recurrent_gdn_replayssm_decode,
    )
    from sglang.srt.layers.attention.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

if is_npu():
    from sgl_kernel_npu.fla.chunk import chunk_gated_delta_rule_npu
    from sgl_kernel_npu.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update_npu,
    )

    chunk_gated_delta_rule = chunk_gated_delta_rule_npu
    fused_sigmoid_gating_delta_rule_update = fused_sigmoid_gating_delta_rule_update_npu
elif is_cpu():
    from sgl_kernel.mamba import chunk_gated_delta_rule_cpu

    chunk_gated_delta_rule = chunk_gated_delta_rule_cpu
    fused_sigmoid_gating_delta_rule_update = (
        torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu
    )


class TritonGDNKernel(LinearAttnKernelBase):
    """Triton-based kernel for GDN (Gated Delta Network) linear attention."""

    supports_packed_decode: bool = not is_cpu() and not is_npu()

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
    ) -> torch.Tensor:
        """Packed decode fast path: fuse QKV extraction + gating + recurrent
        update into a single Triton kernel, eliminating intermediate tensors
        and extra kernel launches.

        Args:
            mixed_qkv: [B, qkv_dim] packed projection output after conv1d.
            a, b: [B, HV] gating inputs.
            A_log: [HV] log-space decay parameter.
            dt_bias: [HV] time-step bias.
            scale: attention scale factor (typically head_k_dim ** -0.5).
            ssm_states: [num_slots, HV, V, K] full state pool.
            cache_indices: [B] per-request checkpoint-state row indices. These
                are global slots in legacy mode and compact local rows in the
                B1 active-workspace prototype.
            num_v_heads: number of value heads (after TP sharding).
            head_v_dim: dimension per value head.

        Returns:
            output tensor of shape [1, B, HV, V] matching the existing
            decode kernel output layout.
        """
        B = mixed_qkv.shape[0]
        # Packed kernel expects output shape [B, 1, HV, V]
        out = mixed_qkv.new_empty(B, 1, num_v_heads, head_v_dim)

        # GDN ReplaySSM buffered decode (slice 1a). Drop-in for the packed
        # decode: same args plus the three per-layer ring caches and the
        # per-row write cursor. When any ring tensor / cursor is None (flag
        # off) we fall through to the byte-identical legacy path below.
        replayssm_d = kwargs.get("replayssm_d")
        replayssm_k = kwargs.get("replayssm_k")
        replayssm_g = kwargs.get("replayssm_g")
        replayssm_write_pos = kwargs.get("replayssm_write_pos")
        # GDN ReplaySSM (slice 2b): optional per-row force-flush (radix track
        # boundary). None when radix tracking is off / flag off; the kernel
        # treats None as "no forced flush" (byte-identical to slice 1a/1b).
        replayssm_force_flush = kwargs.get("replayssm_force_flush")
        if (
            replayssm_d is not None
            and replayssm_k is not None
            and replayssm_g is not None
            and replayssm_write_pos is not None
        ):
            packed_owner = kwargs.get("packed_authority")
            packed_vaxis = (
                packed_owner is not None
                and packed_owner.codec.config.axis == "V"
                and packed_owner.codec.config.group_size == 32
                and packed_owner.codec.rounding == "nearest"
            )
            packed_dual = (
                packed_owner is not None
                and packed_owner.codec.config.axis == "DUAL"
                and os.environ.get("REPLAYSSM_DIRECT_DUAL_PACKED_READ", "1") != "0"
            )
            packed_qdata = None
            value_fwht = packed_owner is not None and packed_owner.uses_value_fwht(
                kwargs.get("packed_layer_id")
            )
            if value_fwht and not packed_dual:
                raise ValueError("Value FWHT requires fused packed Dual-Axis read")
            packed_scale = None
            packed_scale_k = None
            packed_zero_point = None
            packed_bits = 0
            packed_asymmetric = False
            packed_group_size = 1
            packed_layer_id = None
            packed_event_counter = None
            packed_rounding_seed = 0
            packed_stochastic = False
            packed_num_slots = 1
            if packed_vaxis:
                packed_layer_id = kwargs.get("packed_layer_id")
                if packed_layer_id is None:
                    raise ValueError("packed V-axis decode requires packed_layer_id")
                packed_qdata = packed_owner.qdata[packed_layer_id]
                packed_scale = packed_owner.scale[packed_layer_id]
                if packed_owner.zero_point is None:
                    packed_zero_point = torch.zeros_like(packed_scale, dtype=torch.uint8)
                else:
                    packed_zero_point = packed_owner.zero_point[packed_layer_id]
                packed_bits = packed_owner.codec.config.bits
                packed_asymmetric = packed_owner.codec.config.scheme == "asymmetric"
                packed_group_size = packed_owner.codec.config.group_size
                packed_scale_k = packed_scale
            elif packed_dual:
                packed_layer_id = kwargs.get("packed_layer_id")
                if packed_layer_id is None:
                    raise ValueError("packed Dual-Axis decode requires packed_layer_id")
                packed_qdata = packed_owner.qdata[packed_layer_id]
                packed_scale = packed_owner._layer_scale_v[packed_layer_id]
                packed_scale_k = packed_owner.scale_k[packed_layer_id]
                packed_zero_point = packed_qdata
                if packed_owner.codec.config.scheme == "asymmetric":
                    packed_asymmetric = True
                    packed_zero_point = packed_owner._layer_zero_point_v[packed_layer_id]
                packed_bits = 4
                packed_group_size = 1
                packed_event_counter = packed_owner.graph_event_counter
                packed_rounding_seed = int(packed_owner.codec.rounding_seed)
                packed_stochastic = packed_owner.codec.rounding == "stochastic"
                packed_num_slots = int(packed_owner.num_slots)
            # The packed Dual-Axis program uses 254 registers/thread on SM80.
            # With the same tile, grid, and two-warps mapping, one software
            # pipeline stage is faster for Nearest at B64/B128.  Keep the
            # established three-stage launch for small batches and Stochastic;
            # the SR flush specialization does not pass the full-model stage-1
            # CUDA-graph smoke test.
            packed_dual_nearest_large_batch = (
                packed_dual and not packed_stochastic and B >= 64
            )
            # Launch-geometry override.  The GPU6 minimal fix defaults all
            # Dual-Axis direct writeback to two warps; the environment override
            # retains the original B1-NR four-warp specialization for an exact
            # regression control.  This changes no quantization math, flush
            # semantics, pointer ownership, or Graph enablement.
            packed_dual_nearest_warps = int(
                os.environ.get(
                    "REPLAYSSM_DIRECT_DUAL_NEAREST_NUM_WARPS",
                    "2",
                )
            )
            if packed_dual_nearest_warps not in (1, 2, 4, 8):
                raise ValueError(
                    "REPLAYSSM_DIRECT_DUAL_NEAREST_NUM_WARPS must be 1, 2, 4, or 8"
                )
            # The non-flush CUDA-graph variant is captured with no force-flush
            # work by contract. Keep the pointer ABI inside the Triton wrapper
            # but omit the device-side force-flush load/branch for this variant.
            packed_graph_nonflush = (
                packed_dual
                and os.environ.get("REPLAYSSM_GRAPH_FLUSH_VARIANT") == "0"
            )
            fused_recurrent_gdn_replayssm_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=ssm_states,
                d_cache=replayssm_d,
                k_cache=replayssm_k,
                g_cache=replayssm_g,
                out=out,
                ssm_state_indices=cache_indices,
                ring_state_indices=kwargs.get("replayssm_ring_indices"),
                write_pos=replayssm_write_pos,
                force_flush=None if packed_graph_nonflush else replayssm_force_flush,
                use_qk_l2norm_in_kernel=True,
                packed_qdata=packed_qdata,
                packed_scale=packed_scale,
                packed_scale_k=packed_scale_k,
                packed_zero_point=packed_zero_point,
                packed_vaxis=packed_vaxis,
                packed_dual=packed_dual,
                value_fwht=value_fwht,
                packed_bits=packed_bits,
                packed_asymmetric=packed_asymmetric,
                packed_group_size=packed_group_size,
                packed_writeback=(
                    (
                        packed_vaxis
                        and os.environ.get("REPLAYSSM_DIRECT_PACKED_WRITEBACK", "1")
                        != "0"
                    )
                    or (
                        packed_dual
                        and packed_owner.fused_dual_axis_writeback
                        and B
                        <= int(
                            os.environ.get(
                                "REPLAYSSM_DIRECT_DUAL_PACKED_WRITEBACK_MAX_BATCH", "128"
                            )
                        )
                        and os.environ.get(
                            "REPLAYSSM_DIRECT_DUAL_PACKED_WRITEBACK", "1"
                        )
                        != "0"
                        and os.environ.get("REPLAYSSM_GRAPH_FLUSH_VARIANT") != "0"
                    )
                ),
                packed_stochastic=packed_stochastic,
                packed_rounding_seed=packed_rounding_seed,
                packed_event_counter=packed_event_counter,
                packed_layer_id=(0 if packed_layer_id is None else packed_layer_id),
                packed_num_slots=packed_num_slots,
                # SR adds stateless counter-hash work to the packed read/write
                # path.  Two warps is a launch candidate under validation:
                # current B1 Graph-ON evidence passes, but it does not establish
                # a root cause or general stability.  Keep the program and RNG
                # mapping unchanged; Nearest geometry remains the reference.
                num_warps=(2 if packed_stochastic else packed_dual_nearest_warps)
                if packed_dual
                else 1,
                num_stages=1 if packed_dual_nearest_large_batch else 3,
            )
            return out.transpose(0, 1)

        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=ssm_states,
            out=out,
            ssm_state_indices=cache_indices,
            use_qk_l2norm_in_kernel=True,
        )

        # Convert [B, 1, HV, V] → [1, B, HV, V] to match existing output
        # layout. transpose() returns a view — zero cost.
        return out.transpose(0, 1)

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
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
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
        recurrent_state = ssm_states
        recurrent_state_indices_args = {"initial_state_indices": cache_indices}
        if is_npu() or is_cpu():
            recurrent_state = ssm_states[cache_indices]
            recurrent_state_indices_args = {}
        return chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            cu_seqlens=query_start_loc,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
            **recurrent_state_indices_args,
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
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            # target_verify specific parameters
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
        )
