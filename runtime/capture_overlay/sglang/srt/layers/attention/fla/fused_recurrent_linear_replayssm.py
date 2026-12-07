# Buffered output-only linear-attention decode (ReplaySSM Part A), ported to
# SGLang. Covers BOTH gate granularities with one kernel:
#   * GDN  (``IS_KDA=False``): per-head SCALAR gate ``alpha = exp(g)``.
#   * KDA  (``IS_KDA=True``):  per-K-channel gate ``alpha[k] = exp(g[k])`` —
#     the state decays column-wise, ``S' = S . Diag(alpha) + d k^T``.
# GDN is the special case of KDA with all per-K decays equal; a single
# ``IS_KDA`` constexpr selects the gate path and the GDN path is bit-for-bit
# the original (no regression to the validated GDN kernel).
#
# This is a STANDALONE increment: kernel + wrapper only. It is NOT yet wired
# into the memory pool / radix cache / scheduler / backend dispatch. The caller
# (currently the correctness test and the microbenchmark) owns the ring tensors.
#
# Idea (vs. ``fused_recurrent_gated_delta_rule_packed_decode`` / ``..._kda_...``):
#   The plain packed decode reads the full recurrent state S [HV, V, K] from
#   HBM and writes it back *every* decode step (~8*d*n bytes/step of state
#   traffic for an fp32 state, read+write).  ReplaySSM keeps a small per-slot
#   ring buffer of the last L steps' (d, k, g) and only WRITES the full state
#   every L steps (a "flush"); on non-flush steps it appends a tiny
#   (d, k, g) record and reconstructs the readout from the checkpoint S0 plus
#   the buffer.  S0 is still READ every step, so per-step state traffic drops
#   from read+write (~8*d*n) to read-only (~4*d*n) -> roughly halved.
#
# Math (single head, single step; matches the packed decode kernels exactly).
# Let ``a = exp(g)`` be the decay (scalar for GDN, per-K vector for KDA) and
# ``S`` the state *before* this token:
#   d_cur = beta * (v - (S . Diag(a)) . k) = beta * (v - S . (a (.) k))
#   o     = (S . Diag(a)) . q + d_cur*(k^T q) = S . (a (.) q) + d_cur*(k^T q)
#   S_new = S . Diag(a) + d_cur k^T          # only persisted on flush
# where ``(.)`` is elementwise over K.  For GDN ``a`` is scalar so
# ``S . (a (.) q) = a * (S . q)`` (the cheap scalar post-multiply); for KDA the
# per-K ``a`` folds into q/k before the matvec.  k^T q uses the RAW current
# k/q (the rank-1 term), so it is identical for both gate types.
#
# Buffered reconstruction: with buffered steps j=0..m-1 holding (d_j, k_j, g_j),
# the state *before* the current token is
#   S = Diag(A) . S0 + sum_j d_j (W_j (.) k_j)^T          (per-K form)
# with A[c]   = exp(sum_j g_j[c])                  (total decay, per-K)
#      W_j[c] = exp(sum_i g_i[c] - cumsum_inclusive_j[c]) = prod_{i>j} a_i[c].
# For GDN A and W_j are scalars (g is K-independent) and W_j folds onto d_j
# instead of k_j (either factor works for a scalar). S is reconstructed in
# K-tiles and immediately read with q (and k) -> the [V,K] state tile is never
# fully materialized to HBM on a non-flush step.
#
# At L=1 the ring is always empty and ``write_pos == L-1`` every step, so the
# reconstruction term is zero, the total decay is 1, and this kernel reduces
# *algebraically* to the corresponding packed-decode kernel.
#
# SPDX-License-Identifier: Apache-2.0
# Ported from vllm/model_executor/layers/fla/ops/fused_recurrent_replayssm.py
# (ReplaySSM, commit 3c85112) and adapted to SGLang's packed GDN/KDA decode
# layout.

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _checkpoint_value_fwht(tile, NC: tl.constexpr):
    rows = tl.arange(0, 128)[:, None]
    for shift in tl.static_range(0, 7):
        bit = 1 << shift
        indices = tl.broadcast_to(rows ^ bit, (128, NC))
        peer = tl.gather(tile, indices, axis=0)
        tile = tl.where((rows & bit) == 0, tile + peer, peer - tile)
    return tile * 0.08838834764831845


@triton.jit
def fused_recurrent_linear_replayssm_decode_kernel(
    mixed_qkv,  # [B, 2*H*K + HV*V] packed (q | k | v) after conv1d
    a,  # GDN: [B, HV] gate input ; KDA: [B, HV, K] per-K gate input
    b,  # [B, HV] beta input b
    A_log,  # [HV] log-space decay parameter (per-head scalar, both gate types)
    dt_bias,  # GDN: [HV] ; KDA: [HV, K] time-step bias
    o,  # [B, HV, V] output (written every step)
    h0,  # [num_slots, HV, V, K] checkpoint state (read every step)
    ht,  # [num_slots, HV, V, K] checkpoint state (written only on flush; == h0)
    d_cache,  # [num_slots, HV, L, V] ring: corrected delta vectors
    k_cache,  # [num_slots, H,  L, K] ring: (normed/scaled) keys
    g_cache,  # GDN: [num_slots, HV, L] ; KDA: [num_slots, HV, L, K] log-decay gates (fp32)
    ssm_state_indices,  # [B] checkpoint-state row per decode row
    ring_state_indices,  # [B] global replay-ring slot per decode row
    write_pos,  # [B] int32 per-row ring cursor (0..L-1)
    force_flush,  # [B] int32: !=0 forces a flush this step (radix track boundary)
    scale,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_ring_indices_seq: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    NK: tl.constexpr,
    BKT: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    HAS_FORCE_FLUSH: tl.constexpr,
    IS_KDA: tl.constexpr,
    packed_qdata,
    packed_scale,
    packed_scale_k,
    packed_zero_point,
    packed_event_counter,
    PACKED_VAXIS: tl.constexpr,
    PACKED_KAXIS: tl.constexpr,
    PACKED_DUAL: tl.constexpr,
    PACKED_BITS: tl.constexpr,
    PACKED_ASYMMETRIC: tl.constexpr,
    PACKED_GROUP_SIZE: tl.constexpr,
    PACKED_GROUPS: tl.constexpr,
    PACKED_WRITEBACK: tl.constexpr,
    PACKED_TILE_GROUPS: tl.constexpr,
    PACKED_STOCHASTIC: tl.constexpr,
    PACKED_ROUNDING_SEED: tl.constexpr,
    PACKED_LAYER_ID: tl.constexpr,
    PACKED_NUM_SLOTS: tl.constexpr,
    SIGNED_NIBBLE_SIMPLIFY: tl.constexpr,
    PACKED_WORD_LOAD: tl.constexpr,
    GROUPED_SYMMETRIC: tl.constexpr,
    DEBUG_WRITEBACK: tl.constexpr,
    VALUE_FWHT: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hv = tl.program_id(2)
    i_h = i_hv // (HV // H)

    o_v = i_v * BV + tl.arange(0, BV)
    o_c = tl.arange(0, BC)
    mask_v = o_v < V

    # Resolve the two addressing domains. Legacy callers pass the same global
    # slot vector twice. The B1 prototype passes a compact local checkpoint row
    # plus the original global ring slot. Zero the output and bail for padding.
    state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
    ring_idx = tl.load(ring_state_indices + i_n * stride_ring_indices_seq).to(tl.int64)
    p_o = o + (i_n * HV + i_hv) * V + o_v
    if (state_idx < 0) or (ring_idx < 0):
        tl.store(
            p_o,
            tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty),
            mask=mask_v,
        )
        return

    # Per-row buffer cursor and flush flag (device-side branch, no host branch),
    # plus the set of valid (already committed) cache positions.
    b_write_pos = tl.load(write_pos + i_n).to(tl.int64)
    b_is_flush = b_write_pos == MAX_CACHE_LEN - 1
    if HAS_FORCE_FLUSH:
        # A radix track-boundary (or any caller-forced) flush folds the partial
        # ring (the real `write_pos` entries, NOT L-1) + current token into the
        # checkpoint so an external snapshot reads an up-to-date state. cache_valid
        # below still uses the true write_pos, so only committed entries are read.
        b_is_flush = b_is_flush | (tl.load(force_flush + i_n) != 0)
    cache_valid = o_c < b_write_pos

    # Gate for the current token.  beta is a per-head scalar for both gate
    # types; A_log is a per-head scalar for both.  The decay g/alpha is a
    # per-head scalar for GDN (computed here) and a per-K vector for KDA
    # (computed per K-tile inside the loop, since it is K-indexed).
    #   g = -exp(A_log) * softplus(a + dt_bias);  alpha = exp(g);  beta = sigmoid(b)
    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
    beta_val = tl.sigmoid(b_val).to(b.dtype.element_ty).to(tl.float32)
    if not IS_KDA:
        a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
        dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
        x = a_val + dt_bias_val
        softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
        g_val = -tl.exp(A_log_val) * softplus_x
        alpha_val = tl.exp(g_val)

        # Replay decay over the committed cache, from the cached per-step gates.
        # b_replay_decay[j] = exp(sum_i g_i - cumsum_inclusive_j) = prod_{i>j} alpha_i
        p_g_main = g_cache + (ring_idx * HV + i_hv) * MAX_CACHE_LEN + o_c
        b_g_all = tl.load(p_g_main, mask=cache_valid, other=0.0).to(tl.float32)
        b_g_prefix = tl.cumsum(b_g_all, axis=0)
        b_g_total = tl.sum(b_g_all, axis=0)
        b_replay_decay = tl.where(cache_valid, tl.exp(b_g_total - b_g_prefix), 0.0)
        b_total_decay = tl.exp(b_g_total)

    # Cached corrected-delta vectors d (K-independent).  Layout
    # d_cache[slot, hv, L, V] -> index [V, BC] tile.
    p_d_main = d_cache + (
        ((ring_idx * HV + i_hv) * MAX_CACHE_LEN + o_c[None, :]) * V + o_v[:, None]
    )
    b_d_all = tl.load(
        p_d_main, mask=mask_v[:, None] & cache_valid[None, :], other=0
    ).to(tl.float32)
    # Cast the (d, k) reconstruction-dot operands to the I/O dtype so tl.dot
    # runs on TENSOR CORES (bf16 tensor cores for bf16, TF32 for fp32). This is
    # the ReplaySSM reference path and is performance-critical: the L-deep
    # reconstruction is L x the baseline's rank-1 compute, which only stays
    # hidden under the (reduced) memory traffic if it runs on tensor cores. An
    # IEEE fp32 dot here disables tensor cores and makes the kernel ~10-20x
    # slower. Tensor-core precision (~4e-4 TF32 / ~1e-3 bf16) is benign
    # end-to-end (ReplaySSM bf16 GSM8K parity); the unit test uses
    # tensor-core-realistic tolerances. At L=1 the buffer is empty so this dot
    # is identically zero and the path stays bit-exact regardless of precision.
    # GDN folds the (scalar) replay decay onto d here; KDA folds the (per-K)
    # replay decay onto the cached keys inside the K-tile loop instead.
    if not IS_KDA:
        b_d_tc = (b_d_all * b_replay_decay[None, :]).to(
            p_o.dtype.element_ty
        )  # [BV, BC]
    else:
        b_d_tc = b_d_all.to(p_o.dtype.element_ty)  # [BV, BC]

    # Current token value (for the delta-rule update).
    v_off = (2 * H * K) + i_hv * V + o_v
    b_v = tl.load(
        mixed_qkv + i_n * stride_mixed_qkv_tok + v_off, mask=mask_v, other=0
    ).to(tl.float32)

    # Optional q/k L2 norm: full-vector reciprocal norms (computed, not kept).
    if USE_QK_L2NORM_IN_KERNEL:
        o_kf = tl.arange(0, BK)
        mask_kf = o_kf < K
        p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
        qf = tl.load(p_mix + i_h * K + o_kf, mask=mask_kf, other=0).to(tl.float32)
        kf = tl.load(p_mix + H * K + i_h * K + o_kf, mask=mask_kf, other=0).to(
            tl.float32
        )
        q_rnorm = 1.0 / tl.sqrt(tl.sum(qf * qf) + 1e-6)
        k_rnorm = 1.0 / tl.sqrt(tl.sum(kf * kf) + 1e-6)
    else:
        q_rnorm = 1.0
        k_rnorm = 1.0

    # Reconstruct S from the checkpoint + cached (d, k) in K-tiles and read it
    # with the current (scaled) q and k.  K-tiling keeps the per-program tile
    # small so the full [V, K] state is never materialized.  Also append the
    # current key chunk to the ring cache (non-flush only).
    b_state_q = tl.zeros([BV], dtype=tl.float32)
    b_state_k = tl.zeros([BV], dtype=tl.float32)
    cur_kq = tl.zeros([1], dtype=tl.float32)
    write_k = (not b_is_flush) and (i_v == 0) and (i_hv == i_h * (HV // H))
    write_g_kda = IS_KDA and (not b_is_flush) and (i_v == 0)
    for kk in range(NK):
        o_kt = kk * BKT + tl.arange(0, BKT)
        mask_kt = o_kt < K
        p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
        q_c = (
            tl.load(p_mix + i_h * K + o_kt, mask=mask_kt, other=0).to(tl.float32)
            * q_rnorm
        )
        k_c = (
            tl.load(p_mix + H * K + i_h * K + o_kt, mask=mask_kt, other=0).to(
                tl.float32
            )
            * k_rnorm
        )
        q_cs = q_c * scale
        # Rank-1 output term uses the RAW current k/q (gate-independent).
        cur_kq += tl.sum(k_c * q_cs)

        # This K-tile of the state: S_tile = Diag(A_tile) S0_tile + d (.) (W (.) k_cache).
        if PACKED_DUAL:
            # Joint authority layout is [slot, HV, V, K/2] with separable
            # Immutable FP32 scale_v[HV,V] and scale_k[HV,K] are shared by
            # every slot. Decode directly
            # into the recurrence tile; no BF16 checkpoint workspace is read.
            pv = o_v[:, None]
            pk = o_kt[None, :]
            # Load one packed byte per adjacent K pair.  The previous form
            # indexed with ``pk // 2`` over a [BV, BKT] tensor, so every byte
            # was requested twice (once by each nibble lane).  Unpack the two
            # codes from a [BV, BKT/2] tile instead; this halves qdata load
            # elements and reduces duplicate address/bit-manipulation work.
            pair_k = kk * (BKT // 2) + tl.arange(0, BKT // 2)
            p_q = (
                packed_qdata
                + ring_idx * HV * V * (K // 2)
                + i_hv * V * (K // 2)
                + pv * (K // 2)
                + pair_k[None, :]
            )
            raw_pair = tl.load(
                p_q,
                mask=mask_v[:, None] & (pair_k[None, :] * 2 < K),
                other=0,
            ).to(tl.int32)
            if PACKED_WORD_LOAD:
                word_k = kk * (BKT // 8) + tl.arange(0, BKT // 8)
                p_word = tl.cast(packed_qdata, tl.pointer_type(tl.uint32)) + ring_idx * HV * V * (K // 8) + i_hv * V * (K // 8) + pv * (K // 8) + word_k[None, :]
                raw_word = tl.load(p_word, mask=mask_v[:, None] & (word_k[None, :] * 8 < K), other=0)
                nibble_lane = tl.arange(0, 8)[None, None, :]
                code_pair = ((raw_word[:, :, None] >> (4 * nibble_lane)) & 0xF).to(tl.int32)
            else:
                nibble_lane = tl.arange(0, 2)[None, None, :]
                code_pair = (raw_pair[:, :, None] >> (4 * nibble_lane)) & 0xF
            # Interpret the packed nibble as signed INT4 before converting to
            # FP32.  (x ^ 8) - 8 is exactly equivalent to x if x < 8 else
            # x - 16, but avoids a FP32 compare/select on the hot read path.
            if SIGNED_NIBBLE_SIMPLIFY:
                code = tl.reshape((code_pair ^ 8) - 8, (BV, BKT)).to(tl.float32)
            else:
                code = tl.reshape(code_pair, (BV, BKT)).to(tl.float32)
                code = tl.where(code >= 8.0, code - 16.0, code)
            b_scale_v = tl.load(
                packed_scale + (i_hv * V + pv) * PACKED_GROUPS + pk // PACKED_GROUP_SIZE,
                mask=mask_v[:, None],
                other=1.0,
            ).to(tl.float32)
            b_scale_k = tl.load(
                packed_scale_k + i_hv * K + pk,
                mask=mask_kt[None, :],
                other=1.0,
            ).to(tl.float32)
            if PACKED_ASYMMETRIC:
                row_zp = tl.load(packed_zero_point + (i_hv * V + pv) * PACKED_GROUPS + pk // PACKED_GROUP_SIZE, mask=mask_v[:, None], other=0).to(tl.float32)
                code = code - row_zp
            checkpoint = code * b_scale_v * b_scale_k
            if VALUE_FWHT:
                checkpoint = _checkpoint_value_fwht(checkpoint, BKT)
            b_h0_c = checkpoint.to(tl.float32)
        elif PACKED_KAXIS:
            # Runtime INT8-KG64 layout is [slot, HV, V, K] with one BF16
            # scale per contiguous K group. The production Dual-Precision
            # prototype fixes BKT == group_size == 64, so each K tile needs
            # one scale per value row and no nibble unpack.
            pv = o_v[:, None]
            pk = o_kt[None, :]
            p_q = (
                packed_qdata
                + ring_idx * HV * V * K
                + i_hv * V * K
                + pv * K
                + pk
            )
            code = tl.load(
                p_q, mask=mask_v[:, None] & mask_kt[None, :], other=0
            ).to(tl.float32)
            p_s = (
                packed_scale
                + ring_idx * HV * V * PACKED_GROUPS
                + i_hv * V * PACKED_GROUPS
                + o_v * PACKED_GROUPS
                + kk
            )
            b_scale = tl.load(p_s, mask=mask_v, other=1.0).to(tl.float32)
            b_h0_c = (code * b_scale[:, None]).to(p_o.dtype.element_ty).to(
                tl.float32
            )
        elif PACKED_VAXIS:
            # V-axis physical authority is laid out [slot, HV, K, V/(bits/4)].
            # Decode the tile in registers and feed it directly to the replay
            # reconstruction; no BF16 [HV,V,K] checkpoint tile is materialized.
            pv = o_v[:, None]
            pk = o_kt[None, :]
            if PACKED_BITS == 8:
                p_q = (
                    packed_qdata
                    + ring_idx * HV * K * V
                    + i_hv * K * V
                    + pk * V
                    + pv
                )
                code = tl.load(
                    p_q, mask=mask_v[:, None] & mask_kt[None, :], other=0
                ).to(tl.float32)
            else:
                p_q = (
                    packed_qdata
                    + ring_idx * HV * K * (V // 2)
                    + i_hv * K * (V // 2)
                    + pk * (V // 2)
                    + pv // 2
                )
                raw = tl.load(
                    p_q, mask=mask_v[:, None] & mask_kt[None, :], other=0
                ).to(tl.int32)
                low = raw & 0xF
                high = raw >> 4
                code = tl.where((pv & 1) != 0, high, low).to(tl.float32)
                if not PACKED_ASYMMETRIC:
                    code = tl.where(code >= 8.0, code - 16.0, code)
            group = pv // PACKED_GROUP_SIZE
            p_s = (
                packed_scale
                + ring_idx * HV * K * PACKED_GROUPS
                + i_hv * K * PACKED_GROUPS
                + pk * PACKED_GROUPS
                + group
            )
            b_scale = tl.load(
                p_s, mask=mask_v[:, None] & mask_kt[None, :], other=1.0
            ).to(tl.float32)
            if PACKED_ASYMMETRIC:
                b_zp = tl.load(
                    packed_zero_point + ring_idx * HV * K * PACKED_GROUPS
                    + i_hv * K * PACKED_GROUPS
                    + pk * PACKED_GROUPS
                    + group,
                    mask=mask_v[:, None] & mask_kt[None, :],
                    other=0,
                ).to(tl.float32)
            else:
                b_zp = 0.0
            # Match the legacy consumer's load semantics: shadow QDQ first
            # stores the reconstructed checkpoint as BF16, then the recurrence
            # promotes it to FP32. Preserve that rounding point in registers.
            b_h0_c = ((code - b_zp) * b_scale).to(p_o.dtype.element_ty).to(tl.float32)
        else:
            p_h0_c = (
                h0
                + state_idx * stride_init_state_token
                + i_hv * V * K
                + o_v[:, None] * K
                + o_kt[None, :]
            )
            b_h0_c = tl.load(p_h0_c, mask=mask_v[:, None] & mask_kt[None, :], other=0).to(
                tl.float32
            )
        p_k_c = (
            k_cache
            + ((ring_idx * H + i_h) * MAX_CACHE_LEN + o_c[:, None]) * K
            + o_kt[None, :]
        )

        if not IS_KDA:
            b_k_all_c = tl.load(
                p_k_c, mask=cache_valid[:, None] & mask_kt[None, :], other=0
            ).to(p_o.dtype.element_ty)
            b_h_c = b_h0_c * b_total_decay + tl.dot(b_d_tc, b_k_all_c).to(tl.float32)
            # GDN: scalar current-token decay applied after the loop.
            q_eff = q_cs
            k_eff = k_c
        else:
            # KDA per-K decay: load this tile's cached gates [BC, BKT], form the
            # per-K total / replay decay, fold the replay decay onto the cached
            # keys and the total decay onto S0.
            p_g_c = (
                g_cache
                + ((ring_idx * HV + i_hv) * MAX_CACHE_LEN + o_c[:, None]) * K
                + o_kt[None, :]
            )
            b_g_all_c = tl.load(
                p_g_c, mask=cache_valid[:, None] & mask_kt[None, :], other=0.0
            ).to(tl.float32)
            b_g_prefix_c = tl.cumsum(b_g_all_c, axis=0)  # [BC, BKT]
            b_g_total_c = tl.sum(b_g_all_c, axis=0)  # [BKT]
            b_replay_decay_c = tl.where(
                cache_valid[:, None],
                tl.exp(b_g_total_c[None, :] - b_g_prefix_c),
                0.0,
            )  # [BC, BKT]
            b_total_decay_c = tl.exp(b_g_total_c)  # [BKT]
            b_k_all_c = tl.load(
                p_k_c, mask=cache_valid[:, None] & mask_kt[None, :], other=0.0
            ).to(tl.float32)
            b_k_scaled = (b_k_all_c * b_replay_decay_c).to(p_o.dtype.element_ty)
            b_h_c = b_h0_c * b_total_decay_c[None, :] + tl.dot(b_d_tc, b_k_scaled).to(
                tl.float32
            )
            # KDA: current-token per-K decay folds into q/k for the readout.
            p_a_c = a + i_n * stride_a_tok + i_hv * K + o_kt
            p_dt_c = dt_bias + i_hv * K + o_kt
            b_a_c = tl.load(p_a_c, mask=mask_kt, other=0.0).to(tl.float32)
            b_dt_c = tl.load(p_dt_c, mask=mask_kt, other=0.0).to(tl.float32)
            x_c = b_a_c + b_dt_c
            softplus_c = tl.where(
                x_c <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x_c)), x_c
            )
            g_cur_c = -tl.exp(A_log_val) * softplus_c  # [BKT]
            alpha_cur_c = tl.exp(g_cur_c)
            q_eff = q_cs * alpha_cur_c
            k_eff = k_c * alpha_cur_c

            # Append this tile of the current gate to the ring (non-flush only).
            if write_g_kda:
                p_cur_g = (
                    g_cache
                    + ((ring_idx * HV + i_hv) * MAX_CACHE_LEN + b_write_pos) * K
                    + o_kt
                )
                tl.store(p_cur_g, g_cur_c, mask=mask_kt & (b_write_pos < MAX_CACHE_LEN))

        # Read the state with the (gate-folded) q and k, accumulated across tiles.
        b_state_q += tl.sum(b_h_c * q_eff[None, :], axis=1)
        b_state_k += tl.sum(b_h_c * k_eff[None, :], axis=1)

        if write_k:
            p_cur_k = (
                k_cache
                + ((ring_idx * H + i_h) * MAX_CACHE_LEN + b_write_pos) * K
                + o_kt
            )
            tl.store(
                p_cur_k,
                k_c.to(k_cache.dtype.element_ty),  # Destination storage dtype; no intermediate BF16.
                mask=mask_kt & (b_write_pos < MAX_CACHE_LEN),
            )

    # Current-token output: (S . Diag(a)) q + d_cur*(k . q), with the new
    # corrected delta-rule vector d_cur = beta * (v - (S . Diag(a)) k).
    # For GDN the per-head scalar decay is applied here; for KDA it was already
    # folded into q/k above.
    if not IS_KDA:
        b_state_q *= alpha_val
        b_state_k *= alpha_val
    b_d_cur = beta_val * (b_v - b_state_k)
    b_o = b_state_q + b_d_cur * tl.sum(cur_kq)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

    if b_is_flush:
        # Flush: fold the current token into the checkpoint, S_new = S.Diag(a) +
        # d_cur k^T, and persist it.  Re-walk K chunks to rebuild S, then apply
        # the update.  After this the ring is logically cleared (the caller
        # resets write_pos to 0 on the next step).
        for kk in range(NK):
            o_kt = kk * BKT + tl.arange(0, BKT)
            mask_kt = o_kt < K
            p_mix = mixed_qkv + i_n * stride_mixed_qkv_tok
            k_c = (
                tl.load(p_mix + H * K + i_h * K + o_kt, mask=mask_kt, other=0).to(
                    tl.float32
                )
                * k_rnorm
            )
            if PACKED_DUAL:
                pv = o_v[:, None]
                pk = o_kt[None, :]
                # Match the main read path: fetch each packed K pair once and
                # expand its low/high nibbles in registers.
                pair_k = kk * (BKT // 2) + tl.arange(0, BKT // 2)
                p_q = (
                    packed_qdata
                    + ring_idx * HV * V * (K // 2)
                    + i_hv * V * (K // 2)
                    + pv * (K // 2)
                    + pair_k[None, :]
                )
                raw_pair = tl.load(
                    p_q,
                    mask=mask_v[:, None] & (pair_k[None, :] * 2 < K),
                    other=0,
                ).to(tl.int32)
                if PACKED_WORD_LOAD:
                    word_k = kk * (BKT // 8) + tl.arange(0, BKT // 8)
                    p_word = tl.cast(packed_qdata, tl.pointer_type(tl.uint32)) + ring_idx * HV * V * (K // 8) + i_hv * V * (K // 8) + pv * (K // 8) + word_k[None, :]
                    raw_word = tl.load(p_word, mask=mask_v[:, None] & (word_k[None, :] * 8 < K), other=0)
                    nibble_lane = tl.arange(0, 8)[None, None, :]
                    code_pair = ((raw_word[:, :, None] >> (4 * nibble_lane)) & 0xF).to(tl.int32)
                else:
                    nibble_lane = tl.arange(0, 2)[None, None, :]
                    code_pair = (raw_pair[:, :, None] >> (4 * nibble_lane)) & 0xF
                if SIGNED_NIBBLE_SIMPLIFY:
                    code = tl.reshape((code_pair ^ 8) - 8, (BV, BKT)).to(tl.float32)
                else:
                    code = tl.reshape(code_pair, (BV, BKT)).to(tl.float32)
                    code = tl.where(code >= 8.0, code - 16.0, code)
                b_scale_v = tl.load(
                    packed_scale + (i_hv * V + pv) * PACKED_GROUPS + pk // PACKED_GROUP_SIZE,
                    mask=mask_v[:, None],
                    other=1.0,
                ).to(tl.float32)
                b_scale_k = tl.load(
                    packed_scale_k + i_hv * K + pk,
                    mask=mask_kt[None, :],
                    other=1.0,
                ).to(tl.float32)
                if PACKED_ASYMMETRIC:
                    row_zp = tl.load(packed_zero_point + (i_hv * V + pv) * PACKED_GROUPS + pk // PACKED_GROUP_SIZE, mask=mask_v[:, None], other=0).to(tl.float32)
                    code = code - row_zp
                checkpoint = code * b_scale_v * b_scale_k
                if VALUE_FWHT:
                    checkpoint = _checkpoint_value_fwht(checkpoint, BKT)
                b_h0_c = checkpoint.to(tl.float32)
            elif PACKED_KAXIS:
                pv = o_v[:, None]
                pk = o_kt[None, :]
                p_q = (
                    packed_qdata
                    + ring_idx * HV * V * K
                    + i_hv * V * K
                    + pv * K
                    + pk
                )
                code = tl.load(
                    p_q, mask=mask_v[:, None] & mask_kt[None, :], other=0
                ).to(tl.float32)
                p_s = (
                    packed_scale
                    + ring_idx * HV * V * PACKED_GROUPS
                    + i_hv * V * PACKED_GROUPS
                    + o_v * PACKED_GROUPS
                    + kk
                )
                b_scale = tl.load(p_s, mask=mask_v, other=1.0).to(tl.float32)
                b_h0_c = (code * b_scale[:, None]).to(
                    p_o.dtype.element_ty
                ).to(tl.float32)
            elif PACKED_VAXIS:
                pv = o_v[:, None]
                pk = o_kt[None, :]
                if PACKED_BITS == 8:
                    p_q = (
                        packed_qdata
                        + ring_idx * HV * K * V
                        + i_hv * K * V
                        + pk * V
                        + pv
                    )
                    code = tl.load(
                        p_q, mask=mask_v[:, None] & mask_kt[None, :], other=0
                    ).to(tl.float32)
                else:
                    p_q = (
                        packed_qdata
                        + ring_idx * HV * K * (V // 2)
                        + i_hv * K * (V // 2)
                        + pk * (V // 2)
                        + pv // 2
                    )
                    raw = tl.load(
                        p_q, mask=mask_v[:, None] & mask_kt[None, :], other=0
                    ).to(tl.int32)
                    low = raw & 0xF
                    high = raw >> 4
                    code = tl.where((pv & 1) != 0, high, low).to(tl.float32)
                    if not PACKED_ASYMMETRIC:
                        code = tl.where(code >= 8.0, code - 16.0, code)
                group = pv // PACKED_GROUP_SIZE
                p_s = (
                    packed_scale
                    + ring_idx * HV * K * PACKED_GROUPS
                    + i_hv * K * PACKED_GROUPS
                    + pk * PACKED_GROUPS
                    + group
                )
                b_scale = tl.load(
                    p_s, mask=mask_v[:, None] & mask_kt[None, :], other=1.0
                ).to(tl.float32)
                if PACKED_ASYMMETRIC:
                    b_zp = tl.load(
                        packed_zero_point + ring_idx * HV * K * PACKED_GROUPS
                        + i_hv * K * PACKED_GROUPS
                        + pk * PACKED_GROUPS
                        + group,
                        mask=mask_v[:, None] & mask_kt[None, :],
                        other=0,
                    ).to(tl.float32)
                else:
                    b_zp = 0.0
                b_h0_c = ((code - b_zp) * b_scale).to(p_o.dtype.element_ty).to(tl.float32)
            else:
                p_h0_c = (
                    h0
                    + state_idx * stride_init_state_token
                    + i_hv * V * K
                    + o_v[:, None] * K
                    + o_kt[None, :]
                )
                b_h0_c = tl.load(
                    p_h0_c, mask=mask_v[:, None] & mask_kt[None, :], other=0
                ).to(tl.float32)
            p_k_c = (
                k_cache
                + ((ring_idx * H + i_h) * MAX_CACHE_LEN + o_c[:, None]) * K
                + o_kt[None, :]
            )
            if not IS_KDA:
                b_k_all_c = tl.load(
                    p_k_c, mask=cache_valid[:, None] & mask_kt[None, :], other=0
                ).to(p_o.dtype.element_ty)
                b_h_c = b_h0_c * b_total_decay + tl.dot(b_d_tc, b_k_all_c).to(
                    tl.float32
                )
                b_h_new_c = alpha_val * b_h_c + b_d_cur[:, None] * k_c[None, :]
            else:
                p_g_c = (
                    g_cache
                    + ((ring_idx * HV + i_hv) * MAX_CACHE_LEN + o_c[:, None]) * K
                    + o_kt[None, :]
                )
                b_g_all_c = tl.load(
                    p_g_c, mask=cache_valid[:, None] & mask_kt[None, :], other=0.0
                ).to(tl.float32)
                b_g_prefix_c = tl.cumsum(b_g_all_c, axis=0)
                b_g_total_c = tl.sum(b_g_all_c, axis=0)
                b_replay_decay_c = tl.where(
                    cache_valid[:, None],
                    tl.exp(b_g_total_c[None, :] - b_g_prefix_c),
                    0.0,
                )
                b_total_decay_c = tl.exp(b_g_total_c)
                b_k_all_c = tl.load(
                    p_k_c, mask=cache_valid[:, None] & mask_kt[None, :], other=0.0
                ).to(tl.float32)
                b_k_scaled = (b_k_all_c * b_replay_decay_c).to(p_o.dtype.element_ty)
                b_h_c = b_h0_c * b_total_decay_c[None, :] + tl.dot(
                    b_d_tc, b_k_scaled
                ).to(tl.float32)
                p_a_c = a + i_n * stride_a_tok + i_hv * K + o_kt
                p_dt_c = dt_bias + i_hv * K + o_kt
                b_a_c = tl.load(p_a_c, mask=mask_kt, other=0.0).to(tl.float32)
                b_dt_c = tl.load(p_dt_c, mask=mask_kt, other=0.0).to(tl.float32)
                x_c = b_a_c + b_dt_c
                softplus_c = tl.where(
                    x_c <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x_c)), x_c
                )
                alpha_cur_c = tl.exp(-tl.exp(A_log_val) * softplus_c)  # [BKT]
                b_h_new_c = (
                    b_h_c * alpha_cur_c[None, :] + b_d_cur[:, None] * k_c[None, :]
                )
            if PACKED_WRITEBACK:
                # Quantize the newly flushed state directly in registers. Match
                # FP32 input semantics before
                # deriving integer codes; the fused path removes HBM traffic,
                # retaining FP32 quantizer inputs.
                b_h_write_c = b_h_new_c
                if DEBUG_WRITEBACK:
                    debug_ptr = ht + ring_idx * HV * V * K + i_hv * V * K + o_v[:, None] * K + o_kt[None, :]
                    tl.store(debug_ptr, b_h_new_c, mask=mask_v[:, None] & mask_kt[None, :])
                if VALUE_FWHT:
                    b_h_write_c = _checkpoint_value_fwht(b_h_write_c, BKT)
                state_mask = mask_v[:, None] & mask_kt[None, :]
                if PACKED_DUAL:
                    # Dual-Axis scales are calibrated offline and remain the
                    # immutable FP32 metadata authority. Pack adjacent K codes
                    # into [slot, HV, V, K/2] without a dense BF16 workspace.
                    pv = o_v[:, None]
                    pk = o_kt[None, :]
                    scale_v = tl.load(
                        packed_scale + (i_hv * V + pv) * PACKED_GROUPS + pk // PACKED_GROUP_SIZE,
                        mask=mask_v[:, None],
                        other=1.0,
                    ).to(tl.float32)
                    scale_k = tl.load(
                        packed_scale_k + i_hv * K + pk,
                        mask=mask_kt[None, :],
                        other=1.0,
                    ).to(tl.float32)
                    normalized = b_h_write_c / (scale_v * scale_k)
                    if PACKED_ASYMMETRIC:
                        row_zp = tl.load(packed_zero_point + (i_hv * V + pv) * PACKED_GROUPS + pk // PACKED_GROUP_SIZE, mask=mask_v[:, None], other=0).to(tl.float32)
                        normalized = tl.div_rn(b_h_write_c, scale_v * scale_k) + row_zp
                    if PACKED_STOCHASTIC:
                        event_id = tl.load(packed_event_counter).to(tl.int64)
                        effective_seed = (
                            event_id
                            + ring_idx
                            + PACKED_ROUNDING_SEED
                            + PACKED_LAYER_ID * PACKED_NUM_SLOTS
                        )
                        # counter_hash_v1: the same integer-only stateless
                        # stream as the CUDA and torch reference paths.  The
                        # top 24 bits convert exactly to an FP32 uniform and do
                        # not touch the generation/sampling RNG.
                        code_index = (pv * K + pk).to(tl.uint32)
                        if PACKED_ASYMMETRIC:
                            code_index += (i_hv * V * K).to(tl.uint32)
                        seed32 = effective_seed.to(tl.uint32) ^ (
                            effective_seed >> 32
                        ).to(tl.uint32)
                        if PACKED_ASYMMETRIC:
                            seed32 = (seed32 ^ (seed32 >> 16)) * 0x7FEB352D
                            seed32 = (seed32 ^ (seed32 >> 15)) * 0x846CA68B
                            seed32 = seed32 ^ (seed32 >> 16)
                        hash_bits = code_index ^ (seed32 + 0x9E3779B9)
                        hash_bits = (
                            hash_bits ^ (hash_bits >> 16)
                        ) * 0x7FEB352D
                        hash_bits = (
                            hash_bits ^ (hash_bits >> 15)
                        ) * 0x846CA68B
                        hash_bits = hash_bits ^ (hash_bits >> 16)
                        random = (hash_bits >> 8).to(tl.float32) * (
                            1.0 / 16777216.0
                        )
                        lower = tl.floor(normalized)
                        q_codes = lower + (random < (normalized - lower)).to(tl.float32)
                    else:
                        q_codes = tl.extra.cuda.libdevice.rint(normalized)
                    q_codes = tl.maximum(tl.minimum(q_codes, 7.0), -8.0)
                    pair_codes = tl.reshape(
                        q_codes.to(tl.int32) & 0xF,
                        (BV, BKT // 2, 2),
                    )
                    nibble_lane = tl.arange(0, 2)[None, None, :]
                    nibble_weight = tl.where(nibble_lane == 0, 1, 16)
                    q_store = tl.sum(pair_codes * nibble_weight, axis=2).to(tl.uint8)
                    pair_k = kk * (BKT // 2) + tl.arange(0, BKT // 2)
                    p_q = (
                        packed_qdata
                        + ring_idx * HV * V * (K // 2)
                        + i_hv * V * (K // 2)
                        + o_v[:, None] * (K // 2)
                        + pair_k[None, :]
                    )
                    pair_mask = mask_v[:, None] & (pair_k[None, :] * 2 < K)
                    tl.store(p_q, q_store, mask=pair_mask)
                elif PACKED_KAXIS:
                    # INT8-KG64 runtime checkpoint.  Each K tile is exactly
                    # one quantization group, so the row max reduction and
                    # scale/code stores stay inside the existing flush kernel.
                    x_abs = tl.max(
                        tl.where(state_mask, tl.abs(b_h_write_c), 0.0), axis=1
                    )
                    safe_scale = tl.where(x_abs > 0.0, x_abs / 127.0, 1.0)
                    q_codes = tl.extra.cuda.libdevice.rint(
                        b_h_write_c / safe_scale[:, None]
                    )
                    q_codes = tl.maximum(tl.minimum(q_codes, 127.0), -127.0)
                    p_scale = (
                        packed_scale
                        + ring_idx * HV * V * PACKED_GROUPS
                        + i_hv * V * PACKED_GROUPS
                        + o_v * PACKED_GROUPS
                        + kk
                    )
                    tl.store(
                        p_scale,
                        safe_scale.to(packed_scale.dtype.element_ty),
                        mask=mask_v,
                    )
                    p_q = (
                        packed_qdata
                        + ring_idx * HV * V * K
                        + i_hv * V * K
                        + o_v[:, None] * K
                        + o_kt[None, :]
                    )
                    tl.store(p_q, q_codes.to(tl.int8), mask=state_mask)
                else:
                    # Legacy V-axis direct writeback retains online scale
                    # computation because those per-slot scales are mutable.
                    state_groups = tl.reshape(
                        tl.where(state_mask, b_h_write_c, 0.0),
                        (2, 32, BKT),
                    )
                    mask_groups = tl.reshape(
                        tl.broadcast_to(state_mask, (BV, BKT)),
                        (2, 32, BKT),
                    )
                    if PACKED_ASYMMETRIC:
                        x_min = tl.min(
                            tl.where(mask_groups, state_groups, float("inf")), axis=1
                        )
                        x_max = tl.max(
                            tl.where(mask_groups, state_groups, -float("inf")), axis=1
                        )
                        x_lo = tl.minimum(x_min, 0.0)
                        x_hi = tl.maximum(x_max, 0.0)
                        nonzero = x_hi > x_lo
                        denom = (x_hi - x_lo) / 15.0
                        safe_scale = tl.where(nonzero, denom, 1.0)
                        zp_groups = tl.where(
                            nonzero,
                            tl.extra.cuda.libdevice.rint(-x_lo / safe_scale),
                            0.0,
                        )
                        zp_groups = tl.maximum(tl.minimum(zp_groups, 15.0), 0.0)
                        scale_tile = tl.reshape(
                            tl.broadcast_to(safe_scale[:, None, :], (2, 32, BKT)),
                            (BV, BKT),
                        )
                        zp_tile = tl.reshape(
                            tl.broadcast_to(zp_groups[:, None, :], (2, 32, BKT)),
                            (BV, BKT),
                        )
                        q_codes = tl.extra.cuda.libdevice.rint(
                            b_h_write_c / scale_tile
                        ) + zp_tile
                        q_codes = tl.maximum(tl.minimum(q_codes, 15.0), 0.0)
                    else:
                        x_abs = tl.max(tl.abs(state_groups), axis=1)
                        safe_scale = tl.where(x_abs > 0.0, x_abs / 127.0, 1.0)
                        scale_tile = tl.reshape(
                            tl.broadcast_to(safe_scale[:, None, :], (2, 32, BKT)),
                            (BV, BKT),
                        )
                        zp_groups = tl.zeros((2, BKT), dtype=tl.float32)
                        q_codes = tl.extra.cuda.libdevice.rint(b_h_write_c / scale_tile)
                        q_codes = tl.maximum(tl.minimum(q_codes, 127.0), -127.0)

                    group_ids = i_v * 2 + tl.arange(0, 2)
                    p_scale = (
                        packed_scale
                        + ring_idx * HV * K * PACKED_GROUPS
                        + i_hv * K * PACKED_GROUPS
                        + o_kt[None, :] * PACKED_GROUPS
                        + group_ids[:, None]
                    )
                    group_mask = (
                        group_ids[:, None] < PACKED_GROUPS
                    ) & mask_kt[None, :]
                    tl.store(
                        p_scale,
                        safe_scale.to(packed_scale.dtype.element_ty),
                        mask=group_mask,
                    )
                    if PACKED_ASYMMETRIC:
                        p_zp = (
                            packed_zero_point
                            + ring_idx * HV * K * PACKED_GROUPS
                            + i_hv * K * PACKED_GROUPS
                            + o_kt[None, :] * PACKED_GROUPS
                            + group_ids[:, None]
                        )
                        tl.store(p_zp, zp_groups.to(tl.uint8), mask=group_mask)

                    if PACKED_BITS == 8:
                        p_q = (
                            packed_qdata
                            + ring_idx * HV * K * V
                            + i_hv * K * V
                            + o_kt[None, :] * V
                            + o_v[:, None]
                        )
                        q_store = q_codes.to(tl.int8)
                    else:
                        pair_codes = tl.reshape(
                            q_codes.to(tl.int32), (32, 2, BKT)
                        )
                        nibble_lane = tl.arange(0, 2)[None, :, None]
                        nibble_weight = tl.where(nibble_lane == 0, 1, 16)
                        q_store = tl.sum(pair_codes * nibble_weight, axis=1)
                        pair_v = i_v * 32 + tl.arange(0, 32)
                        p_q = (
                            packed_qdata
                            + ring_idx * HV * K * (V // 2)
                            + i_hv * K * (V // 2)
                            + o_kt[None, :] * (V // 2)
                            + pair_v[:, None]
                        )
                        state_mask = (pair_v[:, None] * 2 < V) & mask_kt[None, :]
                        q_store = q_store.to(tl.uint8)
                    tl.store(p_q, q_store, mask=state_mask)
            else:
                p_ht_c = (
                    ht
                    + state_idx * stride_final_state_token
                    + i_hv * V * K
                    + o_v[:, None] * K
                    + o_kt[None, :]
                )
                tl.store(
                    p_ht_c,
                    b_h_new_c.to(p_ht_c.dtype.element_ty),
                    mask=mask_v[:, None] & mask_kt[None, :],
                )
    else:
        # Non-flush: append the current token's corrected delta d to the cache
        # (k chunks were written inside the loop; KDA's g chunks too).  GDN's
        # scalar g is appended here.
        p_cur_d = (
            d_cache + ((ring_idx * HV + i_hv) * MAX_CACHE_LEN + b_write_pos) * V + o_v
        )
        tl.store(
            p_cur_d,
            b_d_cur.to(p_cur_d.dtype.element_ty),
            mask=mask_v & (b_write_pos < MAX_CACHE_LEN),
        )
        if (not IS_KDA) and (i_v == 0):
            p_cur_g = g_cache + (ring_idx * HV + i_hv) * MAX_CACHE_LEN + b_write_pos
            tl.store(p_cur_g, g_val, mask=b_write_pos < MAX_CACHE_LEN)


def fused_recurrent_linear_replayssm_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    write_pos: torch.Tensor,
    ring_state_indices: torch.Tensor | None = None,
    force_flush: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
    block_v: int | None = None,
    num_warps: int = 1,
    num_stages: int = 3,
    nk: int = 2,
    packed_qdata: torch.Tensor | None = None,
    packed_scale: torch.Tensor | None = None,
    packed_scale_k: torch.Tensor | None = None,
    packed_zero_point: torch.Tensor | None = None,
    packed_vaxis: bool = False,
    packed_kaxis: bool = False,
    packed_dual: bool = False,
    packed_bits: int = 0,
    packed_asymmetric: bool = False,
    packed_group_size: int = 1,
    packed_writeback: bool = False,
    packed_stochastic: bool = False,
    packed_rounding_seed: int = 0,
    packed_event_counter: torch.Tensor | None = None,
    packed_layer_id: int = 0,
    packed_num_slots: int = 1,
    signed_nibble_simplify: bool | None = None,
    packed_word_load: bool | None = None,
    value_fwht: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Buffered output-only linear-attention autoregressive decode (1 token/seq).

    One kernel for both gate granularities, selected by ``is_kda``:
      * ``is_kda=False`` (GDN): per-head SCALAR gate.  ``a``=[B, HV],
        ``dt_bias``=[HV], ``g_cache``=[num_slots, HV, L].
      * ``is_kda=True`` (KDA): per-K-channel gate.  ``a``=[B, HV, K],
        ``dt_bias``=[HV, K], ``g_cache``=[num_slots, HV, L, K].
    ``A_log`` is [HV] (per-head scalar) for both.

    Same call surface as the packed decode plus the three ring caches
    (``d_cache`` / ``k_cache`` / ``g_cache``) and the per-decode-row
    ``write_pos`` cursor. ``initial_state`` is both the checkpoint read (h0)
    and the (flush-only) checkpoint write (ht), in place. By default
    ``ring_state_indices`` aliases ``ssm_state_indices`` for the legacy global
    addressing contract. B1 may instead supply compact local state rows and
    independent global ring slots without changing the recurrence.

    Allocates nothing persistent: the caller owns the ring tensors and is
    responsible for advancing / resetting ``write_pos`` (e.g. ``(write_pos+1) %
    L`` after each step).  This is a STANDALONE kernel; the memory-pool / cache
    integration is a later phase.
    """
    if mixed_qkv.ndim != 2:
        raise ValueError(f"`mixed_qkv` must be 2D (got ndim={mixed_qkv.ndim}).")
    if mixed_qkv.stride(-1) != 1:
        raise ValueError("`mixed_qkv` must be contiguous in the last dim.")
    if b.ndim != 2:
        raise ValueError(f"`b` must be 2D (got b.ndim={b.ndim}).")
    if A_log.ndim != 1:
        raise ValueError("`A_log` must be a 1D tensor.")
    if initial_state.ndim != 4:
        raise ValueError(f"`initial_state` must be 4D (got ndim={initial_state.ndim}).")
    if not out.is_contiguous():
        raise ValueError("`out` must be contiguous.")
    if write_pos.ndim != 1 or write_pos.dtype != torch.int32:
        raise ValueError("`write_pos` must be a 1D int32 tensor.")
    if force_flush is not None and (
        force_flush.ndim != 1 or force_flush.dtype != torch.int32
    ):
        raise ValueError("`force_flush` must be a 1D int32 tensor or None.")

    if sum((bool(packed_vaxis), bool(packed_kaxis), bool(packed_dual))) > 1:
        raise ValueError(
            "packed_vaxis, packed_kaxis, and packed_dual are mutually exclusive"
        )
    if packed_vaxis:
        if packed_qdata is None or packed_scale is None or packed_zero_point is None:
            raise ValueError("packed_vaxis requires qdata, scale, and zero-point tensors")
        if packed_bits not in (4, 8):
            raise ValueError(f"packed_bits must be 4 or 8, got {packed_bits}")
        if packed_group_size <= 0:
            raise ValueError("packed_group_size must be positive")
        if packed_qdata.device != initial_state.device or packed_scale.device != initial_state.device:
            raise ValueError("packed authority tensors must share initial_state device")
        if packed_zero_point.device != initial_state.device:
            raise ValueError("packed zero-point must share initial_state device")
        packed_scale_k = packed_scale
    elif packed_kaxis:
        if packed_qdata is None or packed_scale is None:
            raise ValueError("packed_kaxis requires qdata and scale tensors")
        if packed_bits != 8 or packed_asymmetric:
            raise ValueError("packed_kaxis prototype requires symmetric INT8")
        if packed_group_size != 64:
            raise ValueError("packed_kaxis prototype requires KG64")
        if packed_qdata.dtype != torch.int8:
            raise ValueError("packed_kaxis qdata must be physical int8")
        if packed_scale.dtype != torch.bfloat16:
            raise ValueError("packed_kaxis scale metadata must be BF16")
        if packed_qdata.device != initial_state.device or packed_scale.device != initial_state.device:
            raise ValueError("packed K-axis tensors must share initial_state device")
        packed_scale_k = packed_scale
        packed_zero_point = packed_qdata
    elif packed_dual:
        if packed_qdata is None or packed_scale is None or packed_scale_k is None:
            raise ValueError("packed_dual requires qdata, scale_v, and scale_k tensors")
        if packed_qdata.device != initial_state.device:
            raise ValueError("packed dual qdata must share initial_state device")
        if packed_scale.device != initial_state.device or packed_scale_k.device != initial_state.device:
            raise ValueError("packed dual scales must share initial_state device")
        if packed_asymmetric:
            if packed_zero_point is None or packed_zero_point.dtype != torch.int8:
                raise ValueError("affine DUAL requires INT8 zero_point_v")
            if packed_zero_point.device != initial_state.device:
                raise ValueError("affine zero points must share state device")
        else:
            packed_zero_point = packed_qdata
        packed_bits = 4
        packed_group_size = initial_state.shape[-1] // (packed_scale.numel() // (initial_state.shape[-3] * initial_state.shape[-2]))
    else:
        # Triton pointer arguments cannot be None. These are never dereferenced
        # when PACKED_VAXIS is false and preserve the legacy call surface.
        packed_qdata = initial_state.reshape(-1)
        packed_scale = initial_state.reshape(-1)
        packed_scale_k = initial_state.reshape(-1)
        packed_zero_point = initial_state.reshape(-1)
        packed_bits = 0
        packed_asymmetric = False
        packed_group_size = 1

    # Triton pointer arguments cannot be None. The event counter is read only
    # by stochastic direct Dual-Axis writeback; write_pos is a safe dummy for
    # every other specialization.
    if packed_event_counter is None:
        packed_event_counter = write_pos
    elif packed_event_counter.device != initial_state.device:
        raise ValueError("packed event counter must share initial_state device")
    if packed_writeback and packed_dual and packed_stochastic:
        if packed_event_counter.dtype != torch.int64 or packed_event_counter.numel() < 1:
            raise ValueError("stochastic packed writeback requires an int64 event counter")
    if packed_num_slots <= 0:
        raise ValueError("packed_num_slots must be positive")

    if signed_nibble_simplify is None:
        signed_nibble_simplify = os.environ.get("REPLAYSSM_SIGNED_NIBBLE_OPT", "1") == "1"
    if packed_word_load is None:
        packed_word_load = os.environ.get("REPLAYSSM_PACKED_WORD_LOAD", "0") == "1"
    if packed_word_load and packed_dual and (packed_qdata.data_ptr() % 4 != 0 or initial_state.shape[-1] % 8 != 0):
        raise ValueError('Packed word load requires 4-byte alignment and K divisible by 8')

    B = mixed_qkv.shape[0]
    if ring_state_indices is None:
        ring_state_indices = ssm_state_indices
    num_state_slots, HV, V, K = initial_state.shape
    qkv_dim = mixed_qkv.shape[1]
    q_dim = (qkv_dim - HV * V) // 2
    if q_dim <= 0 or q_dim % K != 0:
        raise ValueError(
            f"Invalid packed `mixed_qkv` last dim={qkv_dim} for HV={HV}, V={V}, K={K}."
        )
    H = q_dim // K
    if H <= 0 or HV % H != 0:
        raise ValueError(
            f"Invalid head config inferred from mixed_qkv: H={H}, HV={HV}."
        )
    max_cache_len = d_cache.shape[2]

    # Gate-shape sanity: GDN scalar gate vs KDA per-K gate.
    if is_kda:
        if a.ndim != 3 or tuple(a.shape) != (B, HV, K):
            raise ValueError(
                f"KDA `a` must have shape {(B, HV, K)} (got {tuple(a.shape)})."
            )
        if dt_bias.ndim != 2 or tuple(dt_bias.shape) != (HV, K):
            raise ValueError(
                f"KDA `dt_bias` must have shape {(HV, K)} (got {tuple(dt_bias.shape)})."
            )
        if not a.is_contiguous() or not dt_bias.is_contiguous():
            raise ValueError("KDA `a`/`dt_bias` must be contiguous.")
        g_expect = (HV, max_cache_len, K)
    else:
        if a.ndim != 2 or tuple(a.shape) != (B, HV):
            raise ValueError(
                f"GDN `a` must have shape {(B, HV)} (got {tuple(a.shape)})."
            )
        if dt_bias.ndim != 1 or dt_bias.shape[0] != HV:
            raise ValueError(
                f"GDN `dt_bias` must have shape {(HV,)} (got {tuple(dt_bias.shape)})."
            )
        g_expect = (HV, max_cache_len)

    # Cache shape sanity (per state slot): d=(HV, L, V), k=(H, L, K).
    if tuple(d_cache.shape[1:]) != (HV, max_cache_len, V):
        raise ValueError(
            f"`d_cache` per-slot shape must be {(HV, max_cache_len, V)} "
            f"(got {tuple(d_cache.shape[1:])})."
        )
    if tuple(k_cache.shape[1:]) != (H, max_cache_len, K):
        raise ValueError(
            f"`k_cache` per-slot shape must be {(H, max_cache_len, K)} "
            f"(got {tuple(k_cache.shape[1:])})."
        )
    if tuple(g_cache.shape[1:]) != g_expect:
        raise ValueError(
            f"`g_cache` per-slot shape must be {g_expect} "
            f"(got {tuple(g_cache.shape[1:])})."
        )
    if g_cache.dtype != torch.float32:
        raise ValueError(f"`g_cache` must be float32 (got {g_cache.dtype}).")
    if out.shape != (B, 1, HV, V):
        raise ValueError(
            f"`out` must have shape {(B, 1, HV, V)} (got {tuple(out.shape)})."
        )
    if (
        write_pos.shape[0] != B
        or ssm_state_indices.shape[0] != B
        or ring_state_indices.shape[0] != B
    ):
        raise ValueError(
            "`write_pos`, `ssm_state_indices`, and `ring_state_indices` must "
            f"all have length B={B} (got {write_pos.shape[0]}, "
            f"{ssm_state_indices.shape[0]}, {ring_state_indices.shape[0]})."
        )

    BK = triton.next_power_of_2(K)
    if triton.cdiv(K, BK) != 1:
        raise ValueError(
            f"Cached decode kernel only supports NK_global=1 (got K={K}, BK={BK})."
        )
    if BK % nk != 0:
        raise ValueError(f"nk={nk} must divide BK={BK}.")
    BKT = BK // nk
    if BKT < 16:
        raise ValueError(f"BKT={BKT} must be >=16 for tl.dot (nk={nk}, BK={BK}).")
    if packed_kaxis and BKT != packed_group_size:
        raise ValueError(
            "packed_kaxis requires one K group per tile; "
            f"got BKT={BKT}, group_size={packed_group_size}"
        )
    # K-tiling keeps the per-program tile small enough that a larger BV fits
    # without register spilling -> NV=1 -> half the grid -> fewer redundant
    # cache / metadata loads.
    BV = block_v if block_v is not None else min(triton.next_power_of_2(V), 64)
    if value_fwht:
        if (not packed_dual or not packed_writeback or not packed_stochastic or
            not packed_asymmetric or packed_group_size != 32 or V != 128 or K != 128 or is_kda):
            raise ValueError("Value FWHT requires the fused GDN g32 signed INT4+SR contract")
        BV = 128
        num_warps = 4
    BC = max(16, triton.next_power_of_2(max_cache_len))

    grid = (triton.cdiv(V, BV), B, HV)
    debug_buffer = None
    if packed_writeback and os.environ.get('RESEARCH_STATE_CAPTURE'):
        from capture import before as capture_before
        debug_buffer = capture_before(packed_layer_id, d_cache.shape[0], HV, V, K, mixed_qkv.device)
    compiled = fused_recurrent_linear_replayssm_decode_kernel[grid](
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        o=out,
        h0=initial_state,
        ht=initial_state if debug_buffer is None else debug_buffer,
        d_cache=d_cache,
        k_cache=k_cache,
        g_cache=g_cache,
        ssm_state_indices=ssm_state_indices,
        ring_state_indices=ring_state_indices,
        write_pos=write_pos,
        force_flush=force_flush if force_flush is not None else write_pos,
        scale=scale,
        stride_mixed_qkv_tok=mixed_qkv.stride(0),
        stride_a_tok=a.stride(0),
        stride_b_tok=b.stride(0),
        stride_init_state_token=initial_state.stride(0),
        stride_final_state_token=initial_state.stride(0),
        stride_indices_seq=ssm_state_indices.stride(0),
        stride_ring_indices_seq=ring_state_indices.stride(0),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        BC=BC,
        NK=nk,
        BKT=BKT,
        MAX_CACHE_LEN=max_cache_len,
        SOFTPLUS_THRESHOLD=20.0,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        HAS_FORCE_FLUSH=force_flush is not None,
        IS_KDA=is_kda,
        packed_qdata=packed_qdata,
        packed_scale=packed_scale,
        packed_scale_k=packed_scale_k,
        packed_zero_point=packed_zero_point,
        packed_event_counter=packed_event_counter,
        PACKED_VAXIS=packed_vaxis,
        PACKED_KAXIS=packed_kaxis,
        PACKED_DUAL=packed_dual,
        PACKED_BITS=packed_bits,
        PACKED_ASYMMETRIC=packed_asymmetric,
        PACKED_GROUP_SIZE=packed_group_size,
        PACKED_GROUPS=(
            V // packed_group_size
            if packed_vaxis
            else K // packed_group_size if (packed_kaxis or packed_dual) else 1
        ),
        PACKED_WRITEBACK=packed_writeback,
        PACKED_TILE_GROUPS=(BV // packed_group_size if packed_vaxis else 1),
        PACKED_STOCHASTIC=packed_stochastic,
        PACKED_ROUNDING_SEED=packed_rounding_seed,
        PACKED_LAYER_ID=packed_layer_id,
        PACKED_NUM_SLOTS=packed_num_slots,
        SIGNED_NIBBLE_SIMPLIFY=signed_nibble_simplify,
        PACKED_WORD_LOAD=packed_word_load,
        GROUPED_SYMMETRIC=os.environ.get("REPLAYSSM_GROUPED_SYMMETRIC") == "1",
        DEBUG_WRITEBACK=debug_buffer is not None,
        VALUE_FWHT=value_fwht,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if debug_buffer is not None:
        from capture import after as capture_after
        capture_after(packed_layer_id, debug_buffer, ring_state_indices, write_pos, force_flush)
    fused_recurrent_linear_replayssm_decode.last_compiled = compiled
    return out, initial_state


# Backwards-compatible aliases: the original GDN-only names. Existing callers
# (backend dispatch, tests, microbench) keep working; ``is_kda`` defaults to
# False so these are the GDN path unchanged.
fused_recurrent_gdn_replayssm_decode_kernel = (
    fused_recurrent_linear_replayssm_decode_kernel
)
fused_recurrent_gdn_replayssm_decode = fused_recurrent_linear_replayssm_decode
