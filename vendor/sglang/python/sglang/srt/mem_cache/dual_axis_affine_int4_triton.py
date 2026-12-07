"""One masked affine quantize/round/pack launch; no online parameter solving."""
import torch
import os
import triton
import triton.language as tl


@triton.jit
def _round_affine(x, coord, seed, STOCHASTIC: tl.constexpr, SYMMETRIC: tl.constexpr):
    if STOCHASTIC:
        s = seed.to(tl.uint32) ^ (seed >> 32).to(tl.uint32)
        s = (s ^ (s >> 16)) * 0x7FEB352D
        s = (s ^ (s >> 15)) * 0x846CA68B
        s = s ^ (s >> 16)
        bits = coord.to(tl.uint32) ^ (s + 0x9E3779B9)
        bits = (bits ^ (bits >> 16)) * 0x7FEB352D
        bits = (bits ^ (bits >> 15)) * 0x846CA68B
        bits = bits ^ (bits >> 16)
        u = (bits >> 8).to(tl.float32) * (1.0 / 16777216.0)
        lo = tl.floor(x)
        q = lo + (u < x - lo).to(tl.float32)
    else:
        q = tl.extra.cuda.libdevice.rint(x)
    return tl.minimum(7.0, tl.maximum(-8.0, q)).to(tl.int32) & 15


@triton.jit
def affine_pack_kernel(rows, slots, flush, qdata, sv, sk, zp, event, key_group_map, HAS_MAP: tl.constexpr,
                       H: tl.constexpr, V: tl.constexpr, K: tl.constexpr,
                       NUM_SLOTS: tl.constexpr, LAYER: tl.constexpr,
                       SEED: tl.constexpr, STOCHASTIC: tl.constexpr,
                       BLOCK: tl.constexpr, GROUPS: tl.constexpr, GROUP_SIZE: tl.constexpr, SYMMETRIC: tl.constexpr):
    b, h = tl.program_id(1), tl.program_id(2)
    slot = tl.load(slots + b).to(tl.int64)
    active = tl.load(flush + b) != 0
    if slot < 0 or not active:
        return
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = offset // (K // 2)
    k0 = (offset % (K // 2)) * 2
    mask = v < V
    a = tl.load(sv + (h * V + v) * GROUPS + k0 // GROUP_SIZE, mask, other=1).to(tl.float32)
    z = tl.load(zp + (h * V + v) * GROUPS + k0 // GROUP_SIZE, mask, other=0).to(tl.float32)
    if HAS_MAP:
        g0 = tl.load(key_group_map + h*K + k0, mask, other=0)
        g1 = tl.load(key_group_map + h*K + k0 + 1, mask, other=0)
        a = tl.load(sv + (h*V+v)*GROUPS + g0, mask, other=1).to(tl.float32)
        a1 = tl.load(sv + (h*V+v)*GROUPS + g1, mask, other=1).to(tl.float32)
        z = tl.load(zp + (h*V+v)*GROUPS + g0, mask, other=0).to(tl.float32)
        z1 = tl.load(zp + (h*V+v)*GROUPS + g1, mask, other=0).to(tl.float32)
    else:
        a1, z1 = a, z
    c0 = tl.load(sk + h * K + k0, mask, other=1).to(tl.float32)
    c1 = tl.load(sk + h * K + k0 + 1, mask, other=1).to(tl.float32)
    base = ((b * H + h) * V + v) * K + k0
    x0 = tl.load(rows + base, mask, other=0).to(tl.float32)
    x1 = tl.load(rows + base + 1, mask, other=0).to(tl.float32)
    seed = tl.load(event).to(tl.int64) + slot + SEED + LAYER * NUM_SLOTS
    coord = (h * V + v) * K + k0
    q0 = _round_affine(tl.div_rn(x0, a * c0) + z, coord, seed, STOCHASTIC, SYMMETRIC)
    q1 = _round_affine(tl.div_rn(x1, a1 * c1) + z1, coord + 1, seed, STOCHASTIC, SYMMETRIC)
    out = ((slot * H + h) * V + v) * (K // 2) + k0 // 2
    tl.store(qdata + out, (q0 | (q1 << 4)).to(tl.uint8), mask)


def masked_affine_pack(*, rows, slots, flush_mask, qdata, scale_v, scale_k,
                       zero_point_v, event_counter, layer, rounding, seed, key_group_map=None):
    # Shapes/dtypes are checked before graph capture by the owner. No item(),
    # nonzero(), host transfer, parameter reduction or temporary state here.
    b, h, v, k = rows.shape
    if k != 128 or rows.dtype not in (torch.float32, torch.bfloat16) or not rows.is_contiguous():
        raise ValueError("affine serving pack requires contiguous FP32 (or legacy BF16) [B,H,V,128]")
    if slots.numel() != b or flush_mask.numel() != b or qdata.dtype != torch.uint8:
        raise ValueError("affine pack batch/payload contract mismatch")
    if scale_v.shape[:2] != (h, v) or tuple(scale_k.shape) != (h, k) or zero_point_v.shape != scale_v.shape or scale_v.ndim not in (2,3):
        raise ValueError("affine pack metadata shape mismatch")
    if scale_v.dtype != torch.float32 or scale_k.dtype != torch.float32 or zero_point_v.dtype != torch.int8:
        raise ValueError("affine metadata dtype mismatch")
    if rounding not in ("nearest", "stochastic"):
        raise ValueError("unsupported rounding")
    affine_pack_kernel[(triton.cdiv(v * (k // 2), 256), b, h)](
        rows, slots, flush_mask, qdata, scale_v, scale_k, zero_point_v,
        event_counter, key_group_map if key_group_map is not None else slots,
        HAS_MAP=key_group_map is not None, H=h, V=v, K=k, NUM_SLOTS=qdata.shape[0], LAYER=layer,
        SEED=seed, STOCHASTIC=rounding == "stochastic", BLOCK=256,
        GROUPS=scale_v.numel()//(h*v), GROUP_SIZE=k//(scale_v.numel()//(h*v)),
        SYMMETRIC=os.environ.get("REPLAYSSM_GROUPED_SYMMETRIC") == "1",
        num_warps=4, enable_fp_fusion=False)
