"""CPU numerical reference. Production inference uses the archived CUDA runtime.

Quantizer input is FP32; reconstruction remains FP32. Do not insert a
BF16 conversion before quantization. The production SR comparison uses a
24-bit uniform grid; expectation calculations preserve that discretization.
"""
from __future__ import annotations

import numpy as np

QMIN, QMAX = -8, 7
SR_LEVELS = 2**24


def bf16(x):
    """Round FP32 to BF16, round-to-nearest-even, represented as FP32."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1))
            & np.uint32(0xffff0000)).view(np.float32)


def steps(scale_v, scale_k, group_size=32):
    """sv: [H,V,K/G]; sk: [H,K]; return [H,V,K]."""
    v = np.asarray(scale_v)
    k = np.asarray(scale_k)
    if v.dtype != np.float32 or k.dtype != np.float32:
        raise ValueError("Both scale arrays must be FP32")
    if v.ndim != 3 or k.ndim != 2 or v.shape[0] != k.shape[0]:
        raise ValueError("Expected sv [H,V,K/G], sk [H,K]")
    if v.shape[-1] * group_size != k.shape[-1]:
        raise ValueError("Scale shape and group size disagree")
    if not all(np.isfinite(a).all() and (a > 0).all() for a in (v, k)):
        raise ValueError("Scales must be finite and positive")
    return np.repeat(v, group_size, axis=-1) * k[:, None, :]


def moments(x, v, k, group_size=32, *, readback="fp32"):
    """Expected FP32 readback error, SR variance, normalized x, step.

    Endpoint multiplication order is q*sv*sk (not q*(sv*sk)): this matters
    at BF16 rounding boundaries. Broadcasting supports [N,H,V,K] states.
    """
    sv = np.repeat(v, group_size, axis=-1)
    step = sv * k[:, None, :]
    z = x / step
    clamped = np.clip(z, QMIN, QMAX)
    low = np.floor(clamped)
    p = (np.ceil((clamped - low).astype(np.float64) * SR_LEVELS)
         / SR_LEVELS).astype(np.float32)
    high = np.minimum(low + 1, QMAX)
    lo = low * sv * k[:, None, :]
    hi = high * sv * k[:, None, :]
    if readback == "bf16":
        lo, hi = bf16(lo), bf16(hi)
    elif readback != "fp32":
        raise ValueError("readback must be fp32 or explicit historical bf16")
    gap = hi - lo
    return lo + p * gap - x, p * (1 - p) * gap**2, z, step


def quantize_reference(x, v, k, uniform, group_size=32):
    """Reference SR; uniform must be explicit, on {0,...,2^24-1}/2^24.

    This does not reproduce the CUDA PRNG's slot/event assignment. Use it
    for numerical checks, never to claim bitwise full-model reproduction.
    """
    delta = steps(v, k, group_size)
    z = np.asarray(x, dtype=np.float32) / delta
    u = np.asarray(uniform)
    if u.shape != z.shape or not np.isfinite(u).all() or np.any((u < 0) | (u >= 1)):
        raise ValueError("One uniform [0,1) sample is required per element")
    if np.any(u.astype(np.float64) * SR_LEVELS != np.floor(u.astype(np.float64) * SR_LEVELS)):
        raise ValueError("Uniform samples must lie on the 24-bit SR grid")
    low = np.floor(z)
    return np.clip(low + (u < z - low), QMIN, QMAX).astype(np.int8)


def dequantize_reference(q, v, k, group_size=32, *, readback="fp32"):
    """Apply scales with FP32 readback; does not alter the FP32 scale files."""
    q = np.asarray(q)
    if np.any((q < QMIN) | (q > QMAX)):
        raise ValueError("INT4 code out of range")
    sv = np.repeat(v, group_size, axis=-1)
    value = q.astype(np.float32) * sv * k[:, None, :]
    if readback == "bf16":
        return bf16(value)
    if readback != "fp32":
        raise ValueError("Unknown readback precision")
    return value


def pack_int4(q):
    """Logical reference: consecutive Key pairs, first code in low nibble.

    Physical CUDA pools additionally have their own strides/addressing;
    use their native packing functions for GPU inference.
    """
    q = np.asarray(q)
    if q.shape[-1] % 2 or not np.issubdtype(q.dtype, np.integer):
        raise ValueError("An even Key dimension and integer codes are required")
    if np.any((q < QMIN) | (q > QMAX)):
        raise ValueError("INT4 code out of range")
    nibble = q.astype(np.uint8) & 15
    return nibble[..., ::2] | (nibble[..., 1::2] << 4)


def unpack_int4(packed):
    packed = np.asarray(packed)
    if packed.dtype != np.uint8:
        raise ValueError("Packed payload must be uint8")
    raw = np.stack((packed & 15, packed >> 4), axis=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2).astype(np.int8)
    return np.where(raw >= 8, raw - 16, raw).astype(np.int8)
