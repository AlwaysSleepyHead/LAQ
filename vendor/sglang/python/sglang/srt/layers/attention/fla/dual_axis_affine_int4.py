"""Offline joint affine calibration and an auditable fixed-parameter reference.

Contract v1: q=clip(R(x/(sv*sk)+zv), -8, 7), xhat=(q-zv)*sv*sk.
Parameters are [H,V], [H,K], [H,V]; never indexed by request/slot.
The 1xK row owns its affine offset, while K scales are shared across V.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
import os

QMIN, QMAX = -8, 7
CONTRACT = "dual_axis_affine_s4_row_zp_v1"


def pack_signed(q: torch.Tensor) -> torch.Tensor:
    if q.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("signed INT4 packing requires integer codes")
    if q.shape[-1] % 2:
        raise ValueError("checkpoint K must be even")
    if bool(((q < QMIN) | (q > QMAX)).any()):
        raise ValueError("signed INT4 codes must be in [-8,7]")
    n = q.to(torch.int16) & 15
    return (n[..., 0::2] | (n[..., 1::2] << 4)).to(torch.uint8)


def unpack_signed(qdata: torch.Tensor) -> torch.Tensor:
    if qdata.dtype != torch.uint8:
        raise TypeError("physical checkpoint payload must be uint8")
    n = torch.stack((qdata & 15, qdata >> 4), dim=-1).flatten(-2).to(torch.int16)
    return ((n ^ 8) - 8).to(torch.int8)


def uniform_from_seed(seed_rows: torch.Tensor, h: int, v: int, k: int) -> torch.Tensor:
    """affine_hash_v3: diffuse seed before combining with head/code coordinates."""
    seeds = seed_rows.reshape(-1, h, 1, 1).to(torch.int64)
    coord = torch.arange(h * v * k, device=seeds.device, dtype=torch.int64).reshape(1, h, v, k)
    mask = 0xFFFFFFFF
    seed32 = (seeds ^ (seeds >> 32)) & mask
    seed32 = ((seed32 ^ (seed32 >> 16)) * 0x7FEB352D) & mask
    seed32 = ((seed32 ^ (seed32 >> 15)) * 0x846CA68B) & mask
    seed32 = (seed32 ^ (seed32 >> 16)) & mask
    x = (coord ^ ((seed32 + 0x9E3779B9) & mask)) & mask
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & mask
    x = ((x ^ (x >> 15)) * 0x846CA68B) & mask
    x = (x ^ (x >> 16)) & mask
    return (x >> 8).float() * (1.0 / 16777216.0)


def validate_params(sv: torch.Tensor, sk: torch.Tensor, zv: torch.Tensor) -> None:
    if sv.ndim not in (2,3) or sk.ndim != 2 or zv.shape != sv.shape or sv.shape[0] != sk.shape[0]:
        raise ValueError("expected scale_v[H,V], scale_k[H,K], zero_point_v[H,V]")
    if sv.dtype != torch.float32 or sk.dtype != torch.float32 or zv.dtype != torch.int8:
        raise ValueError("scales must be FP32 and row zero-points INT8")
    if not (sv.device == sk.device == zv.device):
        raise ValueError("affine metadata must share one device")
    if not torch.isfinite(sv).all() or not torch.isfinite(sk).all() or not (sv > 0).all() or not (sk > 0).all():
        raise ValueError("joint scales must be finite and strictly positive")
    if ((zv < QMIN) | (zv > QMAX)).any():
        raise ValueError("row zero-point must be in signed INT4 range")


def quantize_fixed(x, sv, sk, zv, *, rounding="nearest", seed_rows=None, validate=True):
    """CPU/Torch reference. GPU production uses a fused masked packer."""
    if rounding not in ("nearest", "stochastic"):
        raise ValueError("rounding must be nearest or stochastic")
    if x.ndim != 4 or tuple(x.shape[1:]) != (sv.shape[0], sv.shape[1], sk.shape[1]):
        raise ValueError("x must have shape [B,H,V,K] matching the metadata")
    if x.shape[-1] % 2:
        raise ValueError("checkpoint K must be even")
    if validate:
        validate_params(sv, sk, zv)
        if x.device != sv.device or not torch.isfinite(x).all():
            raise ValueError("input must be finite and on the metadata device")
    groups = sv.shape[-1] if sv.ndim == 3 else 1
    assert x.shape[-1] % groups == 0
    a = sv if sv.ndim == 3 else sv.unsqueeze(-1)
    z = zv if zv.ndim == 3 else zv.unsqueeze(-1)
    a = a.repeat_interleave(x.shape[-1] // groups, dim=-1)
    z = z.repeat_interleave(x.shape[-1] // groups, dim=-1)
    normalized = x.float() / (a[None] * sk[None, :, None, :])
    normalized = normalized + z[None].float()
    if rounding == "nearest":
        q = normalized.round()
    else:
        if seed_rows is None or seed_rows.numel() != x.shape[0] * x.shape[1]:
            raise ValueError("SR requires one explicit effective seed per [B,H]")
        low = normalized.floor()
        u = uniform_from_seed(seed_rows, *x.shape[1:])
        q = low + (u < normalized - low).float()
    qmin = QMIN
    q = q.clamp(qmin, QMAX).to(torch.int8)
    # Capture-safe unchecked pack; eager validation happened above.
    n = q.to(torch.int16) & 15
    return (n[..., 0::2] | (n[..., 1::2] << 4)).to(torch.uint8)


def dequantize_fixed(qdata, sv, sk, zv, *, dtype=torch.float32):
    q = unpack_signed(qdata).float()
    groups = sv.shape[-1] if sv.ndim == 3 else 1
    a = sv if sv.ndim == 3 else sv.unsqueeze(-1)
    z = zv if zv.ndim == 3 else zv.unsqueeze(-1)
    a = a.repeat_interleave(q.shape[-1] // groups, dim=-1)
    z = z.repeat_interleave(q.shape[-1] // groups, dim=-1)
    return (((q - z[None].float()) * a[None]) * sk[None, :, None, :]).to(dtype)


@dataclass(frozen=True)
class CalibrationResult:
    scale_v: torch.Tensor
    scale_k: torch.Tensor
    zero_point_v: torch.Tensor
    history_mse: tuple[float, ...]
    iterations: int


@torch.no_grad()
def calibrate_offline(samples: torch.Tensor, *, iterations=4, eps=1e-8, sample_weights=None, symmetric=False) -> CalibrationResult:
    """Minimize calibration MSE using positive ALS and 16-way row-z search.

    Input [N,H,V,K] must come only from the calibration split. This function
    is deliberately separate from every online quantize/dequantize entry.
    Cost O(iterations*16*N*H*V*K), all paid offline. Best-so-far selection is
    per head and prevents a coordinate step from increasing calibration MSE.
    Nearest fits one shared artifact; NR and SR use those same frozen params.
    """
    if samples.ndim != 4 or min(samples.shape) < 1 or samples.shape[-1] % 2:
        raise ValueError("calibration requires nonempty [N,H,V,K], even K")
    if not isinstance(iterations, int) or iterations < 0 or eps <= 0:
        raise ValueError("invalid offline calibration iteration/epsilon")
    qmin = -8
    x = samples.float()
    if not torch.isfinite(x).all():
        raise ValueError("calibration rejects NaN/Inf")
    weights = None
    if sample_weights is not None:
        weights = torch.as_tensor(sample_weights, device=x.device, dtype=torch.float32)
        if (weights.shape != (x.shape[0],) or not torch.isfinite(weights).all()
                or not (weights > 0).all()):
            raise ValueError('sample_weights must be finite positive [N]')
        total_weight = weights.sum()
        if not torch.isfinite(total_weight):
            raise ValueError('sample_weights total must be finite')
        weights = (weights / total_weight).reshape(-1, 1, 1, 1)
    def sum_nk(value):
        return value.sum((0, 3)) if weights is None else (value * weights).sum((0, 3))
    lo = x.amin((0, 3)).clamp_max(0)
    hi = x.amax((0, 3)).clamp_min(0)
    sv = (hi - lo) / 15.0
    sv = torch.where(sv > eps, sv, torch.ones_like(sv))
    sk = torch.ones((x.shape[1], x.shape[3]), dtype=torch.float32, device=x.device)
    zv = (-8.0 - lo / sv).round().clamp(qmin, 7).to(torch.int8)
    zero_rows = (hi == 0) & (lo == 0)
    zv = torch.where(zero_rows, torch.zeros_like(zv), zv)

    if symmetric:
        sv = torch.maximum(hi.abs(), lo.abs()) / 7.0
        sv = torch.where(sv > eps, sv, torch.ones_like(sv))
        zv = torch.zeros_like(zv)

    def codes(a, b, z):
        return (x / (a[None, :, :, None] * b[None, :, None, :]) + z[None, :, :, None].float()).round().clamp(qmin, 7)

    def mse(a, b, z):
        q = codes(a, b, z)
        restored = ((q - z[None, :, :, None].float()) * a[None, :, :, None]) * b[None, :, None, :]
        error = (x - restored).square()
        return error.mean((0, 2, 3)) if weights is None else (error * weights).sum(0).mean((1, 2))

    best = mse(sv, sk, zv)
    history = [float(best.mean())]
    for _ in range(iterations):
        centered = codes(sv, sk, zv) - zv[None, :, :, None].float()
        w = centered * sk[None, :, None, :]
        d = sum_nk(w.square())
        a = torch.where(d > eps, sum_nk(x * w) / d.clamp_min(eps), sv).clamp_min(eps)
        w = centered * a[None, :, :, None]
        d = w.square().sum((0, 2)) if weights is None else (w.square() * weights).sum((0, 2))
        numerator = (x * w).sum((0, 2)) if weights is None else (x * w * weights).sum((0, 2))
        b = torch.where(d > eps, numerator / d.clamp_min(eps), sk).clamp_min(eps)
        gauge = b.mean(-1, keepdim=True).clamp_min(eps)
        b, a = b / gauge, a * gauge
        normalized = x / (a[None, :, :, None] * b[None, :, None, :])
        z = zv.clone()

        def row_error(candidate):
            shift = candidate[None, :, :, None].float()
            q = (normalized + shift).round().clamp(qmin, 7)
            out = ((q - shift) * a[None, :, :, None]) * b[None, :, None, :]
            return sum_nk((x - out).square())

        err = row_error(z)
        for value in ([] if symmetric else range(-8, 8)):
            candidate = torch.full_like(z, value)
            trial = row_error(candidate)
            improve = trial < err
            z, err = torch.where(improve, candidate, z), torch.minimum(err, trial)
        trial = mse(a, b, z)
        accept = torch.isfinite(trial) & (trial <= best)
        sv = torch.where(accept[:, None], a, sv)
        sk = torch.where(accept[:, None], b, sk)
        zv = torch.where(accept[:, None], z, zv)
        best = torch.where(accept, trial, best)
        history.append(float(best.mean()))
    validate_params(sv, sk, zv)
    return CalibrationResult(sv.contiguous(), sk.contiguous(), zv.contiguous(), tuple(history), iterations)
