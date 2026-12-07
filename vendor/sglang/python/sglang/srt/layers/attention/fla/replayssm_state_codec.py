"""Reference codecs for ReplaySSM persistent checkpoints.

The authoritative checkpoint layout is ``[..., HV, V, K]``. K-axis and
V-axis codecs are independent single-axis baselines. ``int4-dual-axis-sym``
is the joint codec: one nibble-packed qdata tensor is reconstructed with
separable positive scales ``scale_v[..., V] * scale_k[..., K]``.

The legacy ``mode='int8'`` and ``mode='int4'`` constructors remain exact
aliases for INT8-KG64-SYM and INT4-KG64-SYM respectively.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Tuple

import torch


_MODE_BITS = {"none": 0, "int8": 8, "int4": 4}
_DUAL_AXIS_DEFAULT_ITERATIONS = 4
_DUAL_AXIS_DEFAULT_EPS = 1e-8
_NAMED_CONFIGS = {
    "none": (0, "K", 64, "symmetric"),
    "int8": (8, "K", 64, "symmetric"),
    "int4": (4, "K", 64, "symmetric"),
    "int8-kg64-sym": (8, "K", 64, "symmetric"),
    "int4-kg64-sym": (4, "K", 64, "symmetric"),
    "int8-vg32-sym": (8, "V", 32, "symmetric"),
    "int4-vg64-sym": (4, "V", 64, "symmetric"),
    "int4-kg32-sym": (4, "K", 32, "symmetric"),
    "int4-kg16-sym": (4, "K", 16, "symmetric"),
    "int4-vg32-sym": (4, "V", 32, "symmetric"),
    "int4-vg32-asym": (4, "V", 32, "asymmetric"),
    "int4-dual-axis-sym": (4, "DUAL", 64, "symmetric"),
    "int4-dual-axis-asym": (4, "DUAL", 128, "asymmetric"),
}


@dataclass(frozen=True)
class QuantizerConfig:
    """Explicit codec contract; no axis or scheme is inferred from bit width."""

    bits: int
    axis: str
    group_size: int
    scheme: str
    scale_dtype: torch.dtype = torch.bfloat16
    zero_point_dtype: Optional[torch.dtype] = None
    packed: bool = True
    rounding: str = "nearest"

    def __post_init__(self) -> None:
        axis = self.axis.upper()
        scheme = self.scheme.lower()
        rounding = self.rounding.lower()
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "rounding", rounding)
        if self.bits not in (0, 4, 8):
            raise ValueError(f"bits must be 0, 4, or 8, got {self.bits!r}")
        if axis not in ("K", "V", "DUAL"):
            raise ValueError(f"axis must be K, V, or DUAL, got {self.axis!r}")
        _validate_group_size(self.group_size)
        if scheme not in ("symmetric", "asymmetric"):
            raise ValueError(f"scheme must be symmetric or asymmetric, got {scheme!r}")
        if rounding not in ("nearest", "stochastic"):
            raise ValueError(
                "rounding must be nearest or stochastic, got "
                f"{rounding!r}"
            )
        if axis == "DUAL":
            if self.bits != 4 or self.packed is not True:
                raise ValueError("DUAL contract requires packed INT4")
            if self.scale_dtype != torch.float32:
                raise ValueError("DUAL contract requires FP32 scale_v/scale_k")
        elif self.scale_dtype != torch.bfloat16:
            raise ValueError("single-axis reference codecs require BF16 scale storage")
        expected_zp = (torch.int8 if axis == "DUAL" else torch.uint8) if scheme == "asymmetric" else None
        if self.zero_point_dtype != expected_zp:
            raise ValueError(
                "zero_point_dtype must be UINT8 for asymmetric and NONE for symmetric"
            )
        if self.bits == 8 and self.packed:
            raise ValueError("INT8 qdata is not packed")
        if self.bits == 4 and not self.packed:
            raise ValueError("INT4 reference payload must be nibble-packed")
        if scheme == "asymmetric" and self.bits != 4:
            raise ValueError("only INT4 asymmetric affine is defined")

    @classmethod
    def from_name(cls, name: str) -> "QuantizerConfig":
        key = str(name).lower()
        if key not in _NAMED_CONFIGS:
            raise ValueError(f"unknown quantizer name {name!r}")
        bits, axis, group_size, scheme = _NAMED_CONFIGS[key]
        return cls(
            bits=bits,
            axis=axis,
            group_size=group_size,
            scheme=scheme,
            scale_dtype=torch.float32 if axis == "DUAL" else torch.bfloat16,
            zero_point_dtype=(torch.int8 if axis == "DUAL" else torch.uint8) if scheme == "asymmetric" else None,
            packed=bits == 4,
        )

    @property
    def canonical_name(self) -> str:
        if self.axis == "DUAL":
            return "INT4-DUAL-AXIS-ASYM" if self.scheme == "asymmetric" else "INT4-DUAL-AXIS-SYM"
        if self.bits == 0:
            return "NONE"
        suffix = "ASYM" if self.scheme == "asymmetric" else "SYM"
        return f"INT{self.bits}-{self.axis}G{self.group_size}-{suffix}"

    def require_signed_s4_writeback(self) -> None:
        """Require the unified packed DUAL INT4 [-8,7] GPU contract."""
        if self.axis != "DUAL" or self.bits != 4 or not self.packed:
            raise ValueError("Signed [-8,7] GPU writeback requires packed DUAL INT4")

    def as_dict(self) -> dict:
        result = {
            "bits": self.bits,
            "axis": self.axis,
            "group_size": self.group_size,
            "scheme": self.scheme,
            "scale_dtype": "FP32" if self.scale_dtype == torch.float32 else "BF16",
            "zero_point_dtype": ("INT8" if self.zero_point_dtype == torch.int8 else "UINT8") if self.zero_point_dtype else "NONE",
            "packed": self.packed,
        }
        if self.axis == "DUAL":
            result.update({
                "scale_layout": ["scale_v", "scale_k"],
                "scale_granularity": "per-value-row-and-per-key-column",
            })
            result.update({"qmin": -8, "qmax": 7, "signed_s4_gpu_compatible": True})
            if self.scheme == "asymmetric":
                result.update({"qmin": -8, "qmax": 7, "zero_point_granularity": "per-value-row", "parameter_source": "offline-only"})
        return result


@dataclass(frozen=True)
class QuantizedState:
    """Reference payload plus all logical metadata needed for reconstruction."""

    qdata: torch.Tensor
    scale: torch.Tensor
    zero_point: Optional[torch.Tensor]
    original_shape: Tuple[int, ...]
    original_dtype: torch.dtype
    config: QuantizerConfig
    mode: str
    scale_v: Optional[torch.Tensor] = None
    scale_k: Optional[torch.Tensor] = None
    objective_tensor: Optional[torch.Tensor] = None

    @property
    def logical_numel(self) -> int:
        n = 1
        for dim in self.original_shape:
            n *= dim
        return n

    @property
    def group_size(self) -> int:
        return self.config.group_size

    @property
    def bits(self) -> int:
        return self.config.bits


def _validate_group_size(group_size: int) -> None:
    if not isinstance(group_size, int) or group_size <= 0:
        raise ValueError(f"group_size must be a positive int, got {group_size!r}")


def _validate_finite(x: torch.Tensor) -> None:
    if not torch.isfinite(x).all().item():
        raise ValueError("ReplaySSM reference codec rejects NaN/Inf input")


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 [-8,7]."""
    if q.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("pack_int4 expects a signed integer tensor")
    flat = q.reshape(-1)
    if flat.numel() and ((flat < -8) | (flat > 7)).any().item():
        raise ValueError("signed INT4 q codes must be in [-8, 7]")
    flat = flat.to(torch.int16)  # Narrow only after checking original integer values.
    if flat.numel() % 2:
        flat = torch.cat(
            [flat, torch.zeros(1, dtype=flat.dtype, device=flat.device)]
        )
    encoded = (flat & 0xF).to(torch.uint8).reshape(-1, 2)
    return encoded[:, 0] | (encoded[:, 1] << 4)


def pack_int4_graph_safe(q: torch.Tensor) -> torch.Tensor:
    """Capture-safe signed INT4 packer; caller provides codes in [-8,7]."""
    flat = q.reshape(-1).to(torch.int16)
    if flat.numel() % 2:
        flat = torch.cat(
            [flat, torch.zeros(1, dtype=flat.dtype, device=flat.device)]
        )
    encoded = (flat & 0xF).to(torch.uint8).reshape(-1, 2)
    return encoded[:, 0] | (encoded[:, 1] << 4)


def unpack_int4(packed: torch.Tensor, original_numel: int) -> torch.Tensor:
    """Unpack signed nibbles and trim logical padding."""
    vals = unpack_uint4(packed, original_numel).to(torch.int16)
    vals = torch.where(vals >= 8, vals - 16, vals)
    return vals.to(torch.int8)


def pack_uint4(q: torch.Tensor) -> torch.Tensor:
    """Pack affine q codes in [0, 15], supporting odd logical lengths."""
    if q.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TypeError("pack_uint4 expects an integer tensor")
    flat = q.reshape(-1)
    if flat.numel() and ((flat < 0) | (flat > 15)).any().item():
        raise ValueError("INT4 asymmetric q codes must be in [0, 15]")
    flat = flat.to(torch.int16)  # Narrow only after checking original integer values.
    if flat.numel() % 2:
        flat = torch.cat(
            [flat, torch.zeros(1, dtype=flat.dtype, device=flat.device)]
        )
    encoded = flat.to(torch.uint8).reshape(-1, 2)
    return (encoded[:, 0] & 0xF) | ((encoded[:, 1] & 0xF) << 4)


def unpack_uint4(packed: torch.Tensor, original_numel: int) -> torch.Tensor:
    if packed.dtype != torch.uint8:
        raise TypeError("unpack_uint4 expects uint8 packed data")
    if original_numel < 0 or packed.numel() * 2 < original_numel:
        raise ValueError("original_numel is inconsistent with packed payload")
    p = packed.reshape(-1)
    low = p & 0xF
    high = (p >> 4) & 0xF
    return torch.stack((low, high), dim=1).reshape(-1)[:original_numel]


def _unpack_int4_rows(
    packed: torch.Tensor, nrows: int, width: int, *, unsigned: bool
) -> torch.Tensor:
    """Remove per-row nibble padding rather than trimming only globally."""
    p = packed.reshape(nrows, (width + 1) // 2)
    low = p & 0xF
    high = (p >> 4) & 0xF
    vals = torch.stack((low, high), dim=-1).reshape(nrows, -1)[:, :width]
    if unsigned:
        return vals
    signed = vals.to(torch.int16)
    return torch.where(signed >= 8, signed - 16, signed).to(torch.int8)


def _axis_last_view(
    x: torch.Tensor, axis: str
) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    if x.ndim == 0:
        raise ValueError("codec expects at least one logical dimension")
    if axis == "V":
        if x.ndim < 2:
            raise ValueError("V-axis codec expects layout [..., V, K]")
        transformed = x.movedim(-2, -1)
    else:
        transformed = x
    axis_length = transformed.shape[-1]
    if axis_length == 0:
        raise ValueError(f"{axis} dimension must be nonzero")
    return transformed.reshape(-1, axis_length), tuple(transformed.shape)


def _scale_shape(
    transformed_shape: Tuple[int, ...], groups: int
) -> Tuple[int, ...]:
    return transformed_shape[:-1] + (groups,)


class ReplaySSMStateCodec:
    """Algorithm/reference codec; not a production V-axis fused kernel."""

    def __init__(
        self,
        mode: str = "none",
        group_size: Optional[int] = None,
        *,
        axis: Optional[str] = None,
        scheme: Optional[str] = None,
        config: Optional[QuantizerConfig] = None,
        rounding: str = "nearest",
        rounding_seed: int = 0,
        dual_axis_iterations: int = _DUAL_AXIS_DEFAULT_ITERATIONS,
        dual_axis_eps: float = _DUAL_AXIS_DEFAULT_EPS,
    ):
        if config is not None:
            if group_size is not None or axis is not None or scheme is not None:
                raise ValueError("config cannot be combined with axis/group_size/scheme")
            cfg = config
        else:
            key = str(mode).lower()
            if (
                key in _NAMED_CONFIGS
                and group_size is None
                and axis is None
                and scheme is None
            ):
                cfg = QuantizerConfig.from_name(key)
            else:
                if key not in _MODE_BITS:
                    raise ValueError(
                        f"mode must be none, int8, int4, or a named config, got {mode!r}"
                    )
                bits = _MODE_BITS[key]
                resolved_axis = (axis or "K").upper()
                resolved_group = 64 if group_size is None else group_size
                resolved_scheme = (scheme or "symmetric").lower()
                cfg = QuantizerConfig(
                    bits=bits,
                    axis=resolved_axis,
                    group_size=resolved_group,
                    scheme=resolved_scheme,
                    scale_dtype=torch.float32 if resolved_axis == "DUAL" else torch.bfloat16,
                    zero_point_dtype=(
                        (torch.int8 if resolved_axis == "DUAL" else torch.uint8) if resolved_scheme == "asymmetric" else None
                    ),
                    packed=bits == 4,
                )
        rounding = str(rounding).lower()
        if rounding not in ("nearest", "stochastic"):
            raise ValueError(
                "rounding must be nearest or stochastic, got "
                f"{rounding!r}"
            )
        if not isinstance(rounding_seed, int) or rounding_seed < 0:
            raise ValueError("rounding_seed must be a non-negative int")
        if not isinstance(dual_axis_iterations, int) or dual_axis_iterations < 1:
            raise ValueError("dual_axis_iterations must be a positive int")
        if not isinstance(dual_axis_eps, (float, int)) or dual_axis_eps <= 0:
            raise ValueError("dual_axis_eps must be positive")
        if cfg.rounding != rounding:
            cfg = replace(cfg, rounding=rounding)
        self.config = cfg
        self.bits = cfg.bits
        self.group_size = cfg.group_size
        self.axis = cfg.axis
        self.scheme = cfg.scheme
        self.mode = str(mode).lower()
        self.rounding = rounding
        self.rounding_seed = rounding_seed
        self.dual_axis_iterations = dual_axis_iterations
        self.dual_axis_eps = float(dual_axis_eps)
        self._quantize_call_index = 0
        self._last_effective_rounding_seed: Optional[int] = None
        self._last_quantize_objective: Optional[float] = None

    @property
    def effective_rounding_seed(self) -> Optional[int]:
        """Seed used by the most recent stochastic quantize call."""
        return self._last_effective_rounding_seed

    @property
    def quantize_objective(self) -> Optional[float]:
        """Mean squared reconstruction error of the most recent quantize call.

        This is lifecycle telemetry for the joint codec.  Single-axis modes
        intentionally report ``None`` so their existing event schema remains
        semantically unchanged.
        """
        return self._last_quantize_objective

    @property
    def name(self) -> str:
        return self.config.canonical_name

    def _round_codes(
        self, values: torch.Tensor, generator: Optional[torch.Generator]
    ) -> torch.Tensor:
        if self.rounding == "nearest":
            return torch.round(values)
        lower = torch.floor(values)
        fraction = values - lower
        random = torch.rand(
            values.shape,
            dtype=torch.float32,
            device=values.device,
            generator=generator,
        )
        return lower + (random < fraction).to(values.dtype)

    def _next_generator(self, device: torch.device) -> Optional[torch.Generator]:
        if self.rounding != "stochastic":
            self._last_effective_rounding_seed = None
            return None
        seed = (self.rounding_seed + self._quantize_call_index) % (2**63 - 1)
        self._quantize_call_index += 1
        self._last_effective_rounding_seed = seed
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        return generator

    @staticmethod
    def _stateless_uniform(
        nrows: int,
        v_dim: int,
        k_dim: int,
        seed_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Capture-safe counter-hash uniforms keyed by row seed and code index.

        ``counter_hash_v1`` intentionally uses only integer operations before
        converting the high 24 bits to FP32.  CUDA, Triton, and this reference
        path therefore consume the same stateless stream without touching the
        model sampling RNG or paying for a transcendental ``sin`` per code.
        """
        code_index = torch.arange(
            v_dim * k_dim, dtype=torch.int64, device=seed_rows.device
        ).reshape(1, v_dim, k_dim)
        row_seed = seed_rows.to(torch.int64).reshape(nrows, 1, 1)
        mask32 = 0xFFFFFFFF
        seed32 = (row_seed ^ (row_seed >> 32)) & mask32
        x = (code_index ^ ((seed32 + 0x9E3779B9) & mask32)) & mask32
        x = ((x ^ (x >> 16)) * 0x7FEB352D) & mask32
        x = ((x ^ (x >> 15)) * 0x846CA68B) & mask32
        x = (x ^ (x >> 16)) & mask32
        return (x >> 8).to(torch.float32) * (1.0 / 16777216.0)

    def _round_codes_stateless(
        self, values: torch.Tensor, seed_rows: torch.Tensor
    ) -> torch.Tensor:
        if self.rounding == "nearest":
            return torch.round(values)
        lower = torch.floor(values)
        fraction = values - lower
        random = self._stateless_uniform(
            values.shape[0], values.shape[1], values.shape[2], seed_rows
        )
        return lower + (random < fraction).to(values.dtype)

    @torch.no_grad()
    def quantize_graph_safe(
        self, x: torch.Tensor, seed_rows: torch.Tensor
    ) -> QuantizedState:
        """Fixed-shape DUAL quantization with no host sync or private RNG.

        This path is used only by CUDA-graph replay.  It intentionally omits
        finite-input validation and Python telemetry; callers validate inputs
        in eager mode and record graph telemetry in device tensors.  The
        stochastic branch uses a deterministic tensor hash keyed by the
        supplied per-row seed and code index, so replay never touches global
        RNG state or creates a ``torch.Generator`` during capture.
        """
        if self.axis == "DUAL" and self.scheme == "asymmetric":
            raise ValueError("affine DUAL online path requires immutable offline scales/zero_point_v")
        if self.axis != "DUAL":
            raise ValueError("quantize_graph_safe is only defined for DUAL")
        if x.ndim < 2:
            raise ValueError("DUAL codec expects layout [..., V, K]")
        v_dim, k_dim = x.shape[-2:]
        if k_dim % 2:
            raise ValueError("packed INT4 dual-axis K dimension must be even")
        logical_shape = tuple(x.shape)
        rows = x.float().reshape(-1, v_dim, k_dim)
        nrows = rows.shape[0]
        eps = self.dual_axis_eps
        seed_rows = seed_rows.reshape(nrows)
        scale_v = rows.abs().amax(dim=-1).div(7.0)
        scale_v = torch.where(scale_v > eps, scale_v, torch.ones_like(scale_v))
        scale_k = torch.ones((nrows, k_dim), dtype=torch.float32, device=x.device)
        for _ in range(self.dual_axis_iterations):
            denom = scale_v.unsqueeze(-1) * scale_k.unsqueeze(-2)
            q = self._round_codes_stateless(rows / denom, seed_rows).clamp(-8, 7)
            qf = q.float()
            weighted_v = qf * scale_k.unsqueeze(-2)
            denom_v = weighted_v.square().sum(dim=-1)
            numer_v = (rows * weighted_v).sum(dim=-1)
            scale_v = torch.where(
                denom_v > eps,
                numer_v / denom_v,
                torch.ones_like(denom_v),
            ).clamp_min(eps)
            weighted_k = qf * scale_v.unsqueeze(-1)
            denom_k = weighted_k.square().sum(dim=-2)
            numer_k = (rows * weighted_k).sum(dim=-2)
            scale_k = torch.where(
                denom_k > eps,
                numer_k / denom_k,
                torch.ones_like(denom_k),
            ).clamp_min(eps)
            gauge = scale_k.mean(dim=-1, keepdim=True).clamp_min(eps)
            scale_k = scale_k / gauge
            scale_v = scale_v * gauge
        denom = scale_v.unsqueeze(-1) * scale_k.unsqueeze(-2)
        q = self._round_codes_stateless(rows / denom, seed_rows).clamp(-8, 7).to(torch.int8)
        reconstruction = q.float() * scale_v.unsqueeze(-1) * scale_k.unsqueeze(-2)
        objective_tensor = (rows - reconstruction).square().mean(dim=(-2, -1))
        qdata = pack_int4_graph_safe(q.reshape(-1)).reshape(
            logical_shape[:-1] + (k_dim // 2,)
        )
        scale_v = scale_v.reshape(logical_shape[:-1]).contiguous()
        scale_k = scale_k.reshape(logical_shape[:-2] + (k_dim,)).contiguous()
        return QuantizedState(
            qdata,
            scale_v,
            None,
            logical_shape,
            x.dtype,
            self.config,
            self.mode,
            scale_v=scale_v,
            scale_k=scale_k,
            objective_tensor=objective_tensor,
        )

    @torch.no_grad()
    def quantize_with_fixed_dual_scales(
        self,
        x: torch.Tensor,
        scale_v: torch.Tensor,
        scale_k: torch.Tensor,
        *,
        seed_rows: Optional[torch.Tensor] = None,
        validate_finite: bool = True,
        zero_point_v: Optional[torch.Tensor] = None,
    ) -> QuantizedState:
        """Quantize with immutable offline-calibrated FP32 DUAL scales.

        ``scale_v`` and ``scale_k`` may omit leading batch dimensions; they
        are broadcast to ``x[..., V]`` and ``x[..., K]`` respectively.  This
        function performs no scale initialization, optimization, gauge
        normalization, or scale writeback.  Stochastic rounding is stateless
        and keyed only by ``seed_rows`` (or the codec's dedicated seed).
        """
        if self.axis == "DUAL" and self.scheme == "asymmetric":
            return self._quantize_fixed_affine(x, scale_v, scale_k, zero_point_v, seed_rows, validate_finite)
        if self.axis != "DUAL":
            raise ValueError("fixed dual scales are only defined for DUAL")
        if x.ndim < 2:
            raise ValueError("DUAL codec expects layout [..., V, K]")
        if validate_finite:
            _validate_finite(x)
        if scale_v.dtype != torch.float32 or scale_k.dtype != torch.float32:
            raise ValueError("frozen DUAL scale_v/scale_k must be FP32")
        if scale_v.device != x.device or scale_k.device != x.device:
            raise ValueError("frozen DUAL scales must be on the input device")
        v_dim, k_dim = x.shape[-2:]
        if k_dim % 2:
            raise ValueError("DUAL packed INT4 requires an even K dimension")
        try:
            expanded_v = torch.broadcast_to(scale_v, x.shape[:-1])
            expanded_k = torch.broadcast_to(scale_k, x.shape[:-2] + (k_dim,))
        except RuntimeError as exc:
            raise ValueError(
                f"frozen scale shapes {tuple(scale_v.shape)}/{tuple(scale_k.shape)} "
                f"cannot broadcast to input {tuple(x.shape)}"
            ) from exc
        if validate_finite:
            if not torch.isfinite(expanded_v).all().item() or not torch.isfinite(expanded_k).all().item():
                raise ValueError("frozen DUAL scales must be finite")
            if not (expanded_v > 0).all().item() or not (expanded_k > 0).all().item():
                raise ValueError("frozen DUAL scales must be positive")
        logical_shape = tuple(x.shape)
        rows = x.float().reshape(-1, v_dim, k_dim)
        sv = expanded_v.float().reshape(-1, v_dim)
        sk = expanded_k.float().reshape(-1, k_dim)
        nrows = rows.shape[0]
        if seed_rows is None:
            base_seed = self.rounding_seed + self._quantize_call_index
            self._quantize_call_index += 1
            self._last_effective_rounding_seed = (
                base_seed if self.rounding == "stochastic" else None
            )
            seed_rows = torch.arange(nrows, device=x.device, dtype=torch.int64) + base_seed
        else:
            seed_rows = seed_rows.to(device=x.device, dtype=torch.int64).reshape(nrows)
        q = self._round_codes_stateless(
            rows / (sv.unsqueeze(-1) * sk.unsqueeze(-2)), seed_rows
        ).clamp(-8, 7).to(torch.int8)
        reconstruction = q.float() * sv.unsqueeze(-1) * sk.unsqueeze(-2)
        objective_tensor = (rows - reconstruction).square().mean(dim=(-2, -1))
        if validate_finite:
            self._last_quantize_objective = float(objective_tensor.mean().item())
        qdata = pack_int4_graph_safe(q.reshape(-1)).reshape(
            logical_shape[:-1] + (k_dim // 2,)
        )
        return QuantizedState(
            qdata=qdata,
            scale=expanded_v,
            zero_point=None,
            original_shape=logical_shape,
            original_dtype=x.dtype,
            config=self.config,
            mode=self.mode,
            scale_v=expanded_v,
            scale_k=expanded_k,
            objective_tensor=objective_tensor,
        )

    @torch.no_grad()
    def _quantize_fixed_affine(self, x, scale_v, scale_k, zero_point_v, seed_rows, validate):
        from .dual_axis_affine_int4 import quantize_fixed
        if zero_point_v is None:
            raise ValueError("affine DUAL requires offline INT8 zero_point_v")
        shape = tuple(x.shape)
        if x.ndim < 3:
            raise ValueError("affine DUAL expects [...,H,V,K]")
        h, v, k = shape[-3:]
        if k != 128:
            raise ValueError("grouped dual serving requires K128")
        rows = x.reshape(-1, h, v, k)
        if seed_rows is None:
            seed = self.rounding_seed + self._quantize_call_index
            self._quantize_call_index += 1
            self._last_effective_rounding_seed = seed if self.rounding == "stochastic" else None
            seed_rows = torch.arange(rows.shape[0], device=x.device, dtype=torch.int64)[:, None].expand(-1, h) + seed
        packed = quantize_fixed(rows, scale_v, scale_k, zero_point_v, rounding=self.rounding, seed_rows=seed_rows, validate=validate)
        if scale_v.ndim == 3:
            meta_shape = shape[:-1] + (scale_v.shape[-1],)
        else:
            meta_shape = shape[:-1]
        return QuantizedState(packed.reshape(shape[:-1] + (k // 2,)),
            scale_v.expand(meta_shape), zero_point_v.expand(meta_shape), shape,
            x.dtype, self.config, self.mode,
            scale_v=scale_v.expand(meta_shape), scale_k=scale_k.expand(shape[:-2] + (k,)),
            objective_tensor=torch.full((rows.shape[0], h), -1.0, device=x.device))

    @torch.no_grad()
    def _quantize_dual_axis(self, x: torch.Tensor) -> QuantizedState:
        """Quantize ``[..., V, K]`` with one joint separable scale field.

        The alternating loop minimizes the squared reconstruction error for
        fixed integer codes by solving positive least-squares updates for
        ``scale_v`` and ``scale_k``.  A mean-one gauge on ``scale_k`` removes
        the scale ambiguity after every update.  The final authority is one
        nibble-packed signed qdata tensor plus FP32 ``scale_v``/``scale_k``.
        """
        if x.ndim < 2:
            raise ValueError("DUAL codec expects layout [..., V, K]")
        v_dim, k_dim = x.shape[-2:]
        if v_dim == 0 or k_dim == 0:
            raise ValueError("DUAL V and K dimensions must be nonzero")
        if k_dim % 2:
            raise ValueError("DUAL packed INT4 requires an even K dimension")
        logical_shape = tuple(x.shape)
        rows = x.float().reshape(-1, v_dim, k_dim)
        eps = self.dual_axis_eps
        generator = self._next_generator(x.device)
        scale_v = rows.abs().amax(dim=-1).div(7.0)
        scale_v = torch.where(
            scale_v > eps, scale_v, torch.ones_like(scale_v)
        )
        scale_k = torch.ones(
            (rows.shape[0], k_dim), dtype=torch.float32, device=x.device
        )
        for _ in range(self.dual_axis_iterations):
            denom = scale_v.unsqueeze(-1) * scale_k.unsqueeze(-2)
            q = self._round_codes(rows / denom, generator).clamp(-8, 7)
            qf = q.float()

            weighted_v = qf * scale_k.unsqueeze(-2)
            denom_v = weighted_v.square().sum(dim=-1)
            numer_v = (rows * weighted_v).sum(dim=-1)
            scale_v = torch.where(
                denom_v > eps,
                numer_v / denom_v,
                torch.ones_like(denom_v),
            ).clamp_min(eps)

            weighted_k = qf * scale_v.unsqueeze(-1)
            denom_k = weighted_k.square().sum(dim=-2)
            numer_k = (rows * weighted_k).sum(dim=-2)
            scale_k = torch.where(
                denom_k > eps,
                numer_k / denom_k,
                torch.ones_like(denom_k),
            ).clamp_min(eps)

            gauge = scale_k.mean(dim=-1, keepdim=True).clamp_min(eps)
            scale_k = scale_k / gauge
            scale_v = scale_v * gauge

        denom = scale_v.unsqueeze(-1) * scale_k.unsqueeze(-2)
        q = self._round_codes(rows / denom, generator).clamp(-8, 7).to(torch.int8)
        reconstruction = q.float() * scale_v.unsqueeze(-1) * scale_k.unsqueeze(-2)
        self._last_quantize_objective = float(
            (rows - reconstruction).square().mean().item()
        )
        qdata = pack_int4(q.reshape(-1)).reshape(
            logical_shape[:-1] + (k_dim // 2,)
        )
        scale_v = scale_v.reshape(logical_shape[:-1]).contiguous()
        scale_k = scale_k.reshape(logical_shape[:-2] + (k_dim,)).contiguous()
        return QuantizedState(
            qdata,
            scale_v,
            None,
            logical_shape,
            x.dtype,
            self.config,
            self.mode,
            scale_v=scale_v,
            scale_k=scale_k,
        )

    def quantize(self, x: torch.Tensor) -> QuantizedState:
        if not isinstance(x, torch.Tensor):
            raise TypeError("quantize expects a torch.Tensor")
        _validate_finite(x)
        self._last_quantize_objective = None
        if self.axis == "DUAL":
            if self.scheme == "asymmetric":
                raise ValueError("calibrate affine parameters offline; online use quantize_with_fixed_dual_scales")
            return self._quantize_dual_axis(x)
        if self.bits == 0:
            return QuantizedState(
                x,
                torch.empty(0, dtype=torch.bfloat16, device=x.device),
                None,
                tuple(x.shape),
                x.dtype,
                self.config,
                self.mode,
            )
        rows, transformed_shape = _axis_last_view(x, self.axis)
        nrows, width = rows.shape
        generator = self._next_generator(x.device)
        groups = (width + self.group_size - 1) // self.group_size
        work = rows.float()
        scales = torch.ones(
            (nrows, groups), dtype=torch.float32, device=x.device
        )
        zero_points = (
            torch.zeros(
                (nrows, groups), dtype=torch.uint8, device=x.device
            )
            if self.scheme == "asymmetric"
            else None
        )
        q_dtype = torch.uint8 if self.scheme == "asymmetric" else torch.int8
        q = torch.zeros_like(work, dtype=q_dtype)
        for gi in range(groups):
            lo = gi * self.group_size
            hi = min((gi + 1) * self.group_size, width)
            block = work[:, lo:hi]
            if self.scheme == "symmetric":
                a = block.abs().amax(dim=-1)
                nonzero = a > 0
                denom = a / (127 if self.bits == 8 else 7)
                safe = torch.where(nonzero, denom, torch.ones_like(denom))
                scales[:, gi] = safe
                limit = 127 if self.bits == 8 else 7
                q[:, lo:hi] = self._round_codes(
                    block / safe[:, None], generator
                ).clamp(-limit, limit).to(torch.int8)
            else:
                xmin = block.amin(dim=-1)
                xmax = block.amax(dim=-1)
                xlo = torch.minimum(xmin, torch.zeros_like(xmin))
                xhi = torch.maximum(xmax, torch.zeros_like(xmax))
                nonzero = xhi > xlo
                denom = (xhi - xlo) / 15
                safe = torch.where(nonzero, denom, torch.ones_like(denom))
                zp = torch.where(
                    nonzero,
                    torch.round(-xlo / safe).clamp(0, 15),
                    torch.zeros_like(xlo),
                ).to(torch.uint8)
                scales[:, gi] = safe
                zero_points[:, gi] = zp
                q[:, lo:hi] = (
                    self._round_codes(block / safe[:, None], generator)
                    + zp[:, None]
                ).clamp(0, 15).to(torch.uint8)
        scale = scales.to(torch.bfloat16).reshape(
            _scale_shape(transformed_shape, groups)
        )
        zero_point = (
            zero_points.reshape(_scale_shape(transformed_shape, groups))
            if zero_points is not None
            else None
        )
        if self.bits == 8:
            qdata = q.reshape(transformed_shape)
        else:
            q_pack = q
            if width % 2:
                q_pack = torch.cat(
                    [
                        q,
                        torch.zeros(
                            (nrows, 1), dtype=q.dtype, device=q.device
                        ),
                    ],
                    dim=1,
                )
            packer = pack_uint4 if self.scheme == "asymmetric" else pack_int4
            qdata = packer(q_pack).reshape(
                transformed_shape[:-1] + ((width + 1) // 2,)
            )
        return QuantizedState(
            qdata,
            scale,
            zero_point,
            tuple(x.shape),
            x.dtype,
            self.config,
            self.mode,
        )

    def dequantize(
        self, state: QuantizedState, dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        if state.config != self.config:
            raise ValueError("QuantizedState config does not match this codec")
        if self.axis == "DUAL":
            if state.scale_v is None or state.scale_k is None:
                raise ValueError("DUAL state must contain scale_v and scale_k")
            logical_shape = state.original_shape
            v_dim, k_dim = logical_shape[-2:]
            nrows = 1
            for dim in logical_shape[:-2]:
                nrows *= dim
            q = _unpack_int4_rows(
                state.qdata,
                nrows * v_dim,
                k_dim,
                unsigned=False,
            ).float().reshape(nrows, v_dim, k_dim)
            groups = state.scale_v.numel() // (nrows * v_dim)
            scale_v = state.scale_v.reshape(nrows, v_dim, groups).float().repeat_interleave(k_dim//groups,-1)
            scale_k = state.scale_k.reshape(nrows, k_dim).float()
            if self.scheme == "asymmetric":
                if state.zero_point is None or state.zero_point.dtype != torch.int8:
                    raise ValueError("affine DUAL requires INT8 row zero-point")
                q = q - state.zero_point.reshape(nrows, v_dim, groups).float().repeat_interleave(k_dim//groups,-1)
            out = q * scale_v * scale_k.unsqueeze(-2)
            out = out.reshape(logical_shape)
            return out.to(dtype if dtype is not None else torch.float32)
        if self.bits == 0:
            out = state.qdata
            return out.to(dtype if dtype is not None else torch.float32)
        logical_shape = state.original_shape
        transformed_shape = (
            logical_shape[:-2] + (logical_shape[-1], logical_shape[-2])
            if self.axis == "V"
            else logical_shape
        )
        width = transformed_shape[-1]
        nrows = 1
        for dim in transformed_shape[:-1]:
            nrows *= dim
        if self.bits == 8:
            q = state.qdata.reshape(nrows, width).to(torch.float32)
        else:
            q = _unpack_int4_rows(
                state.qdata,
                nrows,
                width,
                unsigned=self.scheme == "asymmetric",
            ).float()
        groups = (width + self.group_size - 1) // self.group_size
        scales = state.scale.reshape(nrows, groups).float()
        zero_points = (
            state.zero_point.reshape(nrows, groups).float()
            if state.zero_point is not None
            else None
        )
        out = torch.empty(
            (nrows, width), dtype=torch.float32, device=state.qdata.device
        )
        for gi in range(groups):
            lo = gi * self.group_size
            hi = min((gi + 1) * self.group_size, width)
            codes = q[:, lo:hi]
            if zero_points is not None:
                codes = codes - zero_points[:, gi, None]
            out[:, lo:hi] = codes * scales[:, gi, None]
        out = out.reshape(transformed_shape)
        if self.axis == "V":
            out = out.movedim(-1, -2)
        return out.to(dtype if dtype is not None else torch.float32)

    def storage_bytes(self, state: QuantizedState) -> int:
        return self.storage_breakdown(state)["total_bytes"]

    def storage_breakdown(self, state: QuantizedState) -> dict:
        qdata_bytes = int(
            state.qdata.numel() * state.qdata.element_size()
        )
        if self.axis == "DUAL":
            if state.scale_v is None or state.scale_k is None:
                raise ValueError("DUAL state must contain scale_v and scale_k")
            scale_v_bytes = int(
                state.scale_v.numel() * state.scale_v.element_size()
            )
            scale_k_bytes = int(
                state.scale_k.numel() * state.scale_k.element_size()
            )
            scale_bytes = scale_v_bytes + scale_k_bytes
        else:
            scale_v_bytes = 0
            scale_k_bytes = 0
            scale_bytes = int(
                state.scale.numel() * state.scale.element_size()
            )
        zero_point_bytes = (
            int(state.zero_point.numel() * state.zero_point.element_size())
            if state.zero_point is not None
            else 0
        )
        total = qdata_bytes + scale_bytes + zero_point_bytes
        result = {
            "qdata_bytes": qdata_bytes,
            "scale_bytes": scale_bytes,
            "zero_point_bytes": zero_point_bytes,
            "total_bytes": total,
            "payload_bytes": total,
            "metadata_bytes": 0,
        }
        if self.axis == "DUAL":
            result.update({
                "scale_v_bytes": scale_v_bytes,
                "scale_k_bytes": scale_k_bytes,
            })
        return result


def scalar_reference_quantize(
    x: torch.Tensor,
    mode: str,
    group_size: Optional[int] = None,
    *,
    axis: Optional[str] = None,
    scheme: Optional[str] = None,
    config: Optional[QuantizerConfig] = None,
    rounding: str = "nearest",
    rounding_seed: int = 0,
) -> QuantizedState:
    """Independent scalar-loop oracle for codec cross-checking."""
    codec = ReplaySSMStateCodec(
        mode,
        group_size,
        axis=axis,
        scheme=scheme,
        config=config,
        rounding=rounding,
        rounding_seed=rounding_seed,
    )
    cfg = codec.config
    _validate_finite(x)
    if cfg.axis == "DUAL":
        return codec.quantize(x)
    if cfg.bits == 0:
        return codec.quantize(x)
    rows, transformed_shape = _axis_last_view(x, cfg.axis)
    nrows, width = rows.shape
    groups = (width + cfg.group_size - 1) // cfg.group_size
    scales = torch.ones(
        (nrows, groups), dtype=torch.bfloat16, device=x.device
    )
    zero_points = (
        torch.zeros((nrows, groups), dtype=torch.uint8, device=x.device)
        if cfg.scheme == "asymmetric"
        else None
    )
    q_dtype = torch.uint8 if cfg.scheme == "asymmetric" else torch.int8
    qi = torch.zeros((nrows, width), dtype=q_dtype, device=x.device)
    generator = codec._next_generator(x.device)
    for row in range(nrows):
        for gi in range(groups):
            lo = gi * cfg.group_size
            hi = min((gi + 1) * cfg.group_size, width)
            values = rows[row, lo:hi].float()
            if cfg.scheme == "symmetric":
                a = values.abs().max()
                limit = 127 if cfg.bits == 8 else 7
                scale = (
                    torch.ones((), dtype=torch.float32, device=x.device)
                    if a.item() == 0
                    else a / limit
                )
                scales[row, gi] = scale
                qi[row, lo:hi] = codec._round_codes(
                    values / scale, generator
                ).clamp(-limit, limit).to(torch.int8)
            else:
                zero = torch.zeros((), dtype=torch.float32, device=x.device)
                xlo = torch.minimum(values.min(), zero)
                xhi = torch.maximum(values.max(), zero)
                if xhi.item() == xlo.item():
                    scale = torch.ones(
                        (), dtype=torch.float32, device=x.device
                    )
                    zp = torch.zeros((), dtype=torch.uint8, device=x.device)
                else:
                    scale = (xhi - xlo) / 15.0
                    zp = torch.round(-xlo / scale).clamp(0, 15).to(
                        torch.uint8
                    )
                scales[row, gi] = scale
                zero_points[row, gi] = zp
                qi[row, lo:hi] = (
                    codec._round_codes(values / scale, generator) + zp
                ).clamp(0, 15).to(torch.uint8)
    if cfg.bits == 8:
        qdata = qi.reshape(transformed_shape)
    else:
        qi_pack = qi
        if width % 2:
            qi_pack = torch.cat(
                [
                    qi,
                    torch.zeros(
                        (nrows, 1), dtype=qi.dtype, device=qi.device
                    ),
                ],
                dim=1,
            )
        packer = pack_uint4 if cfg.scheme == "asymmetric" else pack_int4
        qdata = packer(qi_pack).reshape(
            transformed_shape[:-1] + ((width + 1) // 2,)
        )
    return QuantizedState(
        qdata,
        scales.reshape(_scale_shape(transformed_shape, groups)),
        (
            zero_points.reshape(_scale_shape(transformed_shape, groups))
            if zero_points is not None
            else None
        ),
        tuple(x.shape),
        x.dtype,
        cfg,
        codec.mode,
    )
