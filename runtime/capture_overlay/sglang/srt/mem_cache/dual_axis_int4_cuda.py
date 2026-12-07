"""Lazy loader for the masked Dual-Axis INT4 CUDA writeback kernel."""

from __future__ import annotations

import os
import re
import hashlib
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def load_dual_axis_int4_cuda():
    source_dir = Path(__file__).resolve().parent / "csrc"
    # A fixed extension name shares Torch's build directory across worktrees
    # and GPUs. A stale lock or an object built from another checkout can
    # block a fresh CUDA context before the first kernel launch. Keep the
    # historical name by default, but allow each experiment to isolate both
    # its module name and build directory.
    tag = os.environ.get("REPLAYSSM_CUDA_EXTENSION_TAG", "default")
    safe_tag = re.sub(r"[^A-Za-z0-9_]+", "_", tag).strip("_") or "default"
    if safe_tag == "default":
        extension_name = "replayssm_dual_axis_int4_cuda_v7_affine_isolated"
    else:
        digest = hashlib.sha256(safe_tag.encode("utf-8")).hexdigest()[:12]
        extension_name = f"replayssm_dual_axis_int4_cuda_{digest}"
    source_hash = hashlib.sha256(b"".join(
        (source_dir / name).read_bytes() for name in
        ("dual_axis_int4_writeback.cpp", "dual_axis_int4_writeback.cu"))).hexdigest()[:12]
    extension_name += "_" + source_hash
    cache_dir = os.environ.get("REPLAYSSM_CUDA_EXTENSION_CACHE")
    if cache_dir:
        os.environ.setdefault("TORCH_EXTENSIONS_DIR", cache_dir)
    return load(
        name=extension_name,
        sources=[
            str(source_dir / "dual_axis_int4_writeback.cpp"),
            str(source_dir / "dual_axis_int4_writeback.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-lineinfo"],
        verbose=os.environ.get("REPLAYSSM_CUDA_BUILD_VERBOSE", "0") == "1",
    )


def masked_dual_axis_writeback(
    *,
    rows: torch.Tensor,
    slots: torch.Tensor,
    flush_mask: torch.Tensor,
    force_mask: torch.Tensor,
    qdata: torch.Tensor,
    scale_v: torch.Tensor,
    scale_k: torch.Tensor,
    graph_event_counter: torch.Tensor,
    graph_event_count: torch.Tensor,
    graph_writeback_count: torch.Tensor,
    graph_last_reason: torch.Tensor,
    graph_last_event_id: torch.Tensor,
    graph_last_effective_seed: torch.Tensor,
    graph_last_objective: torch.Tensor,
    layer: int,
    rounding: str,
    rounding_seed: int,
    write_qdata: bool = True,
    track_objective: bool = False,
    zero_point_v: torch.Tensor | None = None,
    pack_rows_fp32: torch.Tensor | None = None,
) -> None:
    if rows.ndim != 4 or not rows.is_contiguous():
        raise ValueError("writeback requires contiguous [B,H,V,K]")
    if write_qdata and rows.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("quantization requires FP32 or explicit legacy BF16 input")
    if rounding not in ("nearest", "stochastic"):
        raise ValueError(f"unsupported rounding mode {rounding!r}")
    if pack_rows_fp32 is not None:
        if (zero_point_v is None or not write_qdata or not pack_rows_fp32.is_contiguous()
            or pack_rows_fp32.dtype != torch.float32 or pack_rows_fp32.device != rows.device
            or pack_rows_fp32.shape != rows.shape):
            raise ValueError("FP32 pack override requires the grouped affine path")
    if zero_point_v is not None and write_qdata:
        if track_objective:
            raise ValueError("affine production writeback does not compute online MSE")
        from sglang.srt.mem_cache.dual_axis_affine_int4_triton import masked_affine_pack
        pack_rows = rows if pack_rows_fp32 is None else pack_rows_fp32
        masked_affine_pack(rows=pack_rows, slots=slots, flush_mask=flush_mask,
            qdata=qdata, scale_v=scale_v, scale_k=scale_k, zero_point_v=zero_point_v,
            event_counter=graph_event_counter, layer=layer, rounding=rounding,
            seed=rounding_seed)
        write_qdata = False
    # The C++ finalizer needs legacy-shaped metadata but does not read it when write_qdata=False.
    # Grouped pack was already issued above on the same CUDA stream.
    if scale_v.ndim == 3:
        if write_qdata:
            raise ValueError("grouped writeback must use affine pack")
        scale_v = scale_v[...,0].contiguous()
    # The existing finalizer executes after every pack CTA on this stream.
    # It must remain separate: it advances the seed consumed by all CTAs.
    load_dual_axis_int4_cuda().masked_dual_axis_writeback(
        rows,
        slots,
        flush_mask,
        force_mask,
        qdata,
        scale_v,
        scale_k,
        graph_event_counter,
        graph_event_count,
        graph_writeback_count,
        graph_last_reason,
        graph_last_event_id,
        graph_last_effective_seed,
        graph_last_objective,
        int(layer),
        rounding == "stochastic",
        int(rounding_seed),
        bool(write_qdata),
        bool(track_objective),
    )

