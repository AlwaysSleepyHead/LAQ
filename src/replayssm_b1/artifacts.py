"""Safe numeric scale archives, with a controlled export to the native runtime."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

LAYERS = tuple(i for i in range(32) if i % 4 != 3)
TARGET = (2, 4, 5, 6, 14, 17, 21)
ARRAY_KEYS = ('scale_v', 'scale_k', 'zero_point_v', 'key_group_map',
              'decoder_layer_ids', 'layer_group_sizes')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(arrays):
    shapes = {'scale_v': (24, 32, 128, 4), 'scale_k': (24, 32, 128),
              'zero_point_v': (24, 32, 128, 4), 'key_group_map': (24, 32, 128),
              'decoder_layer_ids': (24,), 'layer_group_sizes': (24,)}
    for key, shape in shapes.items():
        if key not in arrays or arrays[key].shape != shape:
            raise ValueError(f"Invalid {key}; expected {shape}")
    if tuple(arrays['decoder_layer_ids']) != LAYERS:
        raise ValueError("This release is specifically the Qwen3.5-9B layer contract")
    groups = [32 if layer in TARGET else 128 for layer in LAYERS]
    if arrays['layer_group_sizes'].tolist() != groups:
        raise ValueError("Seven-layer g32 / seventeen-layer g128 contract violated")
    for key in ('scale_v', 'scale_k'):
        value = arrays[key]
        if value.dtype != np.float32 or not np.isfinite(value).all() or not (value > 0).all():
            raise ValueError(f"{key} must be finite positive FP32")
    if arrays['zero_point_v'].dtype != np.int8 or np.any(arrays['zero_point_v']):
        raise ValueError("Symmetric signed INT4 requires zero int8 zero-points")
    if arrays['key_group_map'].dtype != np.int32:
        raise ValueError("Key group map must be int32")
    expected = np.broadcast_to(np.arange(128, dtype=np.int32) // 32, (24, 32, 128))
    if not np.array_equal(arrays['key_group_map'], expected):
        raise ValueError("B1 contiguous release must not reorder Key columns")


def load_scales(path):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(ARRAY_KEYS):
            raise ValueError("Unexpected scale archive members")
        arrays = {key: archive[key].copy() for key in ARRAY_KEYS}
    validate(arrays)
    return arrays


def save_scales(path, arrays):
    validate(arrays)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **{key: arrays[key] for key in ARRAY_KEYS})


def export_native(source, destination):
    """Tensor values preserved exactly; private metadata intentionally omitted.

    A new .pt container has a different file SHA from the historical file.
    Numerical-array hashes are the relevant identity check after conversion.
    """
    import torch
    arrays = load_scales(source)
    artifact = {key: torch.from_numpy(arrays[key]) for key in
                ('scale_v', 'scale_k', 'zero_point_v', 'key_group_map')}
    artifact.update(contract='dual_axis_affine_s4_row_zp_v1', group_size=32,
                    symmetric=True, decoder_layer_ids=list(LAYERS),
                    layer_group_sizes=arrays['layer_group_sizes'].tolist(),
                    codec_contract='original', value_hadamard_decoder_layers=[],
                    manifest={'qmin': -8, 'qmax': 7, 'symmetric': True,
                              'public_scale_archive_sha256': sha256(source)})
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as stream:
        torch.save(artifact, stream)
    return artifact


def array_hashes(arrays):
    return {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            for key, value in arrays.items()}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
