import ast
import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def codecs(monkeypatch):
    folder = ROOT / 'vendor/sglang/python/sglang/srt/layers/attention/fla'
    package = types.ModuleType('release_public_fla')
    package.__path__ = [str(folder)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    modules = []
    for filename in ('replayssm_state_codec', 'dual_axis_affine_int4'):
        name = package.__name__ + '.' + filename
        spec = importlib.util.spec_from_file_location(name, folder / (filename + '.py'))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


def test_default_fixed_reconstruction_preserves_fp32(codecs):
    _, affine = codecs
    v = torch.tensor([[.1234567]], dtype=torch.float32)
    k = torch.ones(1, 2)
    q = torch.tensor([[[[3, -5]]]], dtype=torch.int8)
    packed = affine.pack_signed(q)
    actual = affine.dequantize_fixed(packed, v, k, torch.zeros_like(v, dtype=torch.int8))
    expected = (q.float() * v[None, :, :, None]) * k[None, :, None, :]
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, actual.bfloat16().float())


@pytest.mark.parametrize('scheme', ['symmetric', 'asymmetric'])
def test_custom_dual_constructor_and_default_reconstruction(codecs, scheme):
    codec, _ = codecs
    custom = codec.ReplaySSMStateCodec('int4', axis='DUAL', group_size=32, scheme=scheme)
    assert custom.config.scale_dtype == torch.float32
    assert custom.config.zero_point_dtype == (torch.int8 if scheme == 'asymmetric' else None)
    v, k = torch.tensor([[.1234567]]), torch.ones(1, 128)
    x = torch.tensor([.37, -.61], dtype=torch.bfloat16).repeat(64).reshape(1, 1, 1, 128)
    kw = dict(zero_point_v=torch.zeros_like(v, dtype=torch.int8)) if scheme == 'asymmetric' else {}
    state = custom.quantize_with_fixed_dual_scales(x, v, k, **kw)
    assert state.original_dtype == torch.bfloat16
    actual = custom.dequantize(state)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, custom.dequantize(state, dtype=torch.float32))
    assert not torch.equal(actual, actual.bfloat16().float())
    assert custom.dequantize(state, dtype=torch.bfloat16).dtype == torch.bfloat16


@pytest.mark.parametrize('function', ['pack_int4', 'pack_uint4'])
@pytest.mark.parametrize('value', [65536, -65536, 2**63-1, -(2**63)])
def test_pack_checks_original_integer_range_before_narrowing(codecs, function, value):
    codec, _ = codecs
    with pytest.raises(ValueError):
        getattr(codec, function)(torch.tensor([value, 0], dtype=torch.int64))


def test_pack_boundaries_odd_lengths_and_signed_float_rejection(codecs):
    codec, _ = codecs
    assert codec.unpack_int4(codec.pack_int4(torch.tensor([-8, 7, 0])), 3).tolist() == [-8, 7, 0]
    assert codec.unpack_uint4(codec.pack_uint4(torch.tensor([0, 15, 1])), 3).tolist() == [0, 15, 1]
    with pytest.raises(TypeError):
        codec.pack_int4(torch.tensor([1., 0.]))


def test_custom_affine_dual_actual_g32_scale_layout(codecs):
    codec, _ = codecs
    custom = codec.ReplaySSMStateCodec('int4', axis='DUAL', group_size=32, scheme='asymmetric')
    v = torch.tensor([[[.1, .2, .3, .4]]], dtype=torch.float32)
    k = torch.ones(1, 128)
    x = 3 * v.repeat_interleave(32, -1).unsqueeze(0)
    state = custom.quantize_with_fixed_dual_scales(x, v, k, zero_point_v=torch.zeros_like(v, dtype=torch.int8))
    actual = custom.dequantize(state)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, x)


def test_symmetric_and_affine_dual_share_signed_s4_contract(codecs):
    codec, _ = codecs
    legacy = codec.ReplaySSMStateCodec('int4-dual-axis-sym')
    affine = codec.ReplaySSMStateCodec('int4-dual-axis-asym')
    x = torch.full((1, 1, 1, 128), -8.)
    v, k = torch.ones(1, 1), torch.ones(1, 128)
    old = legacy.quantize_with_fixed_dual_scales(x, v, k)
    current = affine.quantize_with_fixed_dual_scales(x, v, k, zero_point_v=torch.zeros(1, 1, dtype=torch.int8))
    assert codec.unpack_int4(old.qdata, 128).tolist() == [-8] * 128
    assert codec.unpack_int4(current.qdata, 128).tolist() == [-8] * 128
    assert legacy.config.as_dict()['qmin'] == -8
    assert legacy.config.as_dict()['signed_s4_gpu_compatible']
    legacy.config.require_signed_s4_writeback()
    with pytest.raises(ValueError, match='packed DUAL'):
        codec.ReplaySSMStateCodec('int4').config.require_signed_s4_writeback()
    affine.config.require_signed_s4_writeback()
    for prefix in ('vendor/sglang/python', 'runtime/capture_overlay'):
        path = ROOT / prefix / 'sglang/srt/mem_cache/packed_gdn_state_kg64.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        init = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        guard = next(n for n in init.body if isinstance(n, ast.If)
                     and 'require_signed_s4_writeback' in ast.unparse(n))
        namespace = dict(cfg=legacy.config, self=types.SimpleNamespace(device=torch.device('cuda')))
        exec(compile(ast.Module(body=[guard], type_ignores=[]), str(path), 'exec'), namespace)
