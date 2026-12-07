import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
import os

import numpy as np
import pytest
import torch

from replayssm_b1 import calibration
from test_calibration_integrity import data_fixture

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = ['vendor/sglang/python', 'runtime/capture_overlay']


@pytest.mark.parametrize('prefix', PREFIXES)
def test_fp32_writeback_and_statistics_do_not_downcast(prefix, monkeypatch):
    path = ROOT / prefix / 'sglang/srt/mem_cache/dual_axis_int4_cuda.py'
    spec = importlib.util.spec_from_file_location('isolated_writeback', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls, packs = [], []
    monkeypatch.setattr(module, 'load_dual_axis_int4_cuda', lambda: SimpleNamespace(
        masked_dual_axis_writeback=lambda *args: calls.append(args)))
    fake = SimpleNamespace(masked_affine_pack=lambda **kw: packs.append(kw))
    monkeypatch.setitem(sys.modules, 'sglang.srt.mem_cache.dual_axis_affine_int4_triton', fake)
    rows = torch.randn(1, 1, 2, 128, dtype=torch.float32)
    integer = torch.zeros(1, dtype=torch.int64)
    flags = torch.ones(1, dtype=torch.bool)
    args = dict(rows=rows, slots=integer, flush_mask=flags, force_mask=flags,
                qdata=torch.zeros(4, 1, 2, 64, dtype=torch.uint8),
                scale_v=torch.ones(1, 2), scale_k=torch.ones(1, 128),
                graph_event_counter=integer, graph_event_count=integer,
                graph_writeback_count=integer, graph_last_reason=integer,
                graph_last_event_id=integer, graph_last_effective_seed=integer,
                graph_last_objective=torch.zeros(1), layer=0,
                rounding='stochastic', rounding_seed=42)
    module.masked_dual_axis_writeback(**args)
    assert calls[-1][0] is rows and calls[-1][-2] is True
    # ABI placeholder may have one row even when finalizing multiple requests.
    module.masked_dual_axis_writeback(**dict(args, slots=torch.zeros(3, dtype=torch.int64)), write_qdata=False)
    assert calls[-1][0] is rows and calls[-1][-2] is False and not packs
    module.masked_dual_axis_writeback(**dict(args, scale_v=torch.ones(1, 2, 4)),
                                    zero_point_v=torch.zeros(1, 2, 4, dtype=torch.int8))
    assert packs[-1]['rows'] is rows  # No BF16 staging before Triton packing.
    assert calls[-1][0] is rows and calls[-1][-2] is False


@pytest.mark.parametrize('prefix', PREFIXES)
def test_fp32_cuda_fast_path_condition_is_reachable(prefix):
    path = ROOT / prefix / 'sglang/srt/mem_cache/packed_gdn_state_kg64.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == 'commit_checkpoint_rows')
    condition = next(n.test for n in method.body if isinstance(n, ast.If)
                     and 'rows.is_cuda' in ast.unparse(n.test))
    rows = SimpleNamespace(dtype=torch.float32, is_cuda=True, is_contiguous=lambda: True)
    owner = SimpleNamespace(codec=SimpleNamespace(config=SimpleNamespace(axis='DUAL')),
                            fused_dual_axis_writeback=True)
    assert eval(compile(ast.Expression(condition), '<fast-path-condition>', 'eval'),
                dict(torch=torch, self=owner, rows=rows))


@pytest.mark.parametrize('prefix', PREFIXES)
def test_actual_affine_wrapper_accepts_fp32_without_conversion(prefix):
    path = ROOT / prefix / 'sglang/srt/mem_cache/dual_axis_affine_int4_triton.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'masked_affine_pack')
    calls = []
    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: calls.append((grid, args, kwargs))
    namespace = dict(torch=torch, os=os, affine_pack_kernel=Kernel(),
                     triton=SimpleNamespace(cdiv=lambda a, b: (a+b-1)//b))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    rows = torch.randn(1, 1, 2, 128, dtype=torch.float32)
    namespace['masked_affine_pack'](
        rows=rows, slots=torch.zeros(1, dtype=torch.int64), flush_mask=torch.ones(1, dtype=torch.bool),
        qdata=torch.zeros(4, 1, 2, 64, dtype=torch.uint8), scale_v=torch.ones(1, 2, 4),
        scale_k=torch.ones(1, 128), zero_point_v=torch.zeros(1, 2, 4, dtype=torch.int8),
        event_counter=torch.zeros(1, dtype=torch.int64), layer=0, rounding='stochastic', seed=42)
    assert calls[0][1][0] is rows


def test_score_eta_matches_balanced_objective_for_mean_and_late():
    data = data_fixture()
    data['x'][data['branch'] == 1] *= 8
    v, k = np.full((32, 2, 4), .11, np.float32), np.ones((32, 128), np.float32)
    loss = calibration.per_sample(data, v, k)
    for eta in (0., .2, .8, 1.):
        report = calibration.score(data, (v, k), eta=eta)
        assert report['eta'] == eta
        assert report['mean'] == float(calibration.document_losses(data, loss, eta).mean())
        late = data['stage'] == 'late'
        subset = {name: data[name][late] for name in ('doc', 'stage', 'branch')}
        assert report['late'] == float(calibration.document_losses(subset, loss[late], eta).mean())
    assert calibration.score(data, (v, k), eta=0)['mean'] != calibration.score(data, (v, k), eta=1)['mean']
    with pytest.raises(ValueError):
        calibration.score(data, (v, k), eta=float('nan'))
