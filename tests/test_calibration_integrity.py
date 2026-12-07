import numpy as np
import pytest
from pathlib import Path

from replayssm_b1 import calibration
from replayssm_b1.cli import main


def data_fixture(values=2):
    x = np.random.default_rng(47).uniform(-1, 1, (6, 32, values, 128)).astype(np.float32)
    return dict(x=x, doc=np.array(['doc'] * 6),
                stage=np.array(['early', 'middle', 'late'] * 2),
                branch=np.repeat([0, 1], 3), state_objective=True)


def test_in_range_roundtrip_noise_never_counts_as_clipping():
    data = data_fixture()
    v = np.full((32, 2, 4), .3, np.float32)
    k = np.ones((32, 128), np.float32)
    step = np.repeat(v, 32, -1) * k[:, None, :]
    z = data['x'] / step
    assert np.max(np.abs(z)) < 3.334
    assert np.any(data['x'] != z * step)  # The original false-positive condition.
    priority, losses, frequency = calibration.stable_columns(data['x'], v, k, data['doc'])
    assert not priority.any() and not losses.any() and not frequency.any()
    assert calibration.score(data, (v, k))['clipping'] == 0
    _, params = calibration.fit(data, v, k)
    assert params['eligible_columns'] == 0
    assert not np.asarray(params['b']).any()


def test_code_boundaries_are_in_range_and_true_overflow_is_counted():
    x = np.array([-10., -8., 0., 7., 9.], dtype=np.float32)
    mask, loss = calibration.clipping_error(x, x.copy(), np.ones_like(x))
    np.testing.assert_array_equal(mask, [True, False, False, False, True])
    np.testing.assert_array_equal(loss, [4., 0., 0., 0., 4.])


@pytest.mark.parametrize('damage', ['single_branch', 'missing_stage', 'missing_stage_in_one_branch'])
def test_scoring_rejects_the_same_incomplete_protocol_as_fitting(damage):
    data = data_fixture()
    if damage == 'single_branch':
        data['branch'][:] = 0
    elif damage == 'missing_stage':
        data['stage'][:] = 'early'
    else:
        data['stage'][5] = 'middle'
    v, k = np.ones((32, 2, 4), np.float32), np.ones((32, 128), np.float32)
    for call in (lambda: calibration.fit(data, v, k),
                 lambda: calibration.score(data, (v, k))):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize('damage', ['single_branch', 'missing_stage'])
def test_cli_evaluate_rejects_invalid_data_without_writing_report(tmp_path, damage):
    root = Path(__file__).resolve().parents[1]
    data = data_fixture(128)
    if damage == 'single_branch':
        data['branch'][:] = 0
    else:
        data['stage'][:] = 'early'
    folder = tmp_path / 'data' / 'layer02'
    folder.mkdir(parents=True)
    np.savez(folder / 'heldout.npz', **{k: data[k] for k in ('x', 'doc', 'stage', 'branch')})
    report = tmp_path / 'report.json'
    with pytest.raises(ValueError):
        main(['evaluate', '--scales', str(root / 'checkpoints/parent96.npz'),
              '--data', str(tmp_path / 'data'), '--split', 'heldout', '--output', str(report)])
    assert not report.exists()
