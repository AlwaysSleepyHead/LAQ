import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from test_public_codec_contract import codecs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=['vendor', 'overlay'])
def pool(request, codecs, monkeypatch, tmp_path):
    codec, affine = codecs
    monkeypatch.setitem(sys.modules, 'sglang.srt.layers.attention.fla.replayssm_state_codec', codec)
    monkeypatch.setitem(sys.modules, 'sglang.srt.layers.attention.fla.dual_axis_affine_int4', affine)
    folder = (ROOT/'vendor/sglang/python' if request.param == 'vendor' else ROOT/'runtime/capture_overlay')
    path = folder/'sglang/srt/mem_cache/packed_gdn_state_kg64.py'
    spec = importlib.util.spec_from_file_location('test_pool_'+request.param, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Deliberately use nonadjacent group membership. Adjacent nibbles may have
    # different zero codes; the second layer is g128 in a globally g32 file.
    mapping = torch.stack([torch.arange(128).remainder(4), torch.zeros(128, dtype=torch.long)]).int()[:, None, :]
    v = torch.ones(2, 1, 2, 4)
    v[1, ..., 1:] = 3
    z = torch.tensor([[[[1, -2, 3, -4], [2, -1, 4, -3]]], [[[2, 5, 6, 7], [-2, 5, 6, 7]]]], dtype=torch.int8)
    artifact = dict(scale_v=v, scale_k=torch.ones(2, 1, 128), zero_point_v=z,
                    group_size=32, layer_group_sizes=[32, 128], symmetric=False,
                    key_group_map=mapping, contract=affine.CONTRACT)
    target = tmp_path/'scales.pt'
    torch.save(artifact, target)
    monkeypatch.setenv('REPLAYSSM_DUAL_SCALE_PATH', str(target))
    monkeypatch.delenv('REPLAYSSM_GROUPED_SYMMETRIC', raising=False)
    monkeypatch.delenv('REPLAYSSM_DUAL_SCALE_LAYER_OFFSET', raising=False)
    return mod.PackedGDNState(num_layers=2, num_slots=3, num_value_heads=1,
        value_dim=2, key_dim=128, device='cpu', mode='int4-dual-axis-asym',
        rounding='stochastic', rounding_seed=42)


def read(pool, layer, slots):
    return pool.load_rows(layer, torch.tensor(slots))


def test_affine_zero_initialization_and_clear_use_actual_groups_and_maps(pool):
    for layer in range(2):
        assert torch.count_nonzero(read(pool, layer, [0, 1, 2])) == 0
    pool.qdata[:, 1].fill_(17)
    untouched = pool.qdata[:, 1].clone()
    pool.qdata[:, 0].fill_(255)
    pool.clear_slots(torch.tensor([0]))
    for layer in range(2):
        assert torch.count_nonzero(read(pool, layer, [0])) == 0
    assert torch.equal(pool.qdata[:, 1], untouched)


@pytest.mark.parametrize('layer', [0, 1])
def test_fallback_layout_and_padding_cannot_undo_slot_zero(pool, layer):
    rows = torch.stack([torch.ones(1, 2, 128), torch.zeros(1, 2, 128)])
    pool.commit_checkpoint_rows_graph_combined(layer, torch.tensor([0, -1]), rows,
        torch.tensor([True, False]), torch.tensor([False, False]))
    assert torch.equal(read(pool, layer, [0]), torch.ones(1, 1, 2, 128))
    assert pool.graph_event_counter.item() == 1
    assert pool.graph_event_count.item() == 1
    assert pool.graph_last_effective_seed[layer, 0].item() == 42 + layer * pool.num_slots
    assert torch.count_nonzero(read(pool, layer, [1, 2])) == 0


def test_invalid_slots_even_with_true_masks_never_own_a_destination(pool):
    before = pool.qdata.clone()
    pool.commit_checkpoint_rows_graph_combined(0, torch.tensor([-1, 3]), torch.ones(2, 1, 2, 128),
        torch.tensor([True, True]), torch.tensor([True, True]))
    assert torch.equal(before, pool.qdata)
    assert pool.graph_event_count.item() == 0
    assert pool.graph_event_counter.item() == 1


def test_already_written_is_telemetry_only_with_one_combined_event(pool, monkeypatch):
    before = pool.qdata.clone()
    def forbidden(*args, **kwargs):
        raise AssertionError('metadata-only operation must not quantize')
    monkeypatch.setattr(pool.codec, 'quantize_with_fixed_dual_scales', forbidden)
    # Dummy row need not match slot count; the device writer already wrote it.
    pool.commit_checkpoint_rows_graph_combined(0, torch.tensor([0, 1, -1]), torch.empty(1, 1, 2, 128),
        torch.tensor([True, True, True]), torch.tensor([False, True, True]), qdata_already_written=True)
    assert torch.equal(before, pool.qdata)
    assert pool.graph_event_counter.item() == 1
    assert pool.graph_event_count.item() == pool.graph_writeback_count.item() == 2
    assert pool.graph_last_reason[0].tolist() == [1, 2, 0]
    assert pool.graph_last_event_id[0].tolist() == [0, 0, -1]
    assert pool.graph_last_effective_seed[0].tolist() == [42, 43, -1]
    assert pool.graph_last_objective[0, :2].tolist() == [-1., -1.]


def test_natural_force_overlap_quantizes_once_and_next_event_matches_seed(pool, monkeypatch):
    original = pool.codec.quantize_with_fixed_dual_scales
    calls = []
    def record(*args, **kwargs):
        calls.append(kwargs['seed_rows'].clone())
        return original(*args, **kwargs)
    monkeypatch.setattr(pool.codec, 'quantize_with_fixed_dual_scales', record)
    rows = torch.ones(2, 1, 2, 128)
    pool.commit_checkpoint_rows_graph_combined(0, torch.tensor([0, 1]), rows,
        torch.tensor([True, True]), torch.tensor([False, True]))
    pool.commit_checkpoint_rows_graph_combined(0, torch.tensor([0, 1]), rows,
        torch.tensor([False, True]), torch.tensor([False, False]))
    assert len(calls) == 2
    assert calls[0].tolist() == [42, 43]
    assert calls[1].tolist() == [43, 44]
    assert pool.graph_event_counter.item() == 2
    assert pool.graph_event_count.item() == 3
    assert pool.graph_last_reason[0].tolist() == [1, 1, 0]


def test_all_false_mask_has_single_cuda_compatible_event_tick(pool):
    before = pool.qdata.clone()
    pool.commit_checkpoint_rows_graph_combined(0, torch.tensor([0, -1]), torch.ones(2, 1, 2, 128),
        torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool))
    assert torch.equal(before, pool.qdata)
    assert pool.graph_event_counter.item() == 1
    assert pool.graph_event_count.item() == 0
    assert (pool.graph_last_event_id == -1).all()


def test_resident_storage_counts_maps_copies_and_deduplicates_views(pool):
    inventory = pool.tensor_storage_inventory()
    names = [name for item in inventory for name in item['aliases']]
    assert 'replay_key_group_maps[0]' in names
    assert '_layer_scale_v[1]' in names
    assert 'graph_event_counter' in names
    expected = sum(item['bytes'] for item in inventory)
    assert pool.storage_bytes() == expected
    pool.test_alias = pool.scale_v.view(-1)
    assert pool.storage_bytes() == expected
    pool.test_copy = pool.scale_v.clone()
    assert pool.storage_bytes() == expected + pool.scale_v.untyped_storage().nbytes()
    audit = pool.allocation_audit()
    assert audit['total_storage_bytes'] == pool.storage_bytes()
    assert 'external workspaces' in audit['storage_scope']
