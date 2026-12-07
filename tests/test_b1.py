import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from replayssm_b1 import calibration
from replayssm_b1.artifacts import (LAYERS, TARGET, export_native, load_scales)
from replayssm_b1.codec import (bf16, dequantize_reference, moments, pack_int4,
                               quantize_reference, unpack_int4)
from replayssm_b1.strict_extract import extract
from replayssm_b1.readout_parent import readout

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    rng = np.random.default_rng(910001)
    x = rng.normal(size=(12,32,3,128)).astype(np.float32)
    x[...,37] *= 5
    x[...,94] *= 7
    v = np.full((32,3,4), .3, np.float32)
    k = np.ones((32,128), np.float32)
    data = dict(x=x, doc=np.repeat(['math','text'],6),
                stage=np.tile(np.repeat(['early','middle','late'],2),2),
                branch=np.tile([0,1],6), state_objective=True)
    return data,v,k


def test_archived_moments_and_objective_parity(monkeypatch):
    """Historical arithmetic is retained explicitly; corrected search may differ."""
    spec = importlib.util.spec_from_file_location('historical_fit',ROOT/'tests/reference/historical_fit.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    data,v,k = fixture()
    from functools import partial
    from replayssm_b1.codec import moments as current_moments
    monkeypatch.setattr(calibration, "moments", partial(current_moments, readback="bf16"))
    for before, after in zip(old.moments(data['x'],v,k), calibration.moments(data['x'],v,k)):
        np.testing.assert_array_equal(before, after)
    a = np.full((32,4), .02, np.float32)
    b = np.zeros((32,128), np.float32)
    np.testing.assert_array_equal(old.objective(data,v,k,a,b,'mean'),
                                  calibration.objective(data,v,k,a,b))


def test_actual_scale_archives_and_unchanged_layers(tmp_path):
    parent = load_scales(ROOT/'checkpoints/parent96.npz')
    final = load_scales(ROOT/'checkpoints/b1_98.npz')
    changed = []
    for index,layer in enumerate(LAYERS):
        different = any(not np.array_equal(parent[key][index],final[key][index])
                        for key in ('scale_v','scale_k'))
        if different: changed.append(layer)
    assert changed == list(TARGET)
    native = export_native(ROOT/'checkpoints/b1_98.npz',tmp_path/'native.pt')
    loaded = torch.load(tmp_path/'native.pt',map_location='cpu',weights_only=True)
    for key in ('scale_v','scale_k','zero_point_v','key_group_map'):
        np.testing.assert_array_equal(loaded[key].numpy(),final[key])
        assert torch.equal(loaded[key],native[key])


def test_signed_pack_all_codes_and_no_sign_aliasing():
    codes = np.arange(-8,8,dtype=np.int8)
    packed = pack_int4(codes)
    assert packed.tolist() == [0x98,0xba,0xdc,0xfe,0x10,0x32,0x54,0x76]
    np.testing.assert_array_equal(unpack_int4(packed),codes)
    with pytest.raises(ValueError): pack_int4(np.array([8,0],dtype=np.int8))


def test_sr_unbiased_in_range_and_clipping_bias():
    # Exactly enumerate a small uniform lattice where all probabilities align.
    v = np.ones((1,1,1),np.float32)
    k = np.ones((1,2),np.float32)
    x = np.array([[[2.25,-2.25]]],np.float32)
    u = np.broadcast_to(np.arange(4,dtype=np.float32)[:,None,None,None]/4,(4,1,1,2))
    q = quantize_reference(np.broadcast_to(x,u.shape),v,k,u,2)
    np.testing.assert_array_equal(q.mean(axis=0),x)
    clipped = np.array([[[9.,-10.]]],np.float32)
    mu,var,_,_ = moments(clipped,v,k,2)
    np.testing.assert_array_equal(mu,[[[-2.,2.]]])
    np.testing.assert_array_equal(var,np.zeros_like(clipped))


def test_bf16_rounding_matches_torch_and_no_input_staging():
    rng = np.random.default_rng(16)
    values = rng.normal(size=10000).astype(np.float32)
    np.testing.assert_array_equal(bf16(values),torch.from_numpy(values).bfloat16().float().numpy())
    v = np.ones((1,1,1),np.float32)
    k = np.ones((1,2),np.float32)
    x = np.array([[[2.0001,2.0001]]],np.float32)
    exact_mu,exact_var,_,_ = moments(x,v,k,2)
    staged_mu,staged_var,_,_ = moments(bf16(x),v,k,2)
    assert (exact_var > 0).all() and not staged_var.any()
    assert np.max(np.abs(exact_mu)) < 2e-7
    assert not np.array_equal(exact_var,staged_var)


def test_balancing_and_bounded_effective_steps():
    data,v,k = fixture()
    scales,params = calibration.fit(data,v,k)
    a = np.array(params['a'],np.float32)
    b = np.array(params['b'],np.float32)
    assert np.max(np.abs(b.reshape(32,4,32).mean(-1))) < 1e-7
    shift = a[:,:,None]+b.reshape(32,4,32)
    assert np.max(np.abs(shift)) <= np.log(1.5)+1e-7
    baseline = calibration.objective(data,v,k,np.zeros_like(a),np.zeros_like(b))
    after = calibration.objective(data,v,k,a,b)
    assert np.all(after <= baseline+1e-12)
    np.testing.assert_array_equal(scales[0],v*np.exp(a)[:,None,:])
    # Document balance is independent of the number of repeated rows per doc.
    values = np.where(data['doc'][:,None]=='math',2.,8.)
    assert calibration.document_losses(data,values).mean() == 5.
    damaged = dict(data,branch=np.zeros(12,dtype=int))
    with pytest.raises(ValueError): calibration.fit(damaged,v,k)


def test_strict_final_channel_extraction():
    assert not extract('Reasoning: \\boxed{42}')['extracted']
    assert extract('Reasoning: 10 </think> Final answer is \\boxed{42}')['answer'] == 42
    assert not extract('</think> \\boxed{42} \\boxed{6+7}')['extracted']
    assert extract('</think> \\boxed{-8}')['answer'] == -8


def test_readout_direction_matches_explicit_error_propagation():
    rng = np.random.default_rng(16)
    shape = (16,32,128)
    q = rng.normal(size=shape).astype(np.float32)*.05
    k = rng.normal(size=shape).astype(np.float32)*.03
    alpha = np.full((16,32),.97,np.float32)
    beta = np.full((16,32),.2,np.float32)
    trace = {name:torch.from_numpy(value) for name,value in
             dict(q=q,k=k,alpha=alpha,beta=beta).items()}
    u = readout(trace)
    initial = rng.normal(size=(32,2,128)).astype(np.float64)*.01
    error = initial.copy()
    observed = []
    for t in range(16):
        projection = np.einsum('hvk,hk->hv',error,k[t])
        error = alpha[t,:,None,None]*(error-beta[t,:,None,None]*projection[:,:,None]*k[t,:,None,:])
        observed.append(np.einsum('hvk,hk->hv',error,q[t]))
    np.testing.assert_allclose(initial@u,np.stack(observed,-1),rtol=2e-5,atol=1e-9)
