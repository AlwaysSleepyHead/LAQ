"""Diagnostic-only observation of native FP32 pre-quantization registers."""
import json, os, hashlib
from pathlib import Path
import torch

BUFFERS = {}
COUNTS = {}
FLOAT_CALLS = 0
LAYERS = tuple(i for i in range(32) if i % 4 != 3)

def enabled():
    return bool(os.environ.get('RESEARCH_STATE_CAPTURE'))

def before(layer, slots, hv, v, k, device):
    if layer not in BUFFERS:
        BUFFERS[layer] = torch.empty((slots,hv,v,k),dtype=torch.float32,device=device)
    return BUFFERS[layer]

def save(ordinal, step, state, extra):
    root=Path(os.environ['RESEARCH_STATE_CAPTURE']);cfg=json.loads(os.environ['RESEARCH_CAPTURE_CONFIG'])
    if step not in cfg['steps'] or LAYERS[ordinal] not in (2,4,5,6,14,17,21):return
    assert state.dtype==torch.float32 and tuple(state.shape)==(32,128,128)
    root.mkdir(parents=True,exist_ok=True);p=root/f's{step:06d}_l{LAYERS[ordinal]:02d}.pt'
    value=dict(state=state.detach().cpu(),step=step,ordinal=ordinal,layer=LAYERS[ordinal],
               document=cfg['document'],mode=cfg['mode'],**extra)
    with p.open('xb') as f:torch.save(value,f)
    row=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
             step=step,ordinal=ordinal,layer=LAYERS[ordinal],document=cfg['document'],mode=cfg['mode'])
    with (root/'manifest.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')

def after(layer, buf, ring_indices, write_pos, force_flush):
    step=COUNTS.get(layer,0)+1;COUNTS[layer]=step
    assert write_pos.numel()==1,'Capture is B1 only'
    if force_flush is not None:assert not force_flush.detach().bool().any().item(),'Forced flush invalidates natural-D16 capture'
    pos=int(write_pos.item())
    if step in json.loads(os.environ['RESEARCH_CAPTURE_CONFIG'])['steps']:
        assert pos==15,(step,pos)
        idx=int(ring_indices.item())
        save(layer,step,buf[idx],dict(natural_D16=True,write_pos=pos,physical_slot=idx))

def install_float_observer():
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    original = GDNAttnBackend.forward_decode
    def observed(self, layer, forward_batch, *args, **kwargs):
        output = original(self, layer, forward_batch, *args, **kwargs)
        ordinal = LAYERS.index(int(layer.layer_id))
        step = COUNTS.get(ordinal, 0) + 1
        COUNTS[ordinal] = step
        cfg = json.loads(os.environ['RESEARCH_CAPTURE_CONFIG'])
        if step in cfg['steps']:
            slot = self.forward_metadata.mamba_cache_indices
            assert slot.numel() == 1
            state = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id).temporal[int(slot.item())]
            save(ordinal, step, state, dict(reference_state_dtype=str(state.dtype)))
        return output
    GDNAttnBackend.forward_decode = observed
