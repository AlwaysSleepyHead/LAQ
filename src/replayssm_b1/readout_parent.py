"""Unchanged historical numerical functions for the 14/21 readout parent.

Extracted from the recorded parent calibration, without Hadamard or scheduling.
This is a fixed-operand local readout proxy, not end-to-end logit optimization.
"""
import numpy as np
from .codec import bf16
FACTORS = (.75, .85, .93, 1.07, 1.18, 1.33)


def outcomes(x, value, key, bf16_readback):
    sv = np.repeat(value, 128 // value.shape[-1], axis=1)
    delta = sv * key[None, :]
    z = np.clip(x/delta, -8, 7)
    low_code = np.floor(z)
    high_code = np.minimum(low_code+1, 7)
    probability = np.ceil((z-low_code)*2**24)/2**24
    low = low_code*sv*key[None,:]
    high = high_code*sv*key[None,:]
    if bf16_readback:
        low, high = bf16(low), bf16(high)
    return low, high, probability.astype(np.float32)

def components(data, value, key, directions, weights, rounded):
    low, high, p = outcomes(data, value, key, rounded)
    gap = high-low
    bias = low+p*gap-data
    variance = p*(1-p)*gap**2
    if directions is None:
        return (bias**2+variance)*weights[:,None,None]
    response = bias @ directions
    u_power = (directions**2).sum(axis=-1)
    return (response**2).sum(axis=-1)*weights[:,None] + (
        (variance*u_power[:,None,:]).sum(axis=-1)*weights[:,None])

def loss_by_row(data, value, key, directions, weights, rounded):
    loss = components(data,value,key,directions,weights,rounded)
    return loss.sum(axis=tuple(x for x in range(loss.ndim) if x!=1),dtype=np.float64)

def refine(data, value, key, directions, weights, rounded):
    value, key = value.copy(), key.copy()
    def row_loss(v,k): return loss_by_row(data,v,k,directions,weights,rounded)
    for _ in range(2):
        for group in range(4):
            base=value[:,group].copy()
            best=row_loss(value,key)
            for gain in FACTORS:
                proposal=value.copy()
                proposal[:,group]=base*np.float32(gain)
                score=row_loss(proposal,key)
                take=score<best
                value[take,group]=proposal[take,group]
                best=np.minimum(best,score)
        # Column proposals use the diagonal contribution for speed; accept
        # updates only against the full readout objective including clipping bias.
        best=row_loss(value,key).sum()
        # Avoid materializing the full target tensor for each column.
        diag_weights = weights[:,None,None] if directions is None else (
            weights[:,None,None]*(directions**2).sum(axis=-1)[:,None,:])
        candidate=key.copy()
        gain_best=np.ones_like(key)
        diag_best=None
        for gain in (1.0, *FACTORS):
            low,high,p=outcomes(data,value,key*np.float32(gain),rounded)
            gap=high-low
            diag=(( (low+p*gap-data)**2+p*(1-p)*gap**2)*diag_weights).sum(axis=(0,1),dtype=np.float64)
            if diag_best is None:
                diag_best=diag
            else:
                gain_best[diag<diag_best]=gain
                diag_best=np.minimum(diag_best,diag)
        for fraction in (1.,.5,.25):
            candidate=key*np.power(gain_best,np.float32(fraction))
            score=row_loss(value,candidate).sum()
            if score < best:
                key=candidate
                break
        # Balance both factors without appreciably changing the product.
        factor=np.float32(np.exp(np.log(key.astype(np.float64)).mean()))
        key/=factor
        value*=factor
    return value,key

def readout(trace):
    q, k, a, b = [trace[name][:16].double().numpy() for name in ('q', 'k', 'alpha', 'beta')]
    if q.shape != (16,32,128) or k.shape != q.shape or a.shape != (16,32) or b.shape != a.shape:
        raise ValueError('Unexpected replay trace dimensions')
    operator = np.broadcast_to(np.eye(128), (32,128,128)).copy()
    columns = []
    for qt, kt, at, bt in zip(q,k,a,b):
        projected = np.einsum('hij,hj->hi',operator,kt)
        operator = at[:,None,None]*(operator-bt[:,None,None]*projected[:,:,None]*kt[:,None,:])
        columns.append(np.einsum('hij,hj->hi',operator,qt))
    return np.ascontiguousarray(np.stack(columns,axis=-1), dtype=np.float32)
