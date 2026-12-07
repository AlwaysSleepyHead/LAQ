"""Portable form of the original B1 contiguous mean-state objective.

Only training states influence fit(). Development/held-out evaluation is
separate. The original B1 did not impose the later 35B readout guard.
"""
from __future__ import annotations

import numpy as np

from .codec import moments


def validate_data(data, v, k):
    x = data['x']
    if x.dtype != np.float32 or x.ndim != 4 or x.shape[1:] != (32, v.shape[1], 128):
        raise ValueError("Expected finite FP32 states [N,32,V,128]")
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("States must be nonempty and finite")
    if v.shape != (32, x.shape[2], 4) or k.shape != (32, 128):
        raise ValueError("B1 fits 32 heads and four contiguous groups per row")
    for key in ('doc', 'stage', 'branch'):
        if np.asarray(data[key]).shape != (len(x),):
            raise ValueError(f"{key} must have N entries")
    if not set(data['stage']) <= {'early', 'middle', 'late'}:
        raise ValueError("Unknown capture stage")
    if set(data['branch']) != {0, 1}:
        raise ValueError("Both FP32 (0) and packed-trajectory (1) states are required")
    for doc in np.unique(data['doc']):
        for branch in (0, 1):
            take = (data['doc'] == doc) & (data['branch'] == branch)
            if set(data['stage'][take]) != {'early', 'middle', 'late'}:
                raise ValueError("Each document/branch needs early, middle and late states")


def clipping_error(x, z, step):
    """Return actual code-range overflow and its squared saturation residual.

    In-range division/multiplication roundoff is not clipping. Occurrence
    counts use the range predicate, independently of residual arithmetic.
    """
    outside = (z < -8) | (z > 7)
    residual = np.where(outside, x - np.clip(z, -8, 7) * step, 0)
    return outside, residual ** 2


def stable_columns(x, v, k, docs):
    _, _, z, step = moments(x, v, k)
    outside, clip = clipping_error(x, z, step)
    percentages, recurrence = [], []
    for doc in np.unique(docs):
        take = docs == doc
        percentages.append(clip[take].sum(axis=(0, 2), dtype=np.float64)
                           / np.maximum((x[take]**2).sum(axis=(0, 2, 3), dtype=np.float64)[:, None], 1e-30))
        recurrence.append(np.any(outside[take], axis=2).mean(axis=0))
    return np.min(percentages, axis=0), np.stack(percentages), np.stack(recurrence)


def folded(v, k, a, b):
    return (v * np.exp(a)[:, None, :]).astype('float32'), (k * np.exp(b)).astype('float32')


def per_sample(data, v, k):
    x = data['x']
    mu, var, _, _ = moments(x, v, k)
    err = (mu * mu + var).sum((-2, -1), dtype='float64')
    energy = (x * x).sum((-2, -1), dtype='float64')
    return err / np.maximum(energy, np.maximum(np.median(energy, axis=0) * 1e-6, 1e-30)[None])


def document_losses(data, loss, eta=.5):
    if not np.isfinite(eta) or not 0 <= eta <= 1:
        raise ValueError("eta must be finite and in [0,1]")
    values = []
    for doc in np.unique(data['doc']):
        mask = data['doc'] == doc
        branches = []
        for branch in np.unique(data['branch'][mask]):
            stages = []
            for stage in np.unique(data['stage'][mask]):
                take = mask & (data['branch'] == branch) & (data['stage'] == stage)
                if take.any():
                    stages.append(loss[take].mean(0))
            branches.append((branch, np.mean(stages, axis=0)))
        values.append((1 - eta) * branches[0][1] + eta * branches[1][1]
                      if len(branches) == 2 else branches[0][1])
    return np.stack(values)


def objective(data, v, k, a, b, eta=.5):
    vv, kk = folded(v, k, a, b)
    docs = document_losses(data, per_sample(data, vv, kk), eta)
    shift = a[:, :, None] + b.reshape(32, 4, 32)
    return docs.mean(0) + .01 * (shift * shift).mean((1, 2))


def fit(data, v, k, eta=.5):
    """Fit a,b independently per head, preserving the original search order."""
    validate_data(data, v, k)
    a = np.zeros((32, 4), 'float32')
    b = np.zeros((32, 128), 'float32')
    priority, _, freq = stable_columns(data['x'], v, k, data['doc'])
    eligible = (priority > 0) & (freq.min(0) >= .25)
    ranks = np.argsort(-np.where(eligible, priority, -np.inf), axis=1, kind='stable')[:, :8]
    heads = np.arange(32)

    def attempt(aa, bb):
        nonlocal a, b
        shift = aa[:, :, None] + bb.reshape(32, 4, 32)
        valid = np.max(np.abs(shift), axis=(1, 2)) <= np.log(1.5) + 1e-7
        good = valid & (objective(data, v, k, aa, bb, eta)
                        < objective(data, v, k, a, b, eta) - 1e-12)
        a = np.where(good[:, None], aa, a).astype('float32')
        b = np.where(good[:, None], bb, b).astype('float32')

    for step in (np.log(1.1), np.log(1.05)):
        for group in range(4):
            for sign in (1, -1):
                aa = a.copy()
                aa[:, group] += sign * step
                attempt(aa, b)
        for rank in range(8):
            cols = ranks[:, rank]
            active = eligible[heads, cols]
            for sign in (1, -1):
                bb = b.copy()
                bb[heads, cols] += active * sign * step
                bb = bb.reshape(32, 4, 32)
                bb -= bb.mean(-1, keepdims=True)
                attempt(a, bb.reshape(32, 128).astype('float32'))
    return folded(v, k, a, b), dict(a=a.tolist(), b=b.tolist(), eligible_columns=int(eligible.sum()))


def score(data, scales, eta=.5):
    validate_data(data, *scales)
    loss = per_sample(data, *scales)
    docs = document_losses(data, loss, eta)
    out = dict(eta=float(eta), mean=float(docs.mean()), documents={str(d): float(docs[i].mean())
               for i, d in enumerate(np.unique(data['doc']))})
    late = data['stage'] == 'late'
    late_data = {key: np.asarray(data[key])[late] for key in ('doc', 'stage', 'branch')}
    out['late'] = float(document_losses(late_data, loss[late], eta).mean())
    mu, var, z, step = moments(data['x'], *scales)
    energy = max((data['x']**2).sum(dtype='float64'), 1e-30)
    out.update(state_nmse=float((mu * mu + var).sum(dtype='float64') / energy),
               sr_variance=float(var.sum(dtype='float64') / energy),
               clipping=float(clipping_error(data['x'], z, step)[1].sum(dtype='float64') / energy))
    return out
