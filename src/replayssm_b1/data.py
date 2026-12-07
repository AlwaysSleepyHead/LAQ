"""Portable, pickle-free state input. No benchmark answers enter calibration."""
from pathlib import Path

import numpy as np


def load_states(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        if set(archive.files) != {'x', 'doc', 'stage', 'branch'}:
            raise ValueError("State NPZ needs exactly x, doc, stage, branch")
        data = {key: archive[key].copy() for key in archive.files}
    if data['doc'].dtype.kind not in 'US' or data['stage'].dtype.kind not in 'US':
        raise ValueError("doc/stage must be Unicode or fixed-width strings, never object arrays")
    data['doc'] = data['doc'].astype(str)
    data['stage'] = data['stage'].astype(str)
    data['state_objective'] = True
    return data
