"""Historical 14/21 local readout calibration, before B1 mixed-trajectory fitting."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from replayssm_b1.artifacts import LAYERS, load_scales, save_scales, sha256, write_json
from replayssm_b1.readout_parent import refine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', type=Path, default=ROOT/'checkpoints/mixed_pre_readout.npz')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    arrays = load_scales(args.parent)
    args.output.mkdir(parents=True,exist_ok=False)
    source_hashes = {}
    for layer in (14,21):
        path = args.data/f'layer{layer:02d}'/'train.npz'
        with np.load(path,allow_pickle=False) as archive:
            if set(archive.files) != {'x','u','doc'}:
                raise ValueError('Readout data requires x,u,doc')
            states,u,docs = (archive[key] for key in ('x','u','doc'))
            if states.shape[1:] != (32,128,128) or u.shape != (len(states),32,128,16):
                raise ValueError('Unexpected state/readout shape')
            if not len(states) or states.dtype != np.float32 or u.dtype != np.float32:
                raise ValueError('Readout proxy must be nonempty FP32 arrays')
            if not np.isfinite(states).all() or not np.isfinite(u).all() or len(docs) != len(states):
                raise ValueError('Nonfinite or misaligned readout proxy data')
            ordinal = LAYERS.index(layer)
            for head in range(32):
                x, directions = states[:,head],u[:,head]
                weights = np.empty(len(docs),dtype=np.float32)
                for doc in np.unique(docs):
                    mask = docs == doc
                    weights[mask] = 1/max(float(np.sum((x[mask]@directions[mask])**2,dtype=np.float64)),1e-30)
                v,k = refine(x,arrays['scale_v'][ordinal,head],arrays['scale_k'][ordinal,head],
                             directions,weights,False)
                arrays['scale_v'][ordinal,head] = v
                arrays['scale_k'][ordinal,head] = k
        source_hashes[str(layer)] = sha256(path)
        print('LAYER_COMPLETE',layer,flush=True)
    save_scales(args.output/'parent96_refit.npz',arrays)
    write_json(args.output/'freeze.json',dict(status='FROZEN',layers=[14,21],
        proxy='fixed-operand D16 readout, native FP32 checkpoint input, FP16 ring',
        parent_sha256=sha256(args.parent),data_sha256=source_hashes,
        output_sha256=sha256(args.output/'parent96_refit.npz')))


if __name__ == '__main__':
    main()
