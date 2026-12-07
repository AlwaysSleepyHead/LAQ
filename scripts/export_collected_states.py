"""Convert archived natural-writeback state manifests into portable B1 NPZ files.

Reads local files only. Does not launch a model or use GPU resources.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from replayssm_b1.artifacts import TARGET, LAYERS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--splits', type=Path, default=ROOT/'configs/calibration_splits.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    splits = json.loads(args.splits.read_text())
    names = [name for group in splits.values() for name in group]
    if len(names) != len(set(names)):
        raise ValueError('Calibration/development/held-out documents overlap')
    args.output.mkdir(parents=True, exist_ok=False)
    for split, names in splits.items():
        for layer in TARGET:
            rows = []
            for name in names:
                folder = args.collection/name
                steps = json.loads((folder/'source.json').read_text())['capture_steps']
                if len(steps) != 18 or steps != sorted(set(steps)):
                    raise ValueError('Historical protocol needs six candidate windows per stage')
                for branch in ('fp32','packed'):
                    manifest = folder/branch/'states/manifest.jsonl'
                    for line in manifest.read_text().splitlines():
                        item = json.loads(line)
                        if item['ordinal'] != LAYERS.index(layer):
                            continue
                        rank = steps.index(item['step'])
                        if rank % 2:
                            continue
                        path = Path(item['path'])
                        if not path.is_absolute():
                            path = manifest.parent/path
                        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                            raise ValueError(f'State hash mismatch: {path.name}')
                        payload = torch.load(path, map_location='cpu', weights_only=True)
                        state = payload['state']
                        if state.dtype != torch.float32 or tuple(state.shape) != (32,128,128):
                            raise ValueError('Expected native FP32 pre-quantization state')
                        if item['document'] != name or payload['layer'] != layer or payload['step'] != item['step']:
                            raise ValueError('State manifest/payload identity mismatch')
                        if branch == 'packed' and (payload.get('write_pos') != 15 or not payload.get('natural_D16')):
                            raise ValueError('Packed-branch state was not observed at a natural D16 boundary')
                        rows.append((name,item['step'],branch,state.numpy(), ['early','middle','late'][rank//6]))
            rows.sort(key=lambda row:row[:3])
            if len(rows) != len(names)*18 or len({row[:3] for row in rows}) != len(rows):
                raise ValueError('Missing or duplicated document/window/branch state')
            folder = args.output/f'layer{layer:02d}'
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f'{split}.npz', x=np.stack([r[3] for r in rows]),
                doc=np.array([r[0] for r in rows]), stage=np.array([r[4] for r in rows]),
                branch=np.array([int(r[2]=='packed') for r in rows]))
            print(layer, split, len(rows), flush=True)


if __name__ == '__main__':
    main()
