from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .artifacts import (LAYERS, TARGET, array_hashes, export_native, load_scales,
                        save_scales, sha256, write_json)
from .calibration import fit, score
from .data import load_states


def main(argv=None):
    parser = argparse.ArgumentParser(description='Historical 9B B1 contiguous offline calibration')
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect')
    inspect.add_argument('scales', type=Path)
    export = commands.add_parser('export-native')
    export.add_argument('scales', type=Path)
    export.add_argument('output', type=Path)
    train = commands.add_parser('fit')
    train.add_argument('--parent', type=Path, required=True)
    train.add_argument('--data', type=Path, required=True)
    train.add_argument('--output', type=Path, required=True)
    train.add_argument('--eta', type=float, default=.5)
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('--scales', type=Path, required=True)
    evaluate.add_argument('--data', type=Path, required=True)
    evaluate.add_argument('--split', choices=['train', 'dev', 'heldout'], required=True)
    evaluate.add_argument('--output', type=Path, required=True)
    evaluate.add_argument('--eta', type=float, default=.5)
    args = parser.parse_args(argv)
    if args.command == 'inspect':
        import json
        arrays = load_scales(args.scales)
        print(json.dumps({'sha256': sha256(args.scales), 'array_sha256': array_hashes(arrays),
                          'shapes': {k: list(v.shape) for k, v in arrays.items()},
                          'selected_decoder_layers': TARGET}, indent=2))
    elif args.command == 'export-native':
        export_native(args.scales, args.output)
        print(sha256(args.output))
    elif args.command == 'fit':
        parent = load_scales(args.parent)
        candidate = {k: v.copy() for k, v in parent.items()}
        # Refuse existing run directories: no silent overwrite or accidental refit.
        args.output.mkdir(parents=True, exist_ok=False)
        document_sets = set()
        for layer in TARGET:
            index = LAYERS.index(layer)
            path = args.data / f'layer{layer:02d}' / 'train.npz'
            data = load_states(path)
            docs = frozenset(data['doc'])
            if document_sets and docs != document_sets:
                raise ValueError('All layers must use the same training documents')
            document_sets = docs
            scales = parent['scale_v'][index], parent['scale_k'][index]
            fitted, parameters = fit(data, *scales, eta=args.eta)
            candidate['scale_v'][index], candidate['scale_k'][index] = fitted
            write_json(args.output / f'layer{layer:02d}.json', dict(
                parameters=parameters, train_before=score(data, scales, eta=args.eta),
                train_after=score(data, fitted, eta=args.eta), input_sha256=sha256(path)))
        keep = [i for i, layer in enumerate(LAYERS) if layer not in TARGET]
        for key in ('scale_v', 'scale_k'):
            if not np.array_equal(candidate[key][keep], parent[key][keep]):
                raise RuntimeError('A non-target layer changed')
        save_scales(args.output / 'b1.npz', candidate)
        write_json(args.output / 'freeze.json', dict(
            status='FROZEN', training_documents=sorted(document_sets),
            parent_sha256=sha256(args.parent), result_sha256=sha256(args.output / 'b1.npz'),
            array_sha256=array_hashes(candidate), updated_decoder_layers=TARGET,
            objective='balanced expected state NMSE + 0.01 effective log-step penalty',
            development_used_for_fit=False, heldout_used_for_fit=False, eta=args.eta))
    else:
        arrays = load_scales(args.scales)
        reports = {}
        for layer in TARGET:
            index = LAYERS.index(layer)
            data = load_states(args.data / f'layer{layer:02d}' / f'{args.split}.npz')
            reports[str(layer)] = score(data, (arrays['scale_v'][index], arrays['scale_k'][index]), eta=args.eta)
        write_json(args.output, {'split': args.split, 'eta': args.eta, 'layers': reports})


if __name__ == '__main__':
    main()
