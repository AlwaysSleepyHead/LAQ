"""Launch one independent TP1 server; no SSH, GPU reservation or process killing."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from replayssm_b1.artifacts import export_native, load_scales, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--scales', type=Path, default=ROOT/'checkpoints/b1_98.npz')
    parser.add_argument('--gpu', required=True, help='GPU index or UUID explicitly assigned to this run')
    parser.add_argument('--round', type=int, choices=range(4), required=True)
    parser.add_argument('--port', type=int, default=30000)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--execute', action='store_true', help='Without this flag, only print the launch plan')
    args = parser.parse_args()
    load_scales(args.scales)
    template = json.loads((ROOT/'configs/native_launch.json').read_text())
    replacements = dict(MODEL=args.model, PORT=str(args.port),
                        SERVER_SEED=str(20261014+1000*args.round), SR_SEED=str(910000+args.round))
    command = [sys.executable, '-m', 'sglang.launch_server'] + [
        replacements.get(word, word) for word in template['command']]
    run = args.run_dir.resolve()
    env = {**os.environ, **template['environment']}
    env.update(CUDA_VISIBLE_DEVICES=args.gpu,
               PYTHONPATH=os.pathsep.join([str(ROOT/'runtime'), str(ROOT/'vendor/sglang/python')]),
               REPLAYSSM_DUAL_SCALE_PATH=str(run/'native.pt'),
               B1_POOL_AUDIT=str(run/'pool_contract.json'),
               B1_SCALE_SHA='GENERATED_AT_LAUNCH',
               REPLAYSSM_CUDA_EXTENSION_CACHE=str(run/'torch_extensions'),
               TRITON_CACHE_DIR=str(run/'triton_cache'))
    plan = dict(command=command, environment={key:env[key] for key in [
        *template['environment'], 'CUDA_VISIBLE_DEVICES','PYTHONPATH',
        'REPLAYSSM_DUAL_SCALE_PATH','B1_POOL_AUDIT','B1_SCALE_SHA',
        'REPLAYSSM_CUDA_EXTENSION_CACHE','TRITON_CACHE_DIR']},
        scale_archive_sha256=sha256(args.scales), round=args.round)
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    if sys.platform != 'linux':
        raise RuntimeError('Native CUDA serving requires Linux; CPU calibration works on Windows')
    run.mkdir(parents=True, exist_ok=False)
    export_native(args.scales, run/'native.pt')
    env['B1_SCALE_SHA'] = sha256(run/'native.pt')
    plan['environment']['B1_SCALE_SHA'] = env['B1_SCALE_SHA']
    (run/'launch.json').write_text(json.dumps(plan, indent=2))
    # Attach to the child: Ctrl-C / job-manager teardown remains the caller's responsibility.
    raise SystemExit(subprocess.call(command, env=env))


if __name__ == '__main__':
    main()
