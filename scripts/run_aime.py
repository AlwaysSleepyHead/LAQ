"""One frozen AIME round against three already-admitted TP1 servers.

Input contains tokenized prompts, never answers. No retry of sent requests.
Restart the servers with the next round's seeds before running another round.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from replayssm_b1.artifacts import sha256, write_json


async def run(args):
    import httpx
    config = json.loads((ROOT/'configs/aime65k.json').read_text())
    tasks = json.loads(args.tasks.read_text())
    if not isinstance(tasks, list) or sorted(t['question_id'] for t in tasks) != list(range(1,31)):
        raise ValueError('Tasks must be a list of exactly q1..q30, once each')
    for task in tasks:
        if set(task) != {'question_id','input_ids'} or not task['input_ids'] or not all(
                type(x) is int and x >= 0 for x in task['input_ids']):
            raise ValueError('Tasks need question_id and original chat-template input_ids only')
    if len(args.urls) != 3 or len(args.pool_audits) != 3:
        raise ValueError('Historical B1 protocol uses three independent TP1 servers')
    audits = [json.loads(path.read_text()) for path in args.pool_audits]
    if not all(a.get('status') == 'PASS' for a in audits) or len({a['scale_sha256'] for a in audits}) != 1:
        raise ValueError('Native pool admission is missing or scales disagree')
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'protocol.json', dict(round=args.round, tasks_sha256=sha256(args.tasks),
               scale_sha256=audits[0]['scale_sha256'], pool_audits=audits,
               server_launches=[json.loads(path.with_name('launch.json').read_text()) for path in args.pool_audits],
               configuration=config))
    for path in args.pool_audits:
        launch = json.loads(path.with_name('launch.json').read_text())
        if launch['round'] != args.round:
            raise ValueError('Server seed/round does not match this task')
    slots = [asyncio.Semaphore(8) for _ in args.urls]

    def ledger(row):
        with (args.output/'requests.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, sort_keys=True)+'\n')
            stream.flush()
            os.fsync(stream.fileno())

    async with httpx.AsyncClient(timeout=httpx.Timeout(21600, connect=30), trust_env=False) as client:
        live_servers = []
        expected = dict(random_seed=20261014+1000*args.round,
                        replayssm_state_rounding_seed=910000+args.round,
                        linear_replayssm_cache_len=16, max_running_requests=8,
                        max_mamba_cache_size=16, replayssm_state_rounding='stochastic',
                        gdn_state_interface_mode='packed_authority')
        for url in args.urls:
            # Readiness/configuration check happens before ANY formal DISPATCHED event.
            response = await client.get(url.rstrip('/')+'/server_info',timeout=30)
            response.raise_for_status()
            info = response.json()
            if any(info.get(key) != value for key,value in expected.items()):
                raise ValueError('Live server seeds/cache/ReplaySSM settings disagree with this round')
            live_servers.append(info)
        write_json(args.output/'live_server_info.json',live_servers)
        async def question(task):
            qid = task['question_id']
            server = (qid-1) % 3
            async with slots[server]:
                rid = f'b1-r{args.round}-q{qid:02d}'
                sampling = dict(config['sampling'], sampling_seed=20261014+1000*args.round+qid)
                # stop_on_final_answer=False means no artificial answer stop list.
                sampling.pop('stop_on_final_answer')
                payload = dict(rid=rid, input_ids=task['input_ids'], sampling_params=sampling,
                               stream=False)
                sent = json.dumps(payload, sort_keys=True).encode()
                ledger(dict(event='DISPATCHED_ONCE', rid=rid, server=server,
                            payload_sha256=hashlib.sha256(sent).hexdigest()))
                try:
                    response = await client.post(args.urls[server].rstrip('/')+'/generate', json=payload)
                    response.raise_for_status()
                    raw = response.json()
                    if not isinstance(raw.get('output_ids'), list) or not all(type(x) is int for x in raw['output_ids']):
                        raise ValueError('Server did not return exact output_ids required for strict scoring')
                    result = dict(rid=rid, round=args.round, question_id=qid, response=raw,
                                  output_tokens=len(raw['output_ids']))
                    path = args.output/f'q{qid:02d}.json'
                    write_json(path, result)
                    ledger(dict(event='RESULT_COMMITTED',rid=rid,sha256=sha256(path)))
                except Exception as error:
                    # Request has already been sent. Retain the ambiguity; do not requeue.
                    ledger(dict(event='SENT_WITHOUT_COMMITTED_RESULT',rid=rid,error=repr(error)))
                    raise
        outcomes = await asyncio.gather(*(question(task) for task in sorted(tasks,key=lambda t:t['question_id'])), return_exceptions=True)
    failures = [repr(item) for item in outcomes if isinstance(item,BaseException)]
    if failures:
        write_json(args.output/'failure.json', {'errors':failures,'retry_allowed':False})
        raise RuntimeError('At least one sent request lacks a committed result; inspect the preserved ledger')
    files = {path.name:sha256(path) for path in sorted(args.output.glob('q??.json'))}
    if len(files) != 30:
        raise RuntimeError('Incomplete round')
    write_json(args.output/'complete.json', {'count':30,'question_sha256':files})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--round', type=int, choices=range(4), required=True)
    parser.add_argument('--urls', nargs=3, required=True)
    parser.add_argument('--pool-audits', nargs=3, type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
