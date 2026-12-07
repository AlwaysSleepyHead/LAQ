import argparse
import asyncio
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('fail_one',[False,True])
def test_one_send_and_ambiguous_failure_is_not_retried(tmp_path,monkeypatch,fail_one):
    spec = importlib.util.spec_from_file_location('b1_aime_runner',ROOT/'scripts/run_aime.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    tasks = tmp_path/'tasks.json'
    tasks.write_text(json.dumps([dict(question_id=q,input_ids=[q,42]) for q in range(1,31)]))
    audits = []
    for index in range(3):
        folder = tmp_path/f'server{index}'
        folder.mkdir()
        path = folder/'pool_contract.json'
        path.write_text(json.dumps(dict(status='PASS',scale_sha256='same-frozen-scale')))
        (folder/'launch.json').write_text(json.dumps(dict(round=1)))
        audits.append(path)
    seen = []
    def receive(request):
        if request.method == 'GET':
            return httpx.Response(200,json=dict(random_seed=20262014,
                replayssm_state_rounding_seed=910001,linear_replayssm_cache_len=16,
                max_running_requests=8,max_mamba_cache_size=16,
                replayssm_state_rounding='stochastic',gdn_state_interface_mode='packed_authority'))
        payload = json.loads(request.content)
        seen.append(payload['rid'])
        q = payload['input_ids'][0]
        assert payload['sampling_params']['sampling_seed'] == 20262014+q
        assert 'seed' not in payload['sampling_params']
        if fail_one and q == 1:
            raise httpx.ReadTimeout('response lost after send')
        return httpx.Response(200,json=dict(output_ids=[10,11],meta_info=dict(finish_reason=dict(type='stop'))))
    client_type = httpx.AsyncClient
    monkeypatch.setattr(httpx,'AsyncClient',lambda **kw:client_type(transport=httpx.MockTransport(receive),**kw))
    args = argparse.Namespace(tasks=tasks,round=1,urls=['http://localhost:1','http://localhost:2','http://localhost:3'],
                              pool_audits=audits,output=tmp_path/'results')
    if fail_one:
        with pytest.raises(RuntimeError,match='lacks a committed result'):
            asyncio.run(runner.run(args))
        assert (args.output/'failure.json').exists()
        assert not (args.output/'complete.json').exists()
        assert len(list(args.output.glob('q??.json'))) == 29
    else:
        asyncio.run(runner.run(args))
        assert len(json.loads((args.output/'complete.json').read_text())['question_sha256']) == 30
    assert len(seen) == len(set(seen)) == 30
    with pytest.raises(FileExistsError):
        asyncio.run(runner.run(args))
    assert len(seen) == 30
