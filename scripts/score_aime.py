"""Freeze answer extraction before opening the gold-answer file."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from replayssm_b1.artifacts import sha256, write_json
from replayssm_b1.strict_extract import extract, VERSION


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument('--round-dirs', nargs=4, type=Path, required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--gold', type=Path, required=True, help='JSON object: question_id -> integer')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    args.output.mkdir(parents=True, exist_ok=False)
    decisions = []
    for repeat, folder in enumerate(args.round_dirs):
        complete = json.loads((folder/'complete.json').read_text())
        if complete['count'] != 30 or len(complete['question_sha256']) != 30:
            raise ValueError('Strict scoring requires complete rounds')
        for filename, digest in sorted(complete['question_sha256'].items()):
            path = folder/filename
            if sha256(path) != digest:
                raise ValueError('Committed result hash changed')
            row = json.loads(path.read_text())
            ids = row['response']['output_ids']
            if row['round'] != repeat or row['output_tokens'] != len(ids):
                raise ValueError('Round or token count mismatch')
            text = tokenizer.decode(ids, skip_special_tokens=False)
            finish = row['response'].get('meta_info',{}).get('finish_reason')
            decisions.append(dict(round=repeat, question_id=row['question_id'],
                source_sha256=digest, output_tokens=len(ids), choices=extract(text),
                finish_reason=finish))
    if len({(row['round'],row['question_id']) for row in decisions}) != 120:
        raise ValueError('Duplicate question/round')
    write_json(args.output/'extraction_decisions.json', dict(extractor=VERSION,rows=decisions))
    write_json(args.output/'extraction_lock.json', dict(status='LOCKED_BEFORE_GOLD_COMPARISON',
               sha256=sha256(args.output/'extraction_decisions.json'), count=120))
    # Gold is deliberately loaded only after immutable extraction decisions exist.
    gold = json.loads(args.gold.read_text())
    if set(gold) != {str(q) for q in range(1,31)} or any(type(v) is not int for v in gold.values()):
        raise ValueError('Gold must map q1..q30 to literal integers')
    for row in decisions:
        value = row['choices']
        row['label'] = 'extraction_failed' if not value['extracted'] else (
            'correct' if value['answer'] == gold[str(row['question_id'])] else 'incorrect_extracted')
    def summary(rows):
        result = {key:sum(row['label']==key for row in rows)
                  for key in ('correct','incorrect_extracted','extraction_failed')}
        result['capped'] = sum(row['output_tokens']>=65536 or (
            row['finish_reason'].get('type') if isinstance(row['finish_reason'],dict)
            else row['finish_reason']) == 'length' for row in rows)
        result['count'] = len(rows)
        return result
    write_json(args.output/'scores.json', decisions)
    write_json(args.output/'summary.json', {**{f'r{r}':summary([x for x in decisions if x['round']==r])
                                             for r in range(4)}, 'total':summary(decisions)})


if __name__ == '__main__':
    main()
