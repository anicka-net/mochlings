"""Independently recompute first-token counts from append-only diagnostic rows."""
import json
from pathlib import Path
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_repair import write_json

ROOT=Path('runs/direct-skip-probe-20261014')
OUT=Path(__file__).parent


def main():
    plan=json.loads((ROOT/'protocol.json').read_text());results=json.loads((ROOT/'results.json').read_text())
    assert sha256_file(ROOT/'rows.jsonl')==results['raw_sha256']
    assert sha256_file(ROOT/'protocol.json')==results['protocol_sha256']
    for path,digest in plan['input_sha256'].items():assert sha256_file(Path(path))==digest,path
    rows=[json.loads(line) for line in (ROOT/'rows.jsonl').read_text().splitlines()]
    assert len(rows)==288 and len({(r['seed'],r['turn_index']) for r in rows})==288
    checked={}
    for pop in ['fresh','warm']:
        selected=[r for r in rows if r['population']==pop]
        checked[pop]={}
        assert sum(r['baseline_semantic_correct'] for r in selected)==plan['expected_semantic_baseline'][pop]
        for alpha in plan['alphas']:
            key=str(alpha);counts=results['scores'][pop][key]
            for kind,group in [('all',selected)]+[(kind,[r for r in selected if r['kind']==kind]) for kind in sorted({r['kind'] for r in selected})]:
                expected={'correct':sum(r['arms'][key]['first_token_id']==r['gold_first_token_id'] for r in group),'total':len(group),
                    'rescues':sum(r['arms']['1.0']['first_token_id']!=r['gold_first_token_id'] and r['arms'][key]['first_token_id']==r['gold_first_token_id'] for r in group),
                    'harms':sum(r['arms']['1.0']['first_token_id']==r['gold_first_token_id'] and r['arms'][key]['first_token_id']!=r['gold_first_token_id'] for r in group)}
                actual={k:counts[k] for k in expected} if kind=='all' else counts['by_kind'][kind]
                assert actual==expected
                if kind in ['all','hungry','sleepy','greeting']:
                    checked[pop].setdefault(key,{})[kind]=expected
    write_json(OUT/'summary.json',{'scores':results['scores'],'independent_raw_count_checks':checked,
        'baseline_semantic_correct':results['baseline_semantic_correct'],'baseline_reply_replays_exact':results['baseline_reply_replays_exact'],
        'native_first_logits_exact':results['native_first_logits_exact'],'parameters_and_buffers_exact':results['parameters_and_buffers_exact'],
        'raw_sha256':results['raw_sha256'],'protocol_sha256':results['protocol_sha256'],'scope':results['scope']})
    print(checked)


if __name__=='__main__':main()
