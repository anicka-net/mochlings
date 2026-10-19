"""Independent source-selection, exact-prefix and grading audit."""
import hashlib
import json
from pathlib import Path
from copy import deepcopy
from transformers import AutoTokenizer
from mochi.experiments.terrarium_dialogue import equivalent

PLAN=Path('research/tasks/why-supporting-rows-20261019.json')
ROOT=Path('runs/why-supporting-rows-20261019')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=json.loads(PLAN.read_text());original=json.loads(Path(p['exchange_plan']).read_text())
    tokenizer=AutoTokenizer.from_pretrained(original['ancestor'],local_files_only=True)
    cases=json.loads(Path(p['support_profile']).read_text())['cases']
    strata={(r['question'],r['previous_question'],r['target'],*r['hungry_sleepy']) for r in cases}
    sources={name:json.loads(Path(name).read_text()) for name in original['training_rows']}
    selected=[]
    for name,rows in sources.items():
        for j,r in enumerate(rows):
            b=r['observation']['body_state']
            if r['kind']=='why' and (r['question'],r['previous_question'],r['target'],b['hunger']>=.35,b['fatigue']>=.85) in strata:
                selected.append([name,j])
    assert selected==p['selection'] and len(selected)==40
    records=list(map(json.loads,(ROOT/'attempts.jsonl').read_text().splitlines()))
    index={(r['phase'],r['arm'],r['source'],r['index']):r for r in records}
    expected=[(phase,arm,name,j) for phase in ['initial','repeat'] for arm in original['heads'] for name,j in selected]
    assert list(index)==expected and len(index)==len(records)==160
    def check(r):
        source=sources[r['source']][r['index']]
        assert all(r[k]==source[k] for k in ['seed','question','previous_question','target'])
        assert r['input_token_ids']==source['text_ids'] and not source['memories']
        assert r['generated']==(r['raw'].split('\n')[0].strip() or '...')
        assert r['correct']==equivalent(r['generated'],r['target'])
        ids=r['capture']['token_ids'][:];assert 1<=len(ids)<=16
        if ids[-1]==tokenizer.eos_token_id:ids.pop()
        assert tokenizer.decode(ids,skip_special_tokens=True).strip()==r['raw']
        if r['phase']=='repeat':
            old=index['initial',r['arm'],r['source'],r['index']]
            assert all(r[k]==old[k] for k in r if k!='phase')
    for r in records:check(r)
    for field in ['input_token_ids','previous_question','target','correct','raw']:
        r=deepcopy(records[0])
        if field=='input_token_ids':r[field].append(999)
        elif field=='correct':r[field]=not r[field]
        else:r[field]+=' tampered'
        try:check(r)
        except AssertionError:pass
        else:raise AssertionError('Tampering accepted: '+field)
    summary={}
    for arm in original['heads']:
        rows=[r for r in records if r['phase']=='initial' and r['arm']==arm]
        summary[arm]={'correct':sum(r['correct'] for r in rows),'total':40,
            'unique_serialized_inputs':len({json.dumps({k:sources[r['source']][r['index']][k] for k in ['observation','memories','text_ids','question','previous_question']},sort_keys=True) for r in rows}),
            'incorrect':[{'source':r['source'],'index':r['index'],'target':r['target'],'generated':r['generated']} for r in rows if not r['correct']]}
    for name,j in selected:
        a,b=[index['initial',arm,name,j] for arm in original['heads']]
        assert a['capture']['first_inputs']==b['capture']['first_inputs']
    receipt=json.loads((ROOT/'execution.json').read_text())
    assert receipt['calls']==160 and receipt['clean_repeats']==80 and receipt['protocol_sha256']==sha(PLAN)
    assert receipt['seconds']<p['wall_seconds'] and len(receipt['receipts'])==4
    for arm in original['heads']:
        loads=[r for r in receipt['receipts'] if r['arm']==arm]
        assert len(loads)==2 and all(r['calls']==40 and r['unchanged'] for r in loads)
        assert len({r['parameter_sha256'] for r in loads})==1
    for name,digest in p['input_sha256'].items():assert sha(name)==digest,name
    assert sha(original['reserved_path'])==original['reserved_sha256']
    out=Path(__file__).parent
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'validation.json').write_text(json.dumps({'calls':160,'clean_repeats':80,'tamper_rejections':5,'source_and_reserved_hashes_match':True,
        'raw_sha256':sha(ROOT/'attempts.jsonl'),'protocol_sha256':sha(PLAN),
        'non_eos_calls':sum(r['capture']['token_ids'][-1]!=tokenizer.eos_token_id for r in records)},indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
