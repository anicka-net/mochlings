"""Independent prefix reconstruction and paired local-history Why audit."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer
from mochi.experiments.terrarium_dialogue import equivalent

PLAN=Path('research/tasks/why-local-history-20261019.json')
ROOT=Path('runs/why-local-history-20261019')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=json.loads(PLAN.read_text());original=json.loads(Path(p['exchange_plan']).read_text())
    tokenizer=AutoTokenizer.from_pretrained(original['ancestor'],local_files_only=True)
    fixture=json.loads(Path(original['fresh_fixture']).read_text())
    cases={(ep['seed'],j):(ep,t) for ep in fixture for j,t in enumerate(ep['turns']) if t['kind']=='why'}
    assert len(cases)==16
    old={(r['arm'],r['condition'],r['seed'],r['turn']):r for r in map(json.loads,Path(p['prior_attempts']).read_text().splitlines()) if r['phase']=='fresh'}
    records=list(map(json.loads,(ROOT/'attempts.jsonl').read_text().splitlines()))
    def key(r):return (r['phase'],r['arm'],r['condition'],r['seed'],r['turn'],r['history'])
    index={key(r):r for r in records}
    expected=[(phase,arm,c,seed,j,h) for phase in ['controls','local','repeat'] for arm in original['heads']
              for c in ['original','familiar1','familiar2'] for seed,j in cases
              for h in (['full'] if phase=='controls' else ['local'] if phase=='local' else ['full','local'])]
    assert list(index)==expected and len(index)==len(records)==384

    def check(r):
        arm,c,seed,j,h=r['arm'],r['condition'],r['seed'],r['turn'],r['history']
        ep,t=cases[seed,j]
        current=old[arm,c,seed,j];previous=old[arm,c,seed,j-1]
        assert r['current_question']==current['current_question'] and r['previous_question']==previous['current_question']
        assert r['target']==t['target'] and r['correct']==equivalent(r['generated'],t['target'])
        assert r['previous_reply_correct']==previous['correct'] and not t['memories']
        context=[]
        for k in range(0 if h=='full' else j-1,j+1):
            turn=old[arm,c,seed,k]
            context=(context+tokenizer.encode(f"Caretaker: {turn['current_question']}\nMochi:",add_special_tokens=False))[-128:]
            if k<j:context=(context+tokenizer.encode(f" {turn['generated']}\n",add_special_tokens=False))[-128:]
        assert context==r['input_token_ids']
        payload={'observation':t['observation'],'memories':t['memories'],'input_token_ids':context,
                 'current_question':r['current_question'],'previous_question':r['previous_question']}
        assert r['digest']==hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        capture=r['capture'];assert len(capture['raw'])==1 and capture['memory']==[]
        raw=capture['raw'][0];assert r['generated']==(raw.split('\n')[0].strip() or '...')
        ids=capture['token_ids'][:];assert 1<=len(ids)<=16
        if ids[-1]==tokenizer.eos_token_id:ids.pop()
        assert tokenizer.decode(ids,skip_special_tokens=True).strip()==raw
        assert all(capture['first_inputs'][k]==current['capture']['first_inputs'][k] for k in ['sensory','words'])
        if h=='full' or j==1:
            assert all(r[k]==current[k] for k in ['generated','capture','input_token_ids','digest','correct'])
        if r['phase']=='repeat':
            reference=index['controls' if h=='full' else 'local',arm,c,seed,j,h]
            assert all(r[k]==reference[k] for k in r if k not in ['phase','seconds'])

    for r in records:check(r)
    for field in ['input_token_ids','previous_question','target','correct','capture']:
        r=deepcopy(records[0])
        if field=='input_token_ids':r[field].append(999)
        elif field=='correct':r[field]=not r[field]
        elif field=='capture':r[field]['raw'][0]+=' tampered'
        else:r[field]+=' tampered'
        try:check(r)
        except AssertionError:pass
        else:raise AssertionError('Tampering accepted: '+field)
    summary={}
    changes=[]
    for arm in original['heads']:
        summary[arm]={}
        for c in ['original','familiar1','familiar2']:
            pairs=[(index['controls',arm,c,seed,j,'full'],index['local',arm,c,seed,j,'local']) for seed,j in cases]
            summary[arm][c]={'total':16,'full_correct':sum(a['correct'] for a,b in pairs),'local_correct':sum(b['correct'] for a,b in pairs),
                'rescues':sum(not a['correct'] and b['correct'] for a,b in pairs),'harms':sum(a['correct'] and not b['correct'] for a,b in pairs),
                'prior_correct_total':sum(a['previous_reply_correct'] for a,b in pairs),
                'prior_correct_full':sum(a['correct'] and a['previous_reply_correct'] for a,b in pairs),
                'prior_correct_local':sum(b['correct'] and a['previous_reply_correct'] for a,b in pairs)}
            for a,b in pairs:
                if a['generated']!=b['generated']:
                    changes.append({'arm':arm,'condition':c,'seed':a['seed'],'turn':a['turn'],'target':a['target'],
                                    'full':a['generated'],'local':b['generated'],'full_correct':a['correct'],'local_correct':b['correct'],
                                    'previous_reply_correct':a['previous_reply_correct']})
    receipt=json.loads((ROOT/'execution.json').read_text())
    assert receipt['calls']==384 and receipt['prior_exact_controls']==96 and receipt['clean_repeats']==192
    assert receipt['protocol_sha256']==sha(PLAN) and receipt['seconds']<p['wall_seconds']
    assert len(receipt['receipts'])==6
    for arm in original['heads']:
        loads=[r for r in receipt['receipts'] if r['arm']==arm]
        assert [r['calls'] for r in loads]==[48,48,96]
        assert len({r['parameter_sha256'] for r in loads})==1 and all(r['unchanged'] for r in loads)
    for path,digest in p['input_sha256'].items():assert sha(path)==digest,path
    assert sha(original['reserved_path'])==original['reserved_sha256']
    out=Path(__file__).parent
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'changes.json').write_text(json.dumps(changes,indent=2)+'\n')
    (out/'validation.json').write_text(json.dumps({'calls':384,'exact_prior_controls':96,'clean_repeats':192,'tamper_rejections':5,
        'raw_sha256':sha(ROOT/'attempts.jsonl'),'protocol_sha256':sha(PLAN),'source_and_reserved_hashes_match':True,
        'identity_prefix_controls':sum(r['turn']==1 and r['history']=='local' and r['phase']=='local' for r in records),
        'non_eos_calls':sum(r['capture']['token_ids'][-1]!=tokenizer.eos_token_id for r in records)},indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
