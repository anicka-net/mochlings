"""Independent observed-input factorial and source-pair selection audit."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer
from mochi.experiments.terrarium_dialogue import equivalent

PLAN=Path('research/tasks/why-input-factorial-20261019.json')
ROOT=Path('runs/why-input-factorial-20261019')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=json.loads(PLAN.read_text());original=json.loads(Path(p['exchange_plan']).read_text())
    tokenizer=AutoTokenizer.from_pretrained(original['ancestor'],local_files_only=True)
    sources={name:json.loads(Path(name).read_text()) for name in original['training_rows']}
    profile=json.loads(Path(p['support_profile']).read_text())
    selection=json.loads(Path(p['support_plan']).read_text())['selection'];pairs=[]
    for case in profile['cases']:
        candidates=[]
        for name,j in selection:
            r=sources[name][j];b=r['observation']['body_state']
            if (r['question'],r['previous_question'],r['target'],b['hunger']>=.35,b['fatigue']>=.85)==(case['question'],case['previous_question'],case['target'],*case['hungry_sleepy']):candidates.append((name,j))
        if candidates:
            name,j=min(candidates)
            pairs.append({k:case[k] for k in ['condition','seed','turn']}|{'source':name,'index':j})
    assert pairs==p['pairs'] and len(pairs)==23
    old={(r['arm'],r['condition'],r['seed'],r['turn']):r for r in map(json.loads,Path(p['fresh_attempts']).read_text().splitlines()) if r['phase']=='fresh'}
    trained={(r['arm'],r['source'],r['index']):r for r in map(json.loads,Path(p['source_attempts']).read_text().splitlines()) if r['phase']=='initial'}
    rows=list(map(json.loads,(ROOT/'attempts.jsonl').read_text().splitlines()))
    def key(r):return (r['phase'],r['arm'],r['condition'],r['seed'],r['turn'],r['cell'])
    index={key(r):r for r in rows}
    expected=[(phase,arm,pair['condition'],pair['seed'],pair['turn'],cell) for phase in ['controls','mixed','repeat'] for arm in original['heads'] for pair in pairs for cell in (['SS','NN'] if phase=='controls' else ['SN','NS'] if phase=='mixed' else ['SS','NN','SN','NS'])]
    assert list(index)==expected and len(index)==len(rows)==368
    pair_index={(r['condition'],r['seed'],r['turn']):r for r in pairs}
    def check(r):
        pair=pair_index[r['condition'],r['seed'],r['turn']];source=sources[pair['source']][pair['index']]
        old_new=old[r['arm'],r['condition'],r['seed'],r['turn']]
        old_source=trained[r['arm'],pair['source'],pair['index']]
        assert r['source']==pair['source'] and r['index']==pair['index'] and r['target']==source['target']
        assert r['used_seed']==(source['seed'] if r['cell']=='SS' else r['seed'])
        assert r['input_token_ids']==(source['text_ids'] if r['cell'][1]=='S' else old_new['input_token_ids'])
        capture=r['capture'];assert len(capture['raw'])==1 and capture['memory']==[]
        raw=capture['raw'][0];assert r['generated']==(raw.split('\n')[0].strip() or '...')
        assert r['correct']==equivalent(r['generated'],r['target'])
        ids=capture['token_ids'][:];assert 1<=len(ids)<=16
        if ids[-1]==tokenizer.eos_token_id:ids.pop()
        assert tokenizer.decode(ids,skip_special_tokens=True).strip()==raw
        if r['cell']=='SS':
            assert r['generated']==old_source['generated'] and capture=={'raw':[old_source['raw']],**old_source['capture'],'memory':[]}
        if r['cell']=='NN':assert all(r[k]==old_new[k] for k in ['generated','correct','capture','input_token_ids','target'])
        sensory_source=old_source if r['cell'][0]=='S' else old_new
        assert capture['first_inputs']['sensory']==sensory_source['capture']['first_inputs']['sensory']
        assert capture['first_inputs']['words']==old_new['capture']['first_inputs']['words']==old_source['capture']['first_inputs']['words']
        if r['phase']=='repeat':
            prior=index['controls' if r['cell'] in ['SS','NN'] else 'mixed',*key(r)[1:]]
            assert all(r[k]==prior[k] for k in r if k!='phase')
    for row in rows:check(row)
    for field in ['input_token_ids','used_seed','target','correct','capture']:
        row=deepcopy(rows[0])
        if field=='input_token_ids':row[field].append(999)
        elif field=='used_seed':row[field]+=1
        elif field=='correct':row[field]=not row[field]
        elif field=='capture':row[field]['raw'][0]+=' tampered'
        else:row[field]+=' tampered'
        try:check(row)
        except AssertionError:pass
        else:raise AssertionError('Tampering accepted: '+field)
    summary={}
    for arm in original['heads']:
        summary[arm]={'total':23,'correct':{},'paired_to_NN':{}}
        for cell in ['SS','NN','SN','NS']:
            chosen=[index['controls' if cell in ['SS','NN'] else 'mixed',arm,pair['condition'],pair['seed'],pair['turn'],cell] for pair in pairs]
            base=[index['controls',arm,pair['condition'],pair['seed'],pair['turn'],'NN'] for pair in pairs]
            summary[arm]['correct'][cell]=sum(r['correct'] for r in chosen)
            summary[arm]['paired_to_NN'][cell]={'rescues':sum(not a['correct'] and b['correct'] for a,b in zip(base,chosen,strict=True)),
                'harms':sum(a['correct'] and not b['correct'] for a,b in zip(base,chosen,strict=True))}
    receipt=json.loads((ROOT/'execution.json').read_text())
    assert receipt['calls']==368 and receipt['exact_prior_controls']==92 and receipt['clean_repeats']==184
    assert receipt['protocol_sha256']==sha(PLAN) and receipt['seconds']<p['wall_seconds'] and len(receipt['receipts'])==6
    for arm in original['heads']:
        loads=[r for r in receipt['receipts'] if r['arm']==arm]
        assert [r['calls'] for r in loads]==[46,46,92] and all(r['unchanged'] for r in loads)
        assert len({r['parameter_sha256'] for r in loads})==1
    for name,digest in p['input_sha256'].items():assert sha(name)==digest,name
    assert sha(original['reserved_path'])==original['reserved_sha256']
    out=Path(__file__).parent
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'validation.json').write_text(json.dumps({'calls':368,'exact_prior_controls':92,'clean_repeats':184,'tamper_rejections':5,
        'raw_sha256':sha(ROOT/'attempts.jsonl'),'protocol_sha256':sha(PLAN),'source_and_reserved_hashes_match':True,
        'non_eos_calls':sum(r['capture']['token_ids'][-1]!=tokenizer.eos_token_id for r in rows)},indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
