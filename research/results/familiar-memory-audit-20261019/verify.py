"""Corrected audit v2: original records preserved; memory evidence supplied by exact replays."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from mochi.experiments.terrarium_dialogue import equivalent

PLAN=Path('research/tasks/familiar-exchanges-20261019.json')
ROOT=Path('runs/familiar-exchanges-20261019')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=json.loads(PLAN.read_text())
    tokenizer=AutoTokenizer.from_pretrained(p['ancestor'],local_files_only=True)
    consumed=json.loads(Path(p['consumed_fixture']).read_text())
    fresh=json.loads(Path(p['fresh_fixture']).read_text())
    assert [ep['seed'] for ep in fresh]==p['fresh_seeds']
    assert len(fresh)==24 and Counter(ep['family'] for ep in fresh)=={'body':8,'experience':8,'clarification':8}
    training=[r for path in p['training_rows'] for r in json.loads(Path(path).read_text())]
    assert not set(p['fresh_seeds']) & {r['seed'] for r in training}
    assert not set(p['fresh_seeds']) & {ep['seed'] for ep in consumed}
    for kind,selected in p['selected'].items():
        counts=Counter(r['question'] for r in training if r['kind']==kind)
        if kind=='see':
            counts=Counter({q:n for q,n in counts.items() if 'shape' in q.lower() and ('color' in q.lower() or 'colour' in q.lower())})
        assert [list(v) for v in sorted(counts.items(),key=lambda v:(-v[1],v[0]))[:2]]==selected
    records=list(map(json.loads,(ROOT/'attempts.jsonl').read_text().splitlines()))
    repair_plan=Path('research/tasks/familiar-memory-audit-20261019.json')
    repair=json.loads(repair_plan.read_text())
    supplemental=list(map(json.loads,Path('runs/familiar-memory-audit-20261019/attempts.jsonl').read_text().splitlines()))
    repaired={(r['phase'],r['arm'],r['condition'],r['seed'],r['turn']):r for r in supplemental}
    assert len(repaired)==len(supplemental)==134
    for path,digest in repair['input_sha256'].items():assert sha(path)==digest,path
    repair_receipt=json.loads(Path('runs/familiar-memory-audit-20261019/execution.json').read_text())
    assert repair_receipt['calls']==134 and repair_receipt['memory_bearing_calls']==120 and repair_receipt['empty_controls']==14
    assert repair_receipt['protocol_sha256']==sha(repair_plan) and repair_receipt['seconds']<repair['wall_seconds']
    assert [r['calls'] for r in repair_receipt['receipts']]==[67,67]
    assert all(r['unchanged'] for r in repair_receipt['receipts'])

    def key(r): return (r['phase'],r['arm'],r['condition'],r['seed'],r['turn'])
    index={key(r):r for r in records}
    expected=[]
    metadata={}
    prefix={}
    for phase in ['controls','fresh','repeat']:
        fixture=consumed if phase=='controls' else fresh if phase=='fresh' else fresh[:3]
        for arm in p['heads']:
            for condition in (['original'] if phase=='controls' else ['original','familiar1','familiar2']):
                for ep in fixture:
                    history=[]
                    previous=''
                    for j,t in enumerate(ep['turns']):
                        k=(phase,arm,condition,ep['seed'],j)
                        expected.append(k)
                        q=t['question'] if condition=='original' else p['selected'][t['kind']][int(condition[-1])-1][0]
                        metadata[k]=(t,q,previous)
                        history=(history+tokenizer.encode(f'Caretaker: {q}\nMochi:',add_special_tokens=False))[-p['context_max_tokens']:]
                        prefix[k]=history[:]
                        r=index[k]
                        history=(history+tokenizer.encode(f" {r['generated']}\n",add_special_tokens=False))[-p['context_max_tokens']:]
                        previous=q
    assert list(index)==expected and len(index)==len(records)==1290
    wanted=set();empty_groups=set()
    for r in records:
        k=key(r);t,_,_=metadata[k]
        group=(r['phase'],r['arm'],r['condition'])
        if t['memories']:wanted.add(k)
        elif group not in empty_groups:
            empty_groups.add(group);wanted.add(k)
    assert set(repaired)==wanted

    archives={a:json.loads(Path(path).read_text()) for a,path in p['archives'].items()}

    def check(r):
        k=key(r)
        t,q,prev=metadata[k]
        assert (r['kind'],r['target'],r['current_question'],r['previous_question'])==(t['kind'],t['target'],q,prev)
        assert r['input_token_ids']==prefix[k]
        payload={'observation':t['observation'],'memories':t['memories'],'input_token_ids':prefix[k],
                 'current_question':q,'previous_question':prev}
        assert r['digest']==hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        raw=r['capture']['raw']
        assert len(raw)==1 and r['generated']==(raw[0].split('\n')[0].strip() or '...')
        ids=r['capture']['token_ids'][:]
        assert 1<=len(ids)<=16
        if ids[-1]==tokenizer.eos_token_id:ids.pop()
        assert tokenizer.decode(ids,skip_special_tokens=True).strip()==raw[0]
        assert r['correct']==equivalent(r['generated'],t['target'])
        assert r['capture']['memory']==[], 'Preserve the original missing-capture evidence'
        if t['memories'] or k in repaired:
            replacement=repaired[k]
            assert all(replacement[f]==r[f] for f in ['generated','input_token_ids','current_question','previous_question','digest'])
            assert {**replacement['capture'],'memory':[]}==r['capture']
            assert len(replacement['capture']['memory'])==bool(t['memories'])

        if r['phase']=='controls':
            ep=next(ep for ep in archives[r['arm']] if ep['seed']==r['seed'])
            old=ep['turns'][r['turn']]
            assert all(r[f]==old[f] for f in ['kind','target','generated','correct'])
            assert q==old['question']
        if r['phase']=='repeat':
            if t['memories']:
                assert repaired[k]['capture']['memory']==repaired[('fresh',)+k[1:]]['capture']['memory']
            prior=index[('fresh',)+k[1:]]
            assert all(r[f]==prior[f] for f in r if f!='phase')
        if r['phase']!='controls':
            original=index[r['phase'],r['arm'],'original',r['seed'],r['turn']]
            assert r['capture']['first_inputs']['sensory']==original['capture']['first_inputs']['sensory']
            if t['memories']:
                assert repaired[k]['capture']['memory']==repaired[key(original)]['capture']['memory']


    for r in records:check(r)
    for field in ['input_token_ids','target','correct','current_question','capture']:
        r=deepcopy(records[0])
        if field=='input_token_ids':r[field].append(999)
        elif field=='correct':r[field]=not r[field]
        elif field=='capture':r[field]['raw'][0]+=' tampered'
        else:r[field]+=' tampered'
        try:check(r)
        except AssertionError:pass
        else:raise AssertionError('Tampering accepted: '+field)
    summary={}
    for arm in p['heads']:
        result={}
        for c in ['original','familiar1','familiar2']:
            rows=[index['fresh',arm,c,ep['seed'],j] for ep in fresh for j in range(5)]
            episodes={ep['seed']:all(index['fresh',arm,c,ep['seed'],j]['correct'] for j in range(5)) for ep in fresh}
            original=[index['fresh',arm,'original',ep['seed'],j] for ep in fresh for j in range(5)]
            original_eps={ep['seed']:all(index['fresh',arm,'original',ep['seed'],j]['correct'] for j in range(5)) for ep in fresh}
            result[c]={'correct':sum(r['correct'] for r in rows),'total':120,'complete':sum(episodes.values()),'episodes':24,
                'by_kind':{kind:{'correct':sum(r['correct'] for r in rows if r['kind']==kind),'total':sum(r['kind']==kind for r in rows)} for kind in sorted({r['kind'] for r in rows})},
                'rescues':sum(not a['correct'] and b['correct'] for a,b in zip(original,rows,strict=True)),
                'harms':sum(a['correct'] and not b['correct'] for a,b in zip(original,rows,strict=True)),
                'episode_rescues':sum(not original_eps[s] and episodes[s] for s in episodes),
                'episode_harms':sum(original_eps[s] and not episodes[s] for s in episodes),
                'unique_input_digests':len({r['digest'] for r in rows})}
        summary[arm]=result
    for ep in fresh:
        for c in ['original','familiar1','familiar2']:
            for j in range(5):
                a,b=[index['fresh',arm,c,ep['seed'],j] for arm in p['heads']]
                assert a['capture']['first_inputs']['sensory']==b['capture']['first_inputs']['sensory']
                assert a['capture']['first_inputs']['words']==b['capture']['first_inputs']['words']
                if (a['phase'],a['arm'],a['condition'],a['seed'],a['turn']) in repaired:
                    assert repaired[key(a)]['capture']['memory']==repaired[key(b)]['capture']['memory']

    receipt=json.loads((ROOT/'execution.json').read_text())
    assert receipt['protocol_sha256']==sha(PLAN) and receipt['calls']==1290 and receipt['seconds']<p['wall_seconds']
    assert receipt['prior_parsed_controls']==480 and receipt['clean_repeats']==90
    for repaired_load in repair_receipt['receipts']:
        assert repaired_load['parameter_sha256']==next(r['parameter_sha256'] for r in receipt['receipts'] if r['arm']==repaired_load['arm'])

    for arm in p['heads']:
        loads=[r for r in receipt['receipts'] if r['arm']==arm]
        assert [r['calls'] for r in loads]==[240,360,45]
        assert len({r['parameter_sha256'] for r in loads})==1 and all(r['unchanged'] for r in loads)
    for name,digest in p['input_sha256'].items():assert sha(name)==digest,name
    assert sha(p['reserved_path'])==p['reserved_sha256']
    out=Path('research/results/familiar-exchanges-20261019')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'validation.json').write_text(json.dumps({'calls':1290,'parsed_prior_controls':480,'clean_repeats':90,'tamper_rejections':5,
        'raw_sha256':sha(ROOT/'attempts.jsonl'),'protocol_sha256':sha(PLAN),
        'non_eos_calls':sum(r['capture']['token_ids'][-1]!=tokenizer.eos_token_id for r in records),
        'source_and_reserved_hashes_match':True,'original_audit_failed_missing_memory_capture':True,'supplemental_exact_replays':134,'memory_bearing_replays':120},indent=2)+'\n')
    print(json.dumps({a:{c:{k:v for k,v in d.items() if k!='by_kind'} for c,d in s.items()} for a,s in summary.items()},indent=2))


if __name__=='__main__':main()
