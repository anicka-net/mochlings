"""Recount the unchanged exploratory gate without model calls or new grading."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from mochi.experiments.terrarium_dialogue import equivalent

HERE=Path(__file__).parent;ROOT=Path('runs/action-history-coverage-20261019')
p=json.loads(Path('research/tasks/action-history-coverage-20261019.json').read_text())
lock=json.loads(Path(p['fit_lock']).read_text())
assert lock['protocol_sha256']==hashlib.sha256(Path('research/tasks/action-history-coverage-20261019.json').read_bytes()).hexdigest()
assert lock['manifest_sha256']==hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest()
for f,h in json.loads((ROOT/'manifest.json').read_text())['sha256'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
fitted=json.loads((HERE/'verification-fit.json').read_text())
assert all(a['qualification'] for a in fitted['arms'].values())
fixture=json.loads((ROOT/'development.json').read_text());original=json.loads(Path(p['original_fixture']).read_text())
assert [e['seed'] for e in fixture]==p['development_seeds'] and len(fixture)==48
output={}
for arm in ['baseline']+p['arms']:
    summary={};inputs={}
    saved=json.loads((ROOT/arm/'results.json').read_text())
    for scope in ['fresh','cold','original']:
        path=ROOT/arm/f'{scope}-transcripts.json';episodes=json.loads(path.read_text());inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        expected=fixture if scope=='fresh' else original if scope=='original' else [dict(seed=e['seed'],family=e['family'],turns=[dict(t,target='Why what?' if t['kind']=='why' else t['target'])]) for e in fixture for t in e['turns']]
        assert len(episodes)==len(expected)
        correct,total=Counter(),Counter();complete=0
        for ep,ref in zip(episodes,expected,strict=True):
            assert (ep['seed'],ep['family'])==(ref['seed'],ref['family']) and len(ep['turns'])==len(ref['turns'])
            flags=[]
            for t,r in zip(ep['turns'],ref['turns'],strict=True):
                assert all(t[k]==r[k] for k in ['question','target','kind'])
                good=equivalent(t['generated'],r['target']);assert t['correct']==good
                flags.append(good);correct[t['kind']]+=good;total[t['kind']]+=1
            assert ep['correct']==all(flags);complete+=all(flags)
        turns=sum(total.values());n=sum(correct.values());rates={k:correct[k]/total[k] for k in total}
        assert saved[scope]['turn_rate']==n/turns and saved[scope]['episode_rate']==complete/len(episodes) and saved[scope]['by_kind']==rates
        summary[scope]={'correct':n,'turns':turns,'complete':complete,'episodes':len(episodes),'by_kind':{k:{'correct':correct[k],'total':total[k]} for k in sorted(total)}}
    warm=json.loads((ROOT/arm/'warm-transcripts.json').read_text());assert len(warm)==48
    assert [r['seed'] for r in warm]==p['development_seeds']
    for r in warm:assert r['current_question']=='Hi!' and r['correct']==equivalent(r['generated'],'Hi!')
    summary['warm_hi_correct']=sum(r['correct'] for r in warm);assert summary['warm_hi_correct']==saved['warm_hi_correct']
    f,c,o=summary['fresh'],summary['cold'],summary['original'];criteria=p['criteria']
    rates={k:v['correct']/v['total'] for k,v in f['by_kind'].items()}
    fresh_pass=f['correct']/f['turns']>=criteria['turn_rate'] and f['complete']/f['episodes']>=criteria['episode_rate'] and rates['greeting']>=criteria['greeting_rate'] and all(v>=criteria['every_other_kind'] for k,v in rates.items() if k!='greeting')
    cold_pass=c['correct']/c['turns']>=.9 and all(v['correct']/v['total']>=.8 for v in c['by_kind'].values())
    original_pass=o['correct']==o['turns'] and o['complete']==o['episodes']
    benchmark=json.loads((ROOT/arm/'benchmark.json').read_text());assert benchmark['threads']==2 and benchmark['device']=='cpu'
    summary['gate']={'fresh':fresh_pass,'cold':cold_pass,'original':original_pass,'warm_hi':summary['warm_hi_correct']==48,
                     'all':fresh_pass and cold_pass and original_pass and summary['warm_hi_correct']==48}
    summary['cpu_fixed_input_median']=benchmark['fixed_input_forward_median'];summary['input_sha256']=inputs
    output[arm]=summary
result={'arms':output,'reserved_scored':False,'scope':'First exploratory92000 fixture now consumed; no formal confirmation/promotion.'}
(HERE/'score-recount.json').write_text(json.dumps(result,indent=2)+'\n')
for arm,r in output.items():print(arm,r['fresh']['correct'],r['fresh']['complete'],r['cold']['correct'],r['gate'])
