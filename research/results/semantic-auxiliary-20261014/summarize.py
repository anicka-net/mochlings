"""Recompute all dialogue gates from archived raw episode outcomes."""
import json
from collections import defaultdict
from pathlib import Path
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_semantic_auxiliary as ex


def main():
    plan=json.loads(ex.PLAN.read_text());summary={}
    for name,sub in [('initial','initial'),('native','native'),('learned','semantic/embedding'),('fixed','../semantic-fixed-20261014/semantic/embedding')]:
        root=ex.ROOT/sub;r={'results':json.loads((root/'results.json').read_text())}
        for scope in ['fresh','original','cold']:
            eps=json.loads((root/f'{scope}-transcripts.json').read_text());turns=[t for e in eps for t in e['turns']]
            counts={'correct':sum(t['correct'] for t in turns),'total':len(turns),'episodes_correct':sum(all(t['correct'] for t in e['turns']) for e in eps),'episodes_total':len(eps)}
            assert abs(counts['correct']/counts['total']-r['results'][scope]['turn_rate'])<1e-12
            assert abs(counts['episodes_correct']/counts['episodes_total']-r['results'][scope]['episode_rate'])<1e-12
            kinds=defaultdict(list)
            for turn in turns:kinds[turn['kind']].append(bool(turn['correct']))
            counts['by_kind']={k:{'correct':sum(v),'total':len(v)} for k,v in kinds.items()}
            assert {k:v['correct']/v['total'] for k,v in counts['by_kind'].items()}==r['results'][scope]['by_kind']
            r[scope]=counts
        warm=json.loads((root/'warm-transcripts.json').read_text())
        assert len(warm)==48 and sum(t['correct'] for t in warm)==r['results']['warm_hi_correct']
        c=plan['criteria']
        r['gates']={'fresh_turns':r['fresh']['correct']>=216,'complete_episodes':r['fresh']['episodes_correct']>=39,
            'fresh_per_kind':all(v>=(c['greeting_rate'] if k=='greeting' else c['every_other_kind']) for k,v in r['results']['fresh']['by_kind'].items()),
            'original_turns':r['original']['correct']==r['original']['total']==120,'original_episodes':r['original']['episodes_correct']==r['original']['episodes_total']==24,
            'warm_hi':r['results']['warm_hi_correct']==48,'cold_turns':r['cold']['correct']>=216,
            'cold_per_kind':all(v>=.8 for v in r['results']['cold']['by_kind'].values())}
        r['all_dialogue_gates_pass']=all(r['gates'].values())
        assert r['results']['reserved_evaluated'] is False
        summary[name]=r
    paired={}
    for scope in ['fresh','original','cold']:
        paths=[ex.ROOT/sub/f'{scope}-transcripts.json' for sub in ['native','semantic/embedding']]
        left,right=[[t for e in json.loads(p.read_text()) for t in e['turns']] for p in paths]
        assert len(left)==len(right)
        changes=[]
        for index,(a,b) in enumerate(zip(left,right,strict=True)):
            assert a['question']==b['question'] and a['target']==b['target']
            if a['generated']!=b['generated']:
                changes.append({'flat_turn':index,'kind':a['kind'],'question':a['question'],'target':a['target'],'native':a['generated'],'learned':b['generated'],'native_correct':a['correct'],'binding_correct':b['correct']})
        paired[scope]={'rescues':sum(not a['correct'] and b['correct'] for a,b in zip(left,right,strict=True)),
            'harms':sum(a['correct'] and not b['correct'] for a,b in zip(left,right,strict=True)), 'changed_replies':changes}
    Path(__file__).with_name('paired-changes.json').write_text(json.dumps({'comparisons':paired,'scope':'Same fixture/endpoints; preceding generated history may differ. Descriptive pairing, not matched-prefix causal replay.'},indent=2)+'\n')
    assert sha256_file(Path(plan['reserved_path']))==plan['reserved_sha256']
    Path(__file__).with_name('summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print({k:{n:v[n] for n in ['fresh','cold','all_dialogue_gates_pass']} for k,v in summary.items()})


if __name__=='__main__':main()
