"""Recompute all dialogue gates from archived raw episode outcomes."""
import json
from pathlib import Path
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_body_coordinates as ex


def main():
    plan=json.loads(ex.PLAN.read_text());summary={}
    for name,sub in [('initial','control'),('native','native/embedding'),('centered','centered/embedding')]:
        root=ex.ROOT/sub;r={'results':json.loads((root/'results.json').read_text())}
        for scope in ['fresh','original','cold']:
            eps=json.loads((root/f'{scope}-transcripts.json').read_text());turns=[t for e in eps for t in e['turns']]
            counts={'correct':sum(t['correct'] for t in turns),'total':len(turns),'episodes_correct':sum(all(t['correct'] for t in e['turns']) for e in eps),'episodes_total':len(eps)}
            assert abs(counts['correct']/counts['total']-r['results'][scope]['turn_rate'])<1e-12
            assert abs(counts['episodes_correct']/counts['episodes_total']-r['results'][scope]['episode_rate'])<1e-12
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
    assert sha256_file(Path(plan['reserved_path']))==plan['reserved_sha256']
    Path(__file__).with_name('summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print({k:{n:v[n] for n in ['fresh','cold','all_dialogue_gates_pass']} for k,v in summary.items()})


if __name__=='__main__':main()
