"""Recompute complete paired-arm metrics and immutable data/schedule accounting."""
import json
from collections import Counter
from pathlib import Path
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_question_encoding as experiment

ROOT=experiment.ROOT
OUT=Path(__file__).parent
plan=json.loads(experiment.PLAN.read_text());experiment.check(plan)
manifest=json.loads((ROOT/'manifest.json').read_text())
summary={'prospective_commit':'e56442b','manifest':manifest,'arms':{},'reserved_evaluated':False,'promoted':False}
for arm in ['parent','embedding','contextual']:
    root=ROOT/arm;reported=json.loads((root/'results.json').read_text());scores={}
    for fixture in ['fresh','original','cold']:
        episodes=json.loads((root/f'{fixture}-transcripts.json').read_text());turns=[t for e in episodes for t in e['turns']]
        scores[fixture]={'correct':sum(t['correct'] for t in turns),'total':len(turns),
            'complete':sum(e['correct'] for e in episodes),'episodes':len(episodes),
            'by_kind':{k:{'correct':sum(t['correct'] for t in turns if t['kind']==k),
                          'total':sum(t['kind']==k for t in turns)} for k in reported[fixture]['by_kind']}}
        assert scores[fixture]['correct']/len(turns)==reported[fixture]['turn_rate']
        assert scores[fixture]['complete']/len(episodes)==reported[fixture]['episode_rate']
    warm=json.loads((root/'warm-transcripts.json').read_text());scores['warm_hi']={'correct':sum(t['correct'] for t in warm),'total':len(warm)}
    assert scores['warm_hi']['correct']==reported['warm_hi_correct']
    scores['gates']={'fresh_turns':reported['fresh']['turn_rate']>=.9,'fresh_exchanges':reported['fresh']['episode_rate']>=.8,
        'fresh_kinds':all(v>=(.95 if k=='greeting' else .8) for k,v in reported['fresh']['by_kind'].items()),
        'original':scores['original']['correct']==120 and scores['original']['complete']==24,
        'warm_hi':scores['warm_hi']['correct']==48,'cold_turns':reported['cold']['turn_rate']>=.9,
        'cold_kinds':all(v>=.8 for v in reported['cold']['by_kind'].values())}
    scores['benchmark']=json.loads((root/'benchmark.json').read_text())
    if arm!='parent':
        receipt=json.loads((root/'training.json').read_text());assert receipt['steps']==plan['steps'] and receipt['seconds']<=plan['wall_seconds_per_arm']
        assert receipt['frozen_parameters_exact'] and receipt['motor_cases']==24
        scores['candidate_sha256']=receipt['candidate_sha256'];scores['training_seconds']=receipt['seconds']
        scores['gates']['preservation']=True
        reduced={k:v for k,v in receipt.items() if k!='losses'}
        reduced['loss_summary']={'first':receipt['losses'][0],'last':receipt['losses'][-1],
            'last128_mean':sum(receipt['losses'][-128:])/128,'minimum':min(receipt['losses'])}
        (OUT/f'{arm}-training-receipt.json').write_text(json.dumps(reduced,indent=2)+'\n')
    summary['arms'][arm]=scores
for name,file in [('rehearsal','schedule.json'),('contrast','contrast-schedule.json')]:
    batches=json.loads((ROOT/file).read_text());flat=[i for b in batches for i in b]
    n=manifest[name+'_rows'];assert set(flat)==set(range(n))
    summary[name+'_presentations']={'total':len(flat),'distinct':len(set(flat)),'minimum_per_row':min(Counter(flat).values())}
summary['presentations_per_arm']=plan['steps']*(plan['batch_rehearsal']+plan['batch_contrast'])
left=json.loads((ROOT/'embedding/fresh-transcripts.json').read_text());right=json.loads((ROOT/'contextual/fresh-transcripts.json').read_text())
pairs=[(a,b) for x,y in zip(left,right,strict=True) for a,b in zip(x['turns'],y['turns'],strict=True)]
summary['paired_world_changes']={'rescues':sum(not a['correct'] and b['correct'] for a,b in pairs),
    'harms':sum(a['correct'] and not b['correct'] for a,b in pairs),
    'scope':'Matched worlds; generated earlier replies may diverge, not identical-prefix interventions.'}
assert json.loads((ROOT/'embedding/training.json').read_text())['raw_language_losses']==json.loads((ROOT/'contextual/training.json').read_text())['raw_language_losses']
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print({a:{k:(x[k]['correct'],x[k].get('complete')) for k in ['fresh','original','cold','warm_hi']} for a,x in summary['arms'].items()})
