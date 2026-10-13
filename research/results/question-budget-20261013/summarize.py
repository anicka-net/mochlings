"""Recompute all five frozen endpoints and paired doubled-budget score changes."""
from collections import Counter
import json
from pathlib import Path
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_question_budget as budget

ROOT=budget.ROOT;OUT=Path(__file__).parent
plan=json.loads(budget.PLAN.read_text());budget.check(plan)
manifest=json.loads((ROOT/'manifest.json').read_text())
for path,digest in manifest['sha256'].items():assert sha256_file(ROOT/path)==digest,path
summary={'prospective_commit':'b8870cf','manifest':manifest,'models':{},'paired_budget_changes':{},'reserved_evaluated':False,'promoted':False}
for label,folder in [('parent','parent'),('embedding-2048','embedding-2048'),('contextual-2048','contextual-2048'),('embedding-4096','embedding'),('contextual-4096','contextual')]:
 root=ROOT/folder;reported=json.loads((root/'results.json').read_text());scores={}
 for fixture in ['fresh','original','cold']:
  episodes=json.loads((root/f'{fixture}-transcripts.json').read_text());turns=[t for e in episodes for t in e['turns']]
  counts={'correct':sum(t['correct'] for t in turns),'total':len(turns),'complete':sum(e['correct'] for e in episodes),'episodes':len(episodes),
   'by_kind':{k:{'correct':sum(t['correct'] for t in turns if t['kind']==k),'total':sum(t['kind']==k for t in turns)} for k in reported[fixture]['by_kind']}}
  assert counts['correct']/len(turns)==reported[fixture]['turn_rate']
  assert counts['complete']/len(episodes)==reported[fixture]['episode_rate'];scores[fixture]=counts
 warm=json.loads((root/'warm-transcripts.json').read_text());scores['warm_hi']={'correct':sum(t['correct'] for t in warm),'total':len(warm)}
 assert scores['warm_hi']['correct']==reported['warm_hi_correct']
 scores['gates']={'fresh_turns':reported['fresh']['turn_rate']>=.9,'fresh_exchanges':reported['fresh']['episode_rate']>=.8,
  'fresh_kinds':all(v>=(.95 if k=='greeting' else .8) for k,v in reported['fresh']['by_kind'].items()),
  'original':scores['original']['correct']==120 and scores['original']['complete']==24,'warm_hi':scores['warm_hi']['correct']==48,
  'cold_turns':reported['cold']['turn_rate']>=.9,'cold_kinds':all(v>=.8 for v in reported['cold']['by_kind'].values())}
 scores['benchmark']=json.loads((root/'benchmark.json').read_text())
 if label.endswith('4096'):
  receipt=json.loads((root/'training.json').read_text());replay=json.loads((root/'replay-receipt.json').read_text())
  assert receipt['steps']==4096 and receipt['seconds']<=plan['wall_seconds_per_arm'] and replay['prefix_loss_trace_exact']
  assert receipt['frozen_parameters_exact'];scores['gates']['preservation']=True
  scores['candidate_sha256']=receipt['candidate_sha256'];scores['training_seconds']=receipt['seconds'];scores['replay']=replay
  reduced={k:v for k,v in receipt.items() if k!='losses'}
  reduced['loss_summary']={'last':receipt['losses'][-1],'last128_mean':sum(receipt['losses'][-128:])/128}
  (OUT/f'{folder}-training-receipt.json').write_text(json.dumps(reduced,indent=2)+'\n')
 summary['models'][label]=scores
for arm in plan['arms']:
 pairs=[]
 for fixture in ['fresh','original','cold']:
  before=json.loads((ROOT/f'{arm}-2048'/f'{fixture}-transcripts.json').read_text());after=json.loads((ROOT/arm/f'{fixture}-transcripts.json').read_text())
  paired=[(a,b) for x,y in zip(before,after,strict=True) for a,b in zip(x['turns'],y['turns'],strict=True)]
  summary['paired_budget_changes'].setdefault(arm,{})[fixture]={'rescues':sum(not a['correct'] and b['correct'] for a,b in paired),'harms':sum(a['correct'] and not b['correct'] for a,b in paired)}
for name,file in [('rehearsal','schedule.json'),('contrast','contrast-schedule.json')]:
 batches=json.loads((ROOT/file).read_text());old=json.loads((Path(plan['previous_root'])/file).read_text())
 assert batches[:2048]==old
 counts=Counter(i for b in batches for i in b);assert set(counts)==set(range(manifest[name+'_rows']))
 summary[name+'_presentations']={'total':sum(counts.values()),'distinct':len(counts),'minimum_per_row':min(counts.values()),'prefix_exact':True}
summary['response_presentations_per_arm']=131072
summary['paired_scope']='Paired worlds; generated earlier replies may diverge. Not identical-prefix causal interventions.'
assert json.loads((ROOT/'embedding/training.json').read_text())['raw_language_losses']==json.loads((ROOT/'contextual/training.json').read_text())['raw_language_losses']
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print({a:{k:(v[k]['correct'],v[k].get('complete')) for k in ['fresh','original','cold','warm_hi']} for a,v in summary['models'].items()})
