"""Recompute pilot counts, gates and provenance from local frozen receipts."""
from pathlib import Path
import hashlib
import json
import statistics

ROOT=Path('runs/speech-adapter-20261012')
OUT=Path(__file__).parent
PLAN=Path('research/tasks/speech-adapter-plan-20261012.json')
plan=json.loads(PLAN.read_text())
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(Path(plan['reserved_path']))==plan['reserved_sha256']
assert sha(ROOT/'executed-source.py')==read(ROOT/'manifest.json')['source_sha256']
summary={'source_plan_commit':'d0b6129','plan_sha256':sha(PLAN),'arms':{},'reserved_evaluated':False}
for name in ['parent','readout','attention']:
    root=ROOT/name
    results=read(root/'results.json')
    arm={}
    for fixture in ['fresh','original','cold']:
        eps=read(root/f'{fixture}-transcripts.json')
        turns=[t for e in eps for t in e['turns']]
        arm[fixture]={'correct_turns':sum(t['correct'] for t in turns),'turns':len(turns),
                      'complete_episodes':sum(e['correct'] for e in eps),'episodes':len(eps),
                      'by_kind':{k:{'correct':sum(t['correct'] for t in turns if t['kind']==k),'total':sum(t['kind']==k for t in turns)} for k in results[fixture]['by_kind']}}
        assert arm[fixture]['correct_turns']/len(turns)==results[fixture]['turn_rate']
        assert arm[fixture]['complete_episodes']/len(eps)==results[fixture]['episode_rate']
    arm['warm_hi_correct']=results['warm_hi_correct']
    arm['warm_hi_total']=48
    arm['fixed_input_forward_median']=read(root/'benchmark.json')['fixed_input_forward_median']
    arm['generated_training_turn_median']=statistics.median(read(root/'benchmark.json')['training_fixture_generated_turn_seconds'])
    gates={'fresh_turns':results['fresh']['turn_rate']>=.9,'fresh_episodes':results['fresh']['episode_rate']>=.8,
           'fresh_kinds':all(v>=(.95 if k=='greeting' else .8) for k,v in results['fresh']['by_kind'].items()),
           'original':arm['original']['correct_turns']==120 and arm['original']['complete_episodes']==24,
           'cold_turns':results['cold']['turn_rate']>=.9,'cold_kinds':all(v>=.8 for v in results['cold']['by_kind'].values()),
           'warm_hi':results['warm_hi_correct']==48}
    if name!='parent':
        training=read(root/'training.json')
        assert training['steps']==plan['steps'] and training['seconds']<=plan['wall_seconds_per_arm']
        arm.update(training_seconds=training['seconds'],candidate_sha256=training['candidate_sha256'],
                   preserved_tensor_count=len(training['preserved_tensor_names']),frozen_digest=training['frozen_digest'])
        gates['ancestor_and_motor_exact']=training['ancestor_and_motor_exact']
    arm['gates']=gates
    summary['arms'][name]=arm
assert read(ROOT/'readout/training.json')['raw_language_losses']==read(ROOT/'attention/training.json')['raw_language_losses']
assert read(ROOT/'readout/training.json')['losses'][0]==read(ROOT/'attention/training.json')['losses'][0]
ratio=summary['arms']['attention']['fixed_input_forward_median']/summary['arms']['readout']['fixed_input_forward_median']
summary['attention_vs_readout_forward_ratio']=ratio
summary['arms']['attention']['gates']['cpu_overhead']=ratio<=1.25
r=read(ROOT/'readout/fresh-transcripts.json'); a=read(ROOT/'attention/fresh-transcripts.json')
assert [e['seed'] for e in r]==[e['seed'] for e in a]==plan['development_seeds']
summary['paired_turn_correctness']={
    'attention_rescues':sum(not x['correct'] and y['correct'] for er,ea in zip(r,a) for x,y in zip(er['turns'],ea['turns'])),
    'attention_harms':sum(x['correct'] and not y['correct'] for er,ea in zip(r,a) for x,y in zip(er['turns'],ea['turns']))}
summary['scope']='Paired worlds/questions, with arm-specific generated histories after first turn. Correlated exchanges; single optimizer seed and bounded pilot, not a necessity/capacity claim.'
summary['promoted']=False
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
provenance={str(p):sha(p) for p in [ROOT/'executed-source.py',PLAN,Path('mochi/experiments/terrarium_speech_adapter.py'),Path('mochi/experiments/dialogue_schedule.py'),Path('mochi/experiments/terrarium_speech_query.py'),Path('mochi/experiments/terrarium_dialogue.py'),Path('mochi/brain/causal.py'),ROOT/'manifest.json',ROOT/'preflight.json',ROOT/'development.json',ROOT/'schedule.json',*[ROOT/name/f for name in ['parent','readout','attention'] for f in ['results.json','fresh-transcripts.json','original-transcripts.json','cold-transcripts.json','warm-transcripts.json','benchmark.json']]]}
(OUT/'artifact-sha256.json').write_text(json.dumps(provenance,indent=2)+'\n')
(OUT/'manifest.json').write_text(json.dumps(read(ROOT/'manifest.json'),indent=2)+'\n')
(OUT/'preflight.json').write_text(json.dumps(read(ROOT/'preflight.json'),indent=2)+'\n')
for name,arm in summary['arms'].items():
    print(name,arm['fresh']['correct_turns'],arm['fresh']['complete_episodes'],arm['cold']['correct_turns'],arm['warm_hi_correct'],arm['gates'])
print('CPU ratio',ratio)
