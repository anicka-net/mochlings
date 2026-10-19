"""Recompute matched-arm scores, gates, input accounting and artifact provenance."""
from pathlib import Path
import json
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_self_history import check_manifest

ROOT=Path('runs/self-history-contrast-20261012')
OUT=Path(__file__).parent
PLAN=Path('research/tasks/self-history-plan-20261012.json')
read=lambda p:json.loads(p.read_text())
plan=read(PLAN);manifest=check_manifest(plan)
summary={'prospective_v1_commit':'7c16aca','preoptimization_v2_commit':'edb55ec','plan_sha256':sha256_file(PLAN),
         'data':manifest,'arms':{},'reserved_evaluated':False,'promoted':False}
for name in ['parent','gold','own']:
    root=ROOT/name;results=read(root/'results.json');arm={}
    for fixture in ['fresh','original','cold']:
        episodes=read(root/f'{fixture}-transcripts.json');turns=[t for e in episodes for t in e['turns']]
        counts={'correct_turns':sum(t['correct'] for t in turns),'turns':len(turns),'complete_episodes':sum(e['correct'] for e in episodes),'episodes':len(episodes),
                'by_kind':{k:{'correct':sum(t['correct'] for t in turns if t['kind']==k),'total':sum(t['kind']==k for t in turns)} for k in results[fixture]['by_kind']}}
        assert counts['correct_turns']/len(turns)==results[fixture]['turn_rate']
        assert counts['complete_episodes']/len(episodes)==results[fixture]['episode_rate']
        arm[fixture]=counts
    arm['warm_hi_correct']=results['warm_hi_correct'];arm['warm_hi_total']=48
    arm['cpu_benchmark']=read(root/'benchmark.json')
    gates={'fresh_turns':results['fresh']['turn_rate']>=.9,'fresh_exchanges':results['fresh']['episode_rate']>=.8,
           'fresh_kinds':all(v>=(.95 if k=='greeting' else .8) for k,v in results['fresh']['by_kind'].items()),
           'original':arm['original']['correct_turns']==120 and arm['original']['complete_episodes']==24,
           'warm_hi':results['warm_hi_correct']==48,'cold_turns':results['cold']['turn_rate']>=.9,
           'cold_kinds':all(v>=.8 for v in results['cold']['by_kind'].values())}
    if name!='parent':
        training=read(root/'training.json');assert training['steps']==plan['steps'] and training['seconds']<=plan['wall_seconds_per_arm']
        arm.update(training_seconds=training['seconds'],candidate_sha256=training['candidate_sha256'],preserved_tensor_count=len(training['preserved_tensor_names']),
                   cache_gradient_rechecks=training['cache_loss_gradient_recheck'])
        gates['all_frozen_parameters_exact']=training['all_frozen_parameters_exact']
        assert training['motor_cases']==24
        receipt={k:v for k,v in training.items() if k!='losses'}
        (OUT/f'{name}-training-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    arm['gates']=gates;summary['arms'][name]=arm
assert read(ROOT/'gold/training.json')['raw_language_losses']==read(ROOT/'own/training.json')['raw_language_losses']
schedule=read(ROOT/'contrast-schedule.json');old=read(ROOT/'schedule.json')
assert len(schedule)==len(old)==plan['steps']
assert all(len(a)==plan['batch_contrast'] and len(b)==plan['batch_rehearsal'] for a,b in zip(schedule,old))
summary['response_presentations_per_arm']=plan['steps']*(plan['batch_contrast']+plan['batch_rehearsal'])
summary['distinct_contrast_rows_sampled']=len({i for batch in schedule for i in batch})
summary['distinct_rehearsal_rows_sampled']=len({i for batch in old for i in batch})
gold=read(ROOT/'gold/fresh-transcripts.json');own=read(ROOT/'own/fresh-transcripts.json')
assert [e['seed'] for e in gold]==[e['seed'] for e in own]==plan['development_seeds']
summary['own_vs_gold_turn_differences']={'rescues':sum(not t['correct'] and u['correct'] for e,f in zip(gold,own) for t,u in zip(e['turns'],f['turns'])),
                                      'harms':sum(t['correct'] and not u['correct'] for e,f in zip(gold,own) for t,u in zip(e['turns'],f['turns']))}
summary['attribution']='Both arms add current-question contrast data. Their difference tests frozen-parent reply source; it changes content, length and derived token positions. Gains common to both are not uniquely attributable to generated history. One optimizer seed and correlated48worlds.'
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(OUT/'cache-receipts.json').write_text(json.dumps(read(ROOT/'cache-receipts.json'),indent=2)+'\n')
provenance={str(p):sha256_file(p) for p in [PLAN,Path('mochi/experiments/terrarium_self_history.py'),Path('mochi/experiments/input_audit.py'),
    ROOT/'manifest.json',*[ROOT/name/f for name in ['parent','gold','own'] for f in ['results.json','fresh-transcripts.json','original-transcripts.json','cold-transcripts.json','warm-transcripts.json','benchmark.json']],
    *[ROOT/name/'candidate.pt' for name in ['gold','own']]]}
(OUT/'artifact-sha256.json').write_text(json.dumps(provenance,indent=2)+'\n')
for name,arm in summary['arms'].items():print(name,arm['fresh']['correct_turns'],arm['fresh']['complete_episodes'],arm['cold']['correct_turns'],arm['warm_hi_correct'],arm['gates'])
print(summary['own_vs_gold_turn_differences'])
