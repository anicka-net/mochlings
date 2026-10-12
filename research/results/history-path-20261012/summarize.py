"""Recompute conditional diagnosis accounting from complete local replay rows."""
from pathlib import Path
import json
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_history_path import summarize,checked_hashes

ROOT=Path('runs/history-path-20261012')
OUT=Path(__file__).parent
PLAN=Path('research/tasks/history-path-plan-20261012.json')
plan=json.loads(PLAN.read_text())
checked_hashes(plan)
assert sha256_file(Path(plan['reserved_path']))==plan['reserved_sha256']
rows=[]
receipts={}
for checkpoint in ['readout','attention']:
    partial=json.loads((ROOT/checkpoint/'rows.json').read_text())
    assert len(partial)==plan['generation_counts'][checkpoint]
    rows.extend(partial)
    result=json.loads((ROOT/checkpoint/'results.json').read_text())
    assert result['summaries']==summarize(partial)
    assert all(result[k] for k in ['baseline_archive_exact','path_separation_exact','input_hashes_unchanged','all_parameters_hash_unchanged'])
    receipts[checkpoint]=result
counts=summarize(rows)
# Every history change preserves the words supplied to the separate feature path.
for group,arms in counts.items():
    baseline=arms['generated/keep']['correct']
    for arm,metrics in arms.items():
        assert metrics['correct']==baseline+metrics['rescued']-metrics['harmed'],(group,arm)
    gold_greeting=arms['gold/keep']['correct'] if group.endswith('/warm') else None
    print(group, {k:(v['correct'],v['rescued'],v['harmed']) for k,v in arms.items()})
summary={'prospective_commit':'9ed7fad','generation_count':len(rows),'summaries':counts,
         'baseline_reproductions':336,'baseline_archives_exact':True,'path_separation_exact':True,
         'all_checkpoint_parameters_and_input_hashes_unchanged':True,'reserved_evaluated':False,
         'scope':plan['scope']}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(OUT/'receipts.json').write_text(json.dumps(receipts,indent=2)+'\n')
(OUT/'artifact-sha256.json').write_text(json.dumps({str(p):sha256_file(p) for p in
    [PLAN,Path('mochi/experiments/terrarium_history_path.py'),Path('tests/test_terrarium_history_path.py'),
     *[ROOT/checkpoint/name for checkpoint in ['readout','attention'] for name in ['rows.json','results.json']]]},indent=2)+'\n')
position_plan=Path('research/tasks/history-position-plan-20261012.json')
pplan=json.loads(position_plan.read_text())
assert sha256_file(Path('mochi/experiments/terrarium_history_positions.py'))==pplan['source_sha256']
position={}
for checkpoint in ['readout','attention']:
    root=Path('runs/history-position-20261012')/checkpoint
    data=json.loads((root/'rows.json').read_text())
    result=json.loads((root/'results.json').read_text())
    assert len(data)==192
    assert all(result[k] for k in ['baseline_exact','isolation_assertions_passed','all_parameters_exact'])
    assert result['summary']=={arm:{'correct':sum(r['correct'] for r in data if r['arm']==arm),'total':48,
          'failures':[{'seed':r['seed'],'generated':r['generated']} for r in data if r['arm']==arm and not r['correct']]} for arm in ['original','mask_history','none_early','none_late']}
    position[checkpoint]=result
(OUT/'position-receipts.json').write_text(json.dumps({'prospective_commit':'fef2a9a','generation_count':384,'checkpoints':position,'scope':pplan['scope']},indent=2)+'\n')
provenance=json.loads((OUT/'artifact-sha256.json').read_text())
for path in [position_plan,Path('mochi/experiments/terrarium_history_positions.py'),Path('tests/test_history_positions.py'),
             *[Path('runs/history-position-20261012')/checkpoint/name for checkpoint in ['readout','attention'] for name in ['rows.json','results.json']]]:
    provenance[str(path)]=sha256_file(path)
(OUT/'artifact-sha256.json').write_text(json.dumps(provenance,indent=2)+'\n')
print('Position controls', {k:{a:v['correct'] for a,v in r['summary'].items()} for k,r in position.items()})
