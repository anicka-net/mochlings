"""Independent recount of all fixed-prefix oracle draws and unchanged inputs."""
import json
from pathlib import Path
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import equivalent
root=Path('runs/previous-conditioning-oracle-20261014');out=Path(__file__).parent
p=json.loads(Path('research/tasks/previous-conditioning-oracle-20261014.json').read_text());r=json.loads((root/'results.json').read_text())
rows=[json.loads(line) for line in (root/'rows.jsonl').read_text().splitlines()];assert len(rows)==240
archive=json.loads(Path(p['archive']).read_text());native={(e['seed'],i):t for e in archive for i,t in enumerate(e['turns'])}
assert {(x['seed'],x['turn']) for x in rows}==set(native)
counts={a:{'correct':0,'rescues':0,'harms':0} for a in r['counts']}
for row in rows:
 a=native[row['seed'],row['turn']];assert row['arms']['native']['generated']==a['generated']
 for name,result in row['arms'].items():
  assert result['input_token_ids']==row['arms']['native']['input_token_ids']
  ok=equivalent(result['generated'],row['target']);assert ok==result['correct']
  counts[name]['correct']+=ok;counts[name]['rescues']+=ok and not a['correct'];counts[name]['harms']+=a['correct'] and not ok
assert counts==r['counts']
old=[json.loads(line) for line in Path(p['current_oracle_rows']).read_text().splitlines()]
current={(x['seed'],x['turn']):x['arms']['canonical_current'] for x in old}
for row in rows:
 key=(row['seed'],row['turn'])
 assert row['arms']['native']['input_token_ids']==current[key]['input_token_ids']
 if row['turn']==0:
  for arm in ['previous','wrong_previous']:assert row['arms'][arm]['generated']==native[key]['generated']
  for arm in ['both','wrong_both']:assert row['arms'][arm]['generated']==current[key]['generated']
current_correct=sum(x['correct'] for x in current.values())
assert current_correct==r['reused_current_only_correct']==217
assert r['previous_only_gate']==(counts['previous']['correct']>=counts['native']['correct']+8 and counts['previous']['correct']>=counts['wrong_previous']['correct']+8)
assert r['both_incremental_gate']==(counts['both']['correct']>=current_correct+8 and counts['both']['correct']>=counts['wrong_both']['correct']+8)
assert r['further_feasibility_gate']==(r['previous_only_gate'] or r['both_incremental_gate'])
(out/'verification.json').write_text(json.dumps({'counts':counts,'draws':1200,'native_contexts':240,'all_initial_context_ids_exact':True,'all_native_replies_exact':True,'raw_sha256':sha256_file(root/'rows.jsonl'),'protocol_sha256':sha256_file(Path('research/tasks/previous-conditioning-oracle-20261014.json'))},indent=2)+'\n')
print(counts)
