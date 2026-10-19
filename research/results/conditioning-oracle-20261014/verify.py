"""Independent recount of all fixed-prefix oracle draws and unchanged inputs."""
import json
from pathlib import Path
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import equivalent
root=Path('runs/conditioning-oracle-20261014');out=Path(__file__).parent
p=json.loads(Path('research/tasks/conditioning-oracle-20261014.json').read_text());r=json.loads((root/'results.json').read_text())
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
assert r['further_feasibility_gate']==(counts['canonical_current']['correct']>=counts['native']['correct']+12 and counts['canonical_current']['correct']>=counts['wrong_current']['correct']+12)
(out/'verification.json').write_text(json.dumps({'counts':counts,'draws':720,'native_contexts':240,'all_initial_context_ids_exact':True,'all_native_replies_exact':True,'raw_sha256':sha256_file(root/'rows.jsonl'),'protocol_sha256':sha256_file(Path('research/tasks/conditioning-oracle-20261014.json'))},indent=2)+'\n')
print(counts)
