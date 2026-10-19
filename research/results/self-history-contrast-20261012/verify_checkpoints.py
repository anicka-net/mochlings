"""Independent serialized replay and nonempty-context cache-gradient checks."""
from pathlib import Path
import json
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import evaluate
from mochi.experiments.terrarium_self_history import load_rows,verify_cache
from mochi.experiments.terrarium_body_contrasts import response_indices
from mochi.experiments import terrarium_self_history as experiment
from mochi.experiments.terrarium_speech_adapter import configure,check_payload
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

ROOT=Path('runs/self-history-contrast-20261012')
OUT=Path(__file__).parent
plan=json.loads(Path('research/tasks/self-history-plan-20261012.json').read_text())
episodes=json.loads((ROOT/'development.json').read_text())[:3]
receipts=json.loads((ROOT/'cache-receipts.json').read_text())
torch.set_num_threads(2)
results={}
for arm in ['gold','own']:
    checkpoint=ROOT/arm/'candidate.pt'
    assert sha256_file(checkpoint)==json.loads((ROOT/arm/'training.json').read_text())['candidate_sha256']
    brain=TerrariumSession(checkpoint_path=checkpoint,habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    configure(brain,'readout',plan['rates'])
    restored=evaluate(brain,episodes)
    original=json.loads((ROOT/arm/'fresh-transcripts.json').read_text())[:3]
    assert [t['generated'] for e in restored for t in e['turns']]==[t['generated'] for e in original for t in e['turns']]
    audits={}
    for name in ['rehearsal',arm]:
        path=ROOT/f'{name}-cache.pt';assert sha256_file(path)==receipts[name]['sha256']
        cache=torch.load(path,map_location='cpu',weights_only=True);rows=load_rows(name)
        indices=response_indices(brain,rows,cache['labels'])
        start=((len(rows)-12)//12)*12  # final complete original cache-building batch
        selected=rows[start:start+12]
        lo=int(indices[start][0]);hi=int(indices[start+11][-1])+1
        subset={k:v[lo:hi] for k,v in cache.items()}
        local=response_indices(brain,selected,subset['labels'])
        audits[name]={'batch_start':start,'history_token_lengths':[len(r['text_ids']) for r in selected],**verify_cache(brain,selected,subset,local)}
    preserved=check_payload(plan['parent'],checkpoint,'readout')
    results[arm]={'checkpoint_sha256':sha256_file(checkpoint),'serialized_replay_exact':True,'serialized_replay_turns':15,
                  'preserved_tensor_count':len(preserved),'nonempty_cache_gradient_checks':audits}
(OUT/'checkpoint-verification.json').write_text(json.dumps(results,indent=2)+'\n')
print(results)
