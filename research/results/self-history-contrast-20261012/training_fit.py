"""Post-hoc training fit; no optimization or candidate selection."""
from pathlib import Path
import json
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_self_history import load_rows
from mochi.experiments.terrarium_body_contrasts import response_indices,fit
from mochi.terrarium.session import TerrariumSession
from mochi.terrarium.habitat import TerrariumHabitat

ROOT=Path('runs/self-history-contrast-20261012')
OUT=Path(__file__).parent
plan=json.loads(Path('research/tasks/self-history-plan-20261012.json').read_text())
receipts=json.loads((ROOT/'cache-receipts.json').read_text())
torch.set_num_threads(2)
caches={};rows={}
for name in ['rehearsal','gold','own']:
    path=ROOT/f'{name}-cache.pt';assert sha256_file(path)==receipts[name]['sha256']
    caches[name]=torch.load(path,map_location='cpu',weights_only=True);rows[name]=load_rows(name)
result={}
for name,checkpoint in [('parent',Path(plan['parent'])),('gold',ROOT/'gold/candidate.pt'),('own',ROOT/'own/candidate.pt')]:
    brain=TerrariumSession(checkpoint_path=checkpoint,habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    assert not bool(brain.speech_attention_adapters.enabled)
    result[name]={}
    for data in ['rehearsal','gold','own']:
        indices=response_indices(brain,rows[data],caches[data]['labels'])
        result[name][data]=fit(brain,caches[data],rows[data],indices)
    print(name,{k:v['all'] for k,v in result[name].items()},flush=True)
(OUT/'training-fit.json').write_text(json.dumps({'scores':result,'scope':'Post-hoc complete teacher-forced response+EOS fit on training only; not free-generation or held-out acceptance. No selection or optimization.'},indent=2)+'\n')
