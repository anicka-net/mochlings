"""Input-space geometry only: no fitting, generation, or outcome selection."""
import json
from pathlib import Path
import torch
from mochi.experiments import terrarium_question_counterbalance as ex
from mochi.experiments.terrarium_repair import write_json
from mochi.checkpoints import sha256_file

torch.set_num_threads(2)
plan=json.loads(ex.PLAN.read_text())
brain=ex.retention.LOADER(plan)
p=torch.load(ex.ROOT/'protection.pt',map_location='cpu',weights_only=True)
basis=p['basis'];initial=p['initial'].double()
assert torch.allclose(basis.T@basis,torch.eye(basis.shape[1],dtype=torch.float64),atol=1e-10)
paths={'control':Path(plan['control_candidate']),'counterbalanced':ex.ROOT/'anchored/embedding/candidate.pt'}
weights={}
for name,path in paths.items():
    model=ex.retention.TerrariumSession(checkpoint_path=path,habitat_profile=ex.retention.TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    weights[name]=model.speech_utterance_conditioner.weight.detach().double();del model
rows=[{'kind':kind,'question':q,'previous_question':''} for kind,qs in plan['development_phrases'].items() for q in qs]
rows += [{'kind':'canonical_hi','question':'Hi!','previous_question':''}]
with torch.no_grad():
    features=brain.speech_utterance_features(rows).double()
    free=features-(features@basis)@basis.T
    result=[]
    for row,x,r in zip(rows,features,free,strict=True):
        result.append({**row,'feature_norm':float(x.norm()),'free_norm':float(r.norm()),'free_fraction':float(r.norm()/x.norm()),
            'conditioning_delta_norm':{k:float(((w-initial)@x).norm()) for k,w in weights.items()}})
write_json(Path(__file__).parent/'constraint-geometry.json',{'scope':'Consumed 67000 current questions only plus canonical Hi; no previous question or speech generation; geometry is not causal attribution.','protection_sha256':sha256_file(ex.ROOT/'protection.pt'),'rows':result})
for r in result: print(r['kind'],round(r['free_fraction'],4),r['conditioning_delta_norm'])
