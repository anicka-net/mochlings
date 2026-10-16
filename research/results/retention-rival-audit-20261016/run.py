"""Saved-head numerical audit only: max-rival ties and fixed directional probes."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_decision_retention as core
from mochi.experiments.terrarium_exact_retention import exact_penalty

plan_path=Path('research/tasks/retention-rival-audit-20261016.json')
p=json.loads(plan_path.read_text())
for f,digest in p['input_sha256'].items():assert sha256_file(Path(f))==digest,f
torch.set_num_threads(2)
original=json.loads(Path(p['training_plan']).read_text());v,n=core.arrays(original)
c=torch.load(p['constraints'],map_location='cpu',weights_only=True);mask=c['protected']
outside=torch.load(p['outside_max'],map_location='cpu',weights_only=True)
head=torch.load(p['head'],map_location='cpu',weights_only=True)
theta=torch.cat([head['weight'].flatten(),head['bias']]).requires_grad_(True)
def objective(point):
    corr=F.linear(v['z'],point[:-49].reshape(49,192),point[-49:])
    base=core.study.cal.compressed_loss(v['bank'],v['outside'],corr,v['labels'],v['weights'],original['logit_penalty'])
    return base+1000*exact_penalty(v['bank'][:n],corr[:n],v['labels'][:n],mask,outside,.02)
value=objective(theta);gradient=torch.autograd.grad(value,theta)[0];direction=-gradient/gradient.norm()
with torch.no_grad():
    corr=F.linear(v['z'][:n],head['weight'],head['bias']);scores=v['bank'][:n][mask]+corr[mask];labels=v['labels'][:n][mask]
    gold=scores[torch.arange(len(scores)),labels];scores[torch.arange(len(scores)),labels]=-torch.inf
    rivals=torch.cat([scores,outside[mask,None]],1);top=rivals.topk(2,dim=1).values
    active=gold-top[:,0]<.02;gap=top[:,0]-top[:,1]
    ties={str(eps):int((active&(gap<=eps)).sum()) for eps in p['tie_tolerances']}
    probes=[]
    for h in p['steps']:
        plus=float(objective(theta+h*direction));minus=float(objective(theta-h*direction));base=float(value.detach())
        probes.append({'step':h,'positive_objective':plus,'negative_objective':minus,'positive_direction_rate':(plus-base)/h,'negative_direction_rate':(minus-base)/h})
result={'protocol_sha256':sha256_file(plan_path),'objective':float(value.detach()),'gradient_inf':float(gradient.abs().max()),'gradient_l2':float(gradient.norm()),'expected_smooth_positive_rate':-float(gradient.norm()),'expected_smooth_negative_rate':float(gradient.norm()),'active_penalty_tokens':int(active.sum()),'active_rival_ties':ties,'minimum_active_rival_gap':float(gap[active].min()),'probes':probes,'no_candidate_or_optimizer_state_written':True,'scope':p['scope']}
Path(__file__).with_name('result.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
