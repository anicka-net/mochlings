"""Reload all five saved heads; independently recount fixed physiological tests."""
import json
from pathlib import Path
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_joint_body import make_head,labels
root=Path('runs/joint-body-feasibility-20261014');out=Path(__file__).parent
fixture=json.loads((root/'fixtures.json').read_text());result=json.loads((root/'results.json').read_text())
x=torch.tensor(fixture['test'],dtype=torch.float32);truth=labels(x.double()).bool()
assert truth.tolist()==fixture['test_labels']
unseen=torch.tensor(fixture['test_unseen_hunger_fatigue']);counts={}
train=torch.tensor(fixture['native']+fixture['calibration'],dtype=torch.float64)
train_hf={(v[1],v[2]) for v in train.tolist()}
assert unseen.tolist()==[(v[1],v[2]) not in train_hf for v in fixture['test']]
assert not {tuple(v) for v in fixture['test']}&{tuple(v) for v in train.tolist()}
for name,r in result['experiments'].items():
 path=root/(name+'.pt');assert sha256_file(path)==r['checkpoint_sha256']
 payload=torch.load(path,map_location='cpu',weights_only=True);head=make_head(payload['family'],torch.float32);head.load_state_dict(payload['state_dict'])
 with torch.no_grad():
  pred=head(x)>=0;correct=(pred==truth).all(-1);joint=pred[:,0].long()+2*pred[:,1].long()
 groups={}
 for i,v in enumerate(fixture['test']):groups.setdefault((v[1],v[2]),[]).append(i)
 flips=sum(len(set(joint[ids].tolist()))>1 for ids in groups.values())
 actual={'all':int(correct.sum()),'novel_hf':int(correct[unseen].sum()),'nuisance_flips':flips}
 assert actual=={'all':r['all_test']['joint_correct'],'novel_hf':r['unseen_hf']['joint_correct'],'nuisance_flips':r['nuisance_groups_with_joint_flips']}
 normalized=(torch.tensor(fixture['test'],dtype=torch.float64)-torch.tensor(r['training']['mean']))/torch.tensor(r['training']['scale'])
 standard=make_head(r['family']);standard.load_state_dict({k:torch.tensor(v,dtype=torch.float64) for k,v in r['training']['standardized_parameters'].items()})
 with torch.no_grad():assert torch.equal(standard(normalized)>=0,pred)
 counts[name]=actual
(out/'verification.json').write_text(json.dumps({'reloaded_counts':counts,'total':len(x),'novel_hf_total':int(unseen.sum()),'fixture_sha256':sha256_file(root/'fixtures.json'),'folded_decisions_exact':True,'no_optimization_in_verifier':True},indent=2)+'\n')
print(counts)
