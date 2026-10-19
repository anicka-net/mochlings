"""Post-hoc numerical diagnostic, frozen before evaluating inverse-Tanh scores."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file

PLAN=Path('research/tasks/fusion-inversion-check-20261016.json')
p=json.loads(PLAN.read_text())
for path,h in p['input_sha256'].items():assert sha256_file(Path(path))==h,path
assert sha256_file(Path(__file__))==p['source_sha256']
torch.set_num_threads(2)
values=torch.load(p['features'],map_location='cpu',weights_only=True)
w=torch.load(p['weights'],map_location='cpu',weights_only=True)['joint_pre_tanh']['true']
limit=torch.nextafter(torch.tensor(1.,dtype=torch.float32),torch.tensor(0.,dtype=torch.float32)).double()
pre_limit=torch.atanh(limit);result={}
for split in ['train','test']:
    pre=values[split]['joint_pre_tanh'];z=values[split]['joint_tanh'];truth=values[split+'_labels']
    assert torch.equal(torch.tanh(pre),z)
    saturated=z.abs()==1
    inv=torch.atanh(z.double().clamp(-limit,limit))
    candidates={'pre':pre.double(),'inverse_tanh':inv,'clipped_pre':pre.double().clamp(-pre_limit,pre_limit),'native_tanh':z.double()}
    scores={};preds={}
    for name,x in candidates.items():
        x=F.normalize(x,dim=-1);pred=(torch.cat([x,torch.ones(len(x),1,dtype=torch.float64)],1)@w).argmax(1)
        preds[name]=pred;scores[name]={'correct':int((pred==truth).sum()),'total':len(truth),'same_predictions_as_pre':int((pred==preds['pre']).sum()),'predictions':pred.tolist()}
    errors=(inv-pre.double()).abs()[~saturated]
    result[split]={'scores':scores,'saturated_coordinates':int(saturated.sum()),'coordinates':z.numel(),
                   'rows_with_saturation':int(saturated.any(1).sum()),'rows':len(z),
                   'unsaturated_inverse_error_quantiles':dict(zip(['median','p90','p99','max'],torch.quantile(errors,torch.tensor([.5,.9,.99,1.],dtype=torch.float64)).tolist(),strict=True))}
out={'splits':result,'atanh_clip_z':float(limit),'pre_clip':float(pre_limit),'plan_sha256':sha256_file(PLAN),'scope':p['scope']}
Path(__file__).with_name('inversion-check.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:{n:{a:b for a,b in v.items() if a!='predictions'} for n,v in d['scores'].items()} for k,d in result.items()})
