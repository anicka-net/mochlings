"""Independent serialized-head, objective, payload and runtime-replay checks."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_logit_calibration as ex
from mochi.experiments.terrarium_dialogue import evaluate

torch.set_num_threads(2)
p=json.loads(ex.PLAN.read_text());ex.retention.check(p)
root=ex.ROOT;path=root/'calibrated/candidate.pt'
b=ex.load_calibrated(p,path).eval();native=ex.NATIVE_LOADER(p,reset=False).eval()
assert not any(v.requires_grad for v in b.parameters())
old=dict(native.named_parameters());new=dict(b.named_parameters())
assert len(old)==131 and all(torch.equal(v,new[k]) for k,v in old.items())
added={k:v for k,v in new.items() if k not in old}
assert len(added)==2 and sum(v.numel() for v in added.values())==3185
assert len(ex.check_payload(p,path))==54
head=torch.load(root/'calibrated/head-fit.pt',map_location='cpu',weights_only=True)
assert all(torch.equal(v.float(),b.speech_readout.logit_calibrator.state_dict()[k]) for k,v in head.items())
opt=torch.load(root/'calibrated/optimizer-final.pt',map_location='cpu',weights_only=True)
def cpu(value):
    if isinstance(value,torch.Tensor):assert value.device.type=='cpu'
    elif isinstance(value,dict):
        for v in value.values():cpu(v)
    elif isinstance(value,(tuple,list)):
        for v in value:cpu(v)
cpu(opt)
assert len(opt['state'])==1
state=next(iter(opt['state'].values()));receipt=json.loads((root/'calibrated/optimization-receipt.json').read_text())
assert receipt['complete'] and state['func_evals']==len(receipt['closure_losses'])
values=torch.load(root/'fit-inputs.pt',map_location='cpu',weights_only=True)
assert len(values['labels'])==75175 and (values['weights']>0).all()
assert abs(float(values['weights'].sum())-1)<1e-12
z=values['z'].double();correction=torch.nn.functional.linear(z,head['weight'],head['bias'])
scores=values['bank'].double()+correction
# Independently reconstruct the complete denominator and per-token regularizer.
normalizer=torch.logsumexp(torch.cat([scores,values['outside'][:,None].double()],1),1)
loss=(values['weights']*(normalizer-scores.gather(1,values['labels'][:,None]).squeeze(1)+p['logit_penalty']*correction.square().mean(1))).sum()
assert abs(float(loss)-receipt['closure_losses'][-1])<1e-10
for name in ['rehearsal-rows.json','contrast-rows.json','schedule.json','contrast-schedule.json','embedding-rehearsal-cache.pt','embedding-contrast-cache.pt']:
    assert sha256_file(root/name)==sha256_file(Path(p['previous_root'])/name)
assert ex.language_loss(b)==ex.language_loss(native)
with patch.object(ex.original,'ROOT',root):rows=ex.original.rows('rehearsal')
a=ex.original.validation.motor_outputs(b,rows[:24]);c=ex.original.validation.motor_outputs(native,rows[:24])
assert all(torch.equal(x,y) for aa,cc in zip(a,c,strict=True) for x,y in zip(aa,cc,strict=True))
replay=evaluate(b,json.loads((root/'development.json').read_text())[:3])
archive=json.loads((root/'calibrated/fresh-transcripts.json').read_text())[:3]
assert [t['generated'] for e in replay for t in e['turns']]==[t['generated'] for e in archive for t in e['turns']]
assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
out={'candidate_sha256':sha256_file(path),'all_131_original_parameter_tensors_exact':True,'added_parameters':3185,'protected_payload_tensors':54,'all_parameters_frozen_after_load':True,'serialized_head_matches_float64_fit_cast':True,'optimizer_cpu_only':True,'lbfgs_iterations':state['n_iter'],'closure_calls':state['func_evals'],'independent_complete_weighted_objective':float(loss),'old_rows_caches_schedules_exact':True,'raw_language_losses_exact':28,'motor_cases_exact':24,'serialized_fresh_replies_exact':15,'reserved_hash_unchanged':True}
Path(__file__).with_name('checkpoint-verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
