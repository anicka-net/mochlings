"""Serialized two-head fit audit, including a separate full training-fit recount."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_language_coverage as ex
from mochi.experiments.terrarium_body_contrasts import response_indices,fit

torch.set_num_threads(2);p=json.loads(ex.PLAN.read_text());root=ex.ROOT
baseline=ex.gated.load_gated(p,Path(p['baseline_candidate']));result={}
old=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True);old_features=torch.load(p['old_gated_features'],map_location='cpu',weights_only=True)
for arm in ['control','novel']:
    out=root/arm;path=out/'candidate.pt';brain=ex.gated.load_gated(p,path)
    assert not any(v.requires_grad for v in brain.parameters())
    original={k:v for k,v in baseline.named_parameters() if not k.startswith('speech_readout.body_gated_calibrator.')}
    assert len(original)==131 and all(torch.equal(v,dict(brain.named_parameters())[k]) for k,v in original.items())
    assert len(ex.gated.payload(p,path,'learned'))==54
    head=torch.load(out/'head-fit.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(v.float(),brain.speech_readout.body_gated_calibrator.state_dict()[k]) for k,v in head.items())
    opt=torch.load(out/'optimizer-final.pt',map_location='cpu',weights_only=True);assert len(opt['state'])==1
    state=next(iter(opt['state'].values()));receipt=json.loads((out/'optimization-receipt.json').read_text())
    assert receipt['complete'] and state['func_evals']==len(receipt['closure_losses'])
    def cpu(v):
        if isinstance(v,torch.Tensor):assert v.device.type=='cpu'
        elif isinstance(v,dict):
            for x in v.values():cpu(x)
        elif isinstance(v,(tuple,list)):
            for x in v:cpu(x)
    cpu(opt)
    added=torch.load(out/'added-fit-inputs.pt',map_location='cpu',weights_only=True)
    bank=torch.cat([old['bank'],added['bank']]);outside=torch.cat([old['outside'],added['outside']]);labels=torch.cat([old['labels'],added['labels']])
    weights=torch.cat([old['weights']*(1-p['new_mass']),added['weights']*p['new_mass']])
    correction=F.linear(torch.cat([old_features,added['z']]).double(),head['weight'],head['bias']);scores=bank+correction
    objective=(weights*(torch.logsumexp(torch.cat([scores,outside[:,None]],1),1)-scores.gather(1,labels[:,None]).squeeze(1)+p['logit_penalty']*correction.square().mean(1))).sum()
    assert abs(float(objective)-receipt['closure_losses'][-1])<1e-10
    fits={}
    with patch.object(ex.cal.history,'ROOT',root):datasets={n:ex.cal.history.load_rows(n) for n in ['rehearsal','contrast']}
    for name,rows in datasets.items():
        cache=torch.load(root/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
        fits[name]=fit(brain,cache,rows,response_indices(brain,rows,cache['labels']))
    with patch.object(ex.cal.history,'ROOT',out):rows=ex.cal.history.load_rows('added')
    cache=torch.load(out/'added-cache.pt',map_location='cpu',weights_only=True);pos=response_indices(brain,rows,cache['labels'])
    fits['added']=fit(brain,cache,rows,pos);baseline_added=fit(baseline,cache,rows,pos)
    gate=json.loads((out/'training-fit-gate.json').read_text());assert fits==gate['fits']
    passed=all(fits[k]['all']['correct']>=p['baseline_training_fit'][k] for k in ['rehearsal','contrast']) and fits['added']['all']['correct']>=p['minimum_added_fit']
    assert passed==gate['passed']
    assert ex.cal.language_loss(brain)==ex.cal.language_loss(baseline)
    a=ex.cal.original.validation.motor_outputs(brain,datasets['rehearsal'][:24]);b=ex.cal.original.validation.motor_outputs(baseline,datasets['rehearsal'][:24])
    assert all(torch.equal(x,y) for aa,bb in zip(a,b,strict=True) for x,y in zip(aa,bb,strict=True))
    result[arm]={'candidate_sha256':sha256_file(path),'all_131_nonhead_parameter_tensors_exact':True,'protected_payload_tensors':54,'head_FP64_to_FP32_exact':True,'optimizer_cpu_only':True,'iterations':state['n_iter'],'closure_calls':state['func_evals'],'complete_weighted_objective_recomputed':float(objective),'whole_training_fit_recount_exact':True,'fits':fits,'baseline_added_fit':baseline_added,'raw_language_losses_exact':28,'motor_cases_exact':24,'training_fit_gate_recomputed':passed}
assert not (root/'baseline/fresh-transcripts.json').exists()
assert not any((root/arm/'fresh-transcripts.json').exists() for arm in ['control','novel'])
assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
Path(__file__).with_name('head-verification.json').write_text(json.dumps({'arms':result,'all_new86000_scoring_skipped':True,'reserved_hash_unchanged':True},indent=2)+'\n');print({a:{'fits':{k:v['all'] for k,v in d['fits'].items()},'baseline_added':d['baseline_added_fit']['all']} for a,d in result.items()})
