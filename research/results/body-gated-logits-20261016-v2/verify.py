"""Independent reconstruction of both saved physiological-gate experiments."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_body_gated_logits as ex
from mochi.experiments.terrarium_dialogue import evaluate

torch.set_num_threads(2)
p=json.loads(ex.PLAN.read_text());ex.cal.retention.check(p)
values=torch.load(ex.BASE/'fit-inputs.pt',map_location='cpu',weights_only=True)
body=torch.cat([torch.load(ex.ROOT/f'embedding-{n}-cache.pt',map_location='cpu',weights_only=True)['sensory'][:,:4] for n in ['rehearsal','contrast']])
head_state=torch.load(p['joint_head'],map_location='cpu',weights_only=True)['state_dict']
reference=ex.cal.NATIVE_LOADER(p,reset=False).eval();result={}
with patch.object(ex.cal.original,'ROOT',ex.ROOT):rows=ex.cal.original.rows('rehearsal')
for mode in ['raw','learned']:
    out=ex.ROOT/mode;path=out/'candidate.pt';b=ex.load_gated(p,path)
    assert not any(v.requires_grad for v in b.parameters())
    assert len(ex.payload(p,path,mode))==54
    original=dict(reference.named_parameters());all_params=dict(b.named_parameters())
    assert len(original)==131 and all(torch.equal(v,all_params[k]) for k,v in original.items())
    extra={k:v for k,v in all_params.items() if k not in original}
    assert len(extra)==2 and sum(v.numel() for v in extra.values())==9457
    z=values['z']
    gates=2*body[:,1:3]-1 if mode=='raw' else ((body[:,1:3]*head_state['weight']+head_state['bias'])>=0).to(z.dtype)*2-1
    expected=torch.cat([z,z*gates[:,0,None],z*gates[:,1,None]],1)
    actual=torch.load(ex.ROOT/f'{mode}-features.pt',map_location='cpu',weights_only=True)
    assert torch.equal(expected,actual)
    head=torch.load(out/'head-fit.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(v.float(),b.speech_readout.body_gated_calibrator.state_dict()[k]) for k,v in head.items())
    correction=F.linear(actual.double(),head['weight'],head['bias']);scores=values['bank']+correction
    loss=(values['weights']*(torch.logsumexp(torch.cat([scores,values['outside'][:,None]],1),1)-scores.gather(1,values['labels'][:,None]).squeeze(1)+p['logit_penalty']*correction.square().mean(1))).sum()
    receipt=json.loads((out/'optimization-receipt.json').read_text());assert receipt['complete']
    assert abs(float(loss)-receipt['closure_losses'][-1])<1e-10
    optimizer=torch.load(out/'optimizer-final.pt',map_location='cpu',weights_only=True)
    assert len(optimizer['state'])==1
    state=next(iter(optimizer['state'].values()))
    assert state['func_evals']==len(receipt['closure_losses'])
    def cpu(v):
        if isinstance(v,torch.Tensor):assert v.device.type=='cpu'
        elif isinstance(v,dict):
            for x in v.values():cpu(x)
        elif isinstance(v,(tuple,list)):
            for x in v:cpu(x)
    cpu(optimizer)
    assert ex.cal.language_loss(b)==ex.cal.language_loss(reference)
    a=ex.cal.original.validation.motor_outputs(b,rows[:24]);c=ex.cal.original.validation.motor_outputs(reference,rows[:24])
    assert all(torch.equal(x,y) for aa,cc in zip(a,c,strict=True) for x,y in zip(aa,cc,strict=True))
    replayed=0
    if (out/'fresh-transcripts.json').exists():
        replay=evaluate(b,json.loads((ex.ROOT/'development.json').read_text())[:3]);archive=json.loads((out/'fresh-transcripts.json').read_text())[:3]
        assert [t['generated'] for e in replay for t in e['turns']]==[t['generated'] for e in archive for t in e['turns']]
        replayed=15
    result[mode]={'candidate_sha256':sha256_file(path),'all_131_old_parameter_tensors_exact':True,'added_parameters':9457,'protected_payload_tensors':54,'all_75175_feature_vectors_independently_recomputed_exact':True,'head_FP64_to_FP32_exact':True,'optimizer_cpu_only':True,'iterations':state['n_iter'],'closure_calls':state['func_evals'],'complete_objective_recomputed':float(loss),'raw_language_losses_exact':28,'motor_cases_exact':24,'serialized_fresh_replies_exact':replayed}
for name in ['rehearsal-rows.json','contrast-rows.json','schedule.json','contrast-schedule.json','embedding-rehearsal-cache.pt','embedding-contrast-cache.pt']:
    assert sha256_file(ex.ROOT/name)==sha256_file(Path(p['previous_root'])/name)
assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
Path(__file__).with_name('checkpoint-verification.json').write_text(json.dumps({'arms':result,'all_old_rows_caches_schedules_exact':True,'reserved_hash_unchanged':True},indent=2)+'\n')
print(result)
