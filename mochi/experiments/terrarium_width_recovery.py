"""Audit and score an already-trained width endpoint; never performs updates."""
import json
from pathlib import Path
import re
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_wide_retention as budget
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments.terrarium_speech_adapter import TRAINED,check_payload,motor_outputs
from mochi.experiments.terrarium_repair import language_loss,write_json
from mochi.experiments.terrarium_self_history import verify_cache
from mochi.experiments.terrarium_body_contrasts import response_indices

PLAN=Path('research/tasks/wide-width-audit-recovery-20261014.json')


def identical(left,right):
    if isinstance(left,torch.Tensor):assert torch.equal(left,right)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:identical(left[key],right[key])
    else:assert left==right


def check_expanded_payload(native,initial,candidate,added_parameters):
    left=torch.load(native,map_location='cpu',weights_only=True)
    middle=torch.load(initial,map_location='cpu',weights_only=True)
    right=torch.load(candidate,map_location='cpu',weights_only=True)
    assert left.keys()==middle.keys()==right.keys()
    assert middle['bridge_parameter_count']==left['bridge_parameter_count']+added_parameters,'Declared width parameter delta'
    assert right['bridge_parameter_count']==middle['bridge_parameter_count'],'Endpoint parameter count'
    for name in left:
        if name not in TRAINED|{'metadata','bridge_parameter_count'}:identical(left[name],middle[name])
    for key in ['enabled','use_text_query','use_care_body_features','use_care_body_categories']:
        identical(left['speech_readout'][key],middle['speech_readout'][key])
    for key in ['0.weight','0.bias']:identical(left['speech_body_conditioner'][key],middle['speech_body_conditioner'][key])
    # All existing payload checks run unchanged at the declared expanded width.
    return check_payload(initial,candidate,'readout')


def main():
    recovery=json.loads(PLAN.read_text())
    for path,digest in recovery['input_sha256'].items():assert sha256_file(Path(path))==digest,path
    plan=json.loads(budget.PLAN.read_text());torch.set_num_threads(plan['threads'])
    root=budget.ROOT/'wide';out=root/'embedding';checkpoint=out/'candidate.pt'
    with patch.object(original,'ROOT',budget.ROOT),patch.object(original,'PLAN',budget.PLAN):original.check(plan)
    optimizer=torch.load(out/'optimizer-final.pt',map_location='cpu',weights_only=True)
    assert sorted({int(s['step']) for s in optimizer['state'].values()})==[plan['steps']]
    assert all(v.device.type=='cpu' for s in optimizer['state'].values() for v in s.values() if isinstance(v,torch.Tensor))
    preserved=check_expanded_payload(plan['parent'],budget.ROOT/'expanded-initial.pt',checkpoint,recovery['added_parameters'])
    brain=budget.load_wide(plan,checkpoint);budget.readout.CONFIGURE(brain,'readout',plan['rates'])
    reference=budget.wide_parent(plan);budget.readout.CONFIGURE(reference,'readout',plan['rates'])
    frozen=[n for n,p in brain.named_parameters() if not p.requires_grad]
    assert all(torch.equal(dict(brain.named_parameters())[n],dict(reference.named_parameters())[n]) for n in frozen)
    raw=language_loss(brain);assert raw==language_loss(reference)
    checks={};data={}
    with patch.object(original,'ROOT',root):
        for name in ['rehearsal','contrast']:
            rows=original.rows(name);data[name]=rows
            cache=torch.load(root/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
            indices=response_indices(brain,rows,cache['labels']);checks[name]={'first':verify_cache(brain,rows,cache,indices)}
            if name=='contrast':
                samples=rows[-12:];positions=torch.cat(indices[-12:]);subset={k:v[positions] for k,v in cache.items()}
                checks[name]['added_tail']=verify_cache(brain,samples,subset,response_indices(brain,samples,subset['labels']))
    a=motor_outputs(brain,data['rehearsal'][:24]);b=motor_outputs(reference,data['rehearsal'][:24])
    assert all(torch.equal(x,y) for l,r in zip(a,b,strict=True) for x,y in zip(l,r,strict=True))
    log=Path(recovery['failed_log']).read_text();matches=re.findall(r'^embedding 2048 (\S+) (\S+)$',log,re.M);assert len(matches)==1
    assert 'AssertionError: bridge_parameter_count' in log
    result={'steps':plan['steps'],'seconds':float(matches[0][1]),'final_logged_augmented_loss':float(matches[0][0]),
        'per_step_losses_unavailable_after_audit_exception':True,'frozen_parameters_exact':True,'raw_language_losses':raw,'motor_cases':24,
        'preserved_tensors':len(preserved),'cache_gradient_checks':checks,'candidate_sha256':sha256_file(checkpoint),
        'scope':'Post-training audit recovery only. Same saved candidate/optimizer, no repeated training or updates; original failed log preserved. Count invariant replaced by declared exact width delta and unchanged frozen-payload checks against expanded initializer.',
        'recovery_protocol_sha256':sha256_file(PLAN)}
    assert not (out/'training.json').exists();write_json(out/'training.json',result)
    write_json(root/'constraint-check.json',{'trained_parameters':sum(p.numel() for p in brain.parameters() if p.requires_grad),
        'trainable_parameter_tensors':[n for n,p in brain.named_parameters() if p.requires_grad],
        'all_frozen_parameters_exact':True,'frozen_parameter_tensors':len(frozen),'new_optimizer_steps':plan['steps'],
        'initialization_sha256':sha256_file(Path(plan['parent'])),'expanded_initializer_sha256':sha256_file(budget.ROOT/'expanded-initial.pt'),
        'optimizer_final_sha256':sha256_file(out/'optimizer-final.pt'),'declared_added_parameters':recovery['added_parameters'],'recovery_protocol_sha256':sha256_file(PLAN)})
    with patch.object(original,'ROOT',budget.ROOT),patch.object(original,'PLAN',budget.PLAN):original.evaluate(brain,plan,out,'embedding')
    assert sha256_file(checkpoint)==recovery['input_sha256'][str(checkpoint)]
    assert sha256_file(out/'optimizer-final.pt')==recovery['input_sha256'][str(out/'optimizer-final.pt')]


if __name__=='__main__':main()
