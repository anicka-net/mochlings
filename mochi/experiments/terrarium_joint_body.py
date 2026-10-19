"""Standalone learned physiological coding feasibility; no controller training."""
from itertools import product
import json
from pathlib import Path
import shutil
import statistics
import time
import torch
from torch import nn
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.core.physiology import BodyState
from mochi.experiments.terrarium_dialogue import body_replies
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/joint-body-feasibility-20261014.json')
ROOT=Path('runs/joint-body-feasibility-20261014')
FIELDS=['energy','hunger','fatigue','curiosity']


class IndependentBodyHead(nn.Module):
    """Known physiological dependencies; only the two affine thresholds learn."""
    def __init__(self,dtype=torch.float32):
        super().__init__()
        self.weight=nn.Parameter(torch.zeros(2,dtype=dtype,device='cpu'))
        self.bias=nn.Parameter(torch.zeros(2,dtype=dtype,device='cpu'))

    def forward(self,body):return body[...,1:3]*self.weight+self.bias


def make_head(family,dtype=torch.float64):
    if family=='independent':return IndependentBodyHead(dtype)
    assert family=='full'
    head=nn.Linear(4,2,device='cpu',dtype=dtype)
    with torch.no_grad():head.weight.zero_();head.bias.zero_()
    return head


def fold(head,mean,scale,family):
    result=make_head(family,torch.float32)
    with torch.no_grad():
        if family=='independent':
            weight=head.weight/scale[1:3];bias=head.bias-weight*mean[1:3]
        else:
            weight=head.weight/scale;bias=head.bias-weight@mean
        result.weight.copy_(weight.float());result.bias.copy_(bias.float())
    return result.requires_grad_(False).eval()


def labels(body):
    # Offline supervision from the established observable-body task definition.
    result=[]
    for values in body.tolist():
        reply=body_replies(BodyState(**dict(zip(FIELDS,values,strict=True))))
        result.append([float(reply['hungry']=='Yes.'),float(reply['sleepy']=='Yes.')])
    return torch.tensor(result,dtype=torch.float64,device='cpu')


def joint(bits):return bits[:,0].long()+2*bits[:,1].long()


def measure(head,body,truth):
    with torch.no_grad():pred=head(body.float())>=0
    actual=truth.bool();correct=(pred==actual).all(-1)
    return {'joint_correct':int(correct.sum()),'total':len(body),
        'hungry_correct':int((pred[:,0]==actual[:,0]).sum()),'sleepy_correct':int((pred[:,1]==actual[:,1]).sum()),
        'by_joint_class':{str(c):{'correct':int(correct[joint(actual)==c].sum()),'total':int((joint(actual)==c).sum())} for c in range(4)}}


def fit(family,body,truth,options):
    mean=body.mean(0);scale=body.std(0,correction=0);assert bool((scale>0).all())
    x=(body-mean)/scale;head=make_head(family);losses=[]
    optimizer=torch.optim.LBFGS(head.parameters(),**options)
    def closure():
        optimizer.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(head(x),truth)
        assert torch.isfinite(loss);loss.backward();losses.append(float(loss.detach()))
        return loss.detach()
    optimizer.step(closure)
    state=optimizer.state[next(head.parameters())]
    assert state['func_evals']==len(losses)
    return fold(head,mean,scale,family),{'closure_losses':losses,'iterations':state['n_iter'],'function_evaluations':state['func_evals'],
        'standardized_parameters':{k:v.detach().tolist() for k,v in head.state_dict().items()},'mean':mean.tolist(),'scale':scale.tolist(),
        'effective_trainable_parameters':sum(p.numel() for p in head.parameters())},head


def main():
    plan=json.loads(PLAN.read_text())
    for p,h in plan['input_sha256'].items():assert sha256_file(Path(p))==h,p
    torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    ROOT.mkdir(exist_ok=False);shutil.copyfile(PLAN,ROOT/'protocol.json');shutil.copyfile(__file__,ROOT/'executed-source.py')
    episodes=json.loads(Path(plan['training_episodes']).read_text())
    native=torch.tensor(sorted({tuple(t['observation']['body_state'][k] for k in FIELDS) for ep in episodes for t in ep['turns']}),dtype=torch.float64,device='cpu')
    calibration=torch.tensor(list(product(*(plan['calibration_grid'][k] for k in FIELDS))),dtype=torch.float64,device='cpu')
    test=torch.tensor(list(product(*(plan['test_grid'][k] for k in FIELDS))),dtype=torch.float64,device='cpu')
    assert [len(native),len(calibration),len(test)]==plan['expected_fixture_sizes']
    native_y=labels(native);calibration_y=labels(calibration);test_y=labels(test)
    train_values={tuple(v) for v in torch.cat([native,calibration]).tolist()}
    assert not train_values&{tuple(v) for v in test.tolist()}
    native_hf={(v[1],v[2]) for v in native.tolist()};calibration_hf={(v[1],v[2]) for v in calibration.tolist()}
    unseen=torch.tensor([(v[1],v[2]) not in native_hf|calibration_hf for v in test.tolist()]);assert unseen.any() and (~unseen).any()
    write_json(ROOT/'fixtures.json',{'native':native.tolist(),'calibration':calibration.tolist(),'test':test.tolist(),
        'native_labels':native_y.tolist(),'calibration_labels':calibration_y.tolist(),'test_labels':test_y.tolist(),
        'test_unseen_hunger_fatigue':unseen.tolist(),'field_order':FIELDS,'joint_order':['neither','hungry_only','sleepy_only','both']})
    reference=torch.load(plan['reference_checkpoint'],map_location='cpu',weights_only=True)
    old=nn.Sequential(nn.Linear(4,16),nn.ReLU(),nn.Linear(16,3))
    old.load_state_dict({k:v for k,v in reference['speech_start_head'].items() if k in old.state_dict()});old.requires_grad_(False).eval()
    old_before={k:v.clone() for k,v in old.state_dict().items()}
    results={};primary=None
    experiments=[(f'{family}_{data}',family,data,False) for family in ['full','independent'] for data in ['native','calibrated']]+[('shuffled_independent_calibrated','independent','calibrated',True)]
    start=time.perf_counter()
    for name,family,data,shuffle in experiments:
        assert time.perf_counter()-start<plan['wall_seconds']
        x=native if data=='native' else torch.cat([native,calibration]);y=native_y if data=='native' else torch.cat([native_y,calibration_y])
        if shuffle:y=y[torch.randperm(len(y),generator=torch.Generator().manual_seed(plan['shuffle_seed']))]
        head,training,standardized=fit(family,x,y,plan['optimizer'])
        normalized=(torch.cat([x,test])-torch.tensor(training['mean'],dtype=torch.float64))/torch.tensor(training['scale'],dtype=torch.float64)
        with torch.no_grad():assert torch.equal(standardized(normalized)>=0,head(torch.cat([x,test]).float())>=0)
        path=ROOT/f'{name}.pt';torch.save({'family':family,'state_dict':head.state_dict()},path)
        payload=torch.load(path,map_location='cpu',weights_only=True);restored=make_head(payload['family'],torch.float32);restored.load_state_dict(payload['state_dict']);restored.requires_grad_(False).eval()
        with torch.no_grad():
            logits=head(test.float());assert torch.equal(logits,restored(test.float()))
            pred=joint(logits>=0)
        groups={(h,f):[i for i,v in enumerate(test.tolist()) if v[1]==h and v[2]==f] for h,f in sorted({(v[1],v[2]) for v in test.tolist()})}
        flips=sum(len(set(pred[ids].tolist()))>1 for ids in groups.values())
        results[name]={'family':family,'data':data,'shuffle':shuffle,'training':training,'training_fit':measure(head,x,y),
            'native':measure(head,native,native_y),'all_test':measure(head,test,test_y),'unseen_hf':measure(head,test[unseen],test_y[unseen]),
            'seen_hf_new_nuisance':measure(head,test[~unseen],test_y[~unseen]),'nuisance_groups_with_joint_flips':flips,'nuisance_groups':len(groups),
            'folded_state':{k:v.tolist() for k,v in head.state_dict().items()},'fp32_parameter_bytes':sum(p.numel()*p.element_size() for p in head.parameters()),
            'float32_folded_decisions_exact':True,'serialized_logits_exact':True,'checkpoint_sha256':sha256_file(path)}
        write_json(ROOT/f'{name}-result.json',results[name])
        print(name,{k:results[name][k] for k in ['training_fit','all_test','unseen_hf','nuisance_groups_with_joint_flips']},flush=True)
        if name==plan['primary']:primary=restored
    assert primary is not None
    with torch.no_grad():
        oracle=torch.stack([test[:,1]>=plan['oracle_thresholds'][0],test[:,2]>=plan['oracle_thresholds'][1]],-1)
        assert torch.equal(oracle,test_y.bool())
        old_results={}
        for name,x,y in [('native',native,native_y),('test',test,test_y)]:
            pred=old(x.float()).argmax(-1);gold=torch.where(y[:,1].bool(),1,torch.where(y[:,0].bool(),0,2))
            old_results[name]={'priority_correct':int((pred==gold).sum()),'total':len(x),
                'old_category_by_true_joint':[[int(((pred==c)&(joint(y)==j)).sum()) for j in range(4)] for c in range(3)]}
        example=test[:1].float()
        for _ in range(plan['benchmark_warmups']):primary(example)
        timings=[]
        for _ in range(plan['benchmark_repeats']):
            t=time.perf_counter()
            for _ in range(plan['benchmark_batch']):primary(example)
            timings.append((time.perf_counter()-t)/plan['benchmark_batch'])
    assert all(torch.equal(v,old.state_dict()[k]) for k,v in old_before.items())
    candidate=results[plan['primary']];null=results['shuffled_independent_calibrated']
    passed=(candidate['native']['joint_correct']==len(native) and candidate['all_test']['joint_correct']==len(test)
        and candidate['nuisance_groups_with_joint_flips']==0 and null['all_test']['joint_correct']/len(test)<=plan['maximum_shuffle_rate']
        and statistics.median(timings)<=plan['maximum_single_head_seconds'])
    assert sha256_file(Path(plan['reference_checkpoint']))==plan['input_sha256'][plan['reference_checkpoint']]
    write_json(ROOT/'results.json',{'experiments':results,'primary':plan['primary'],'feasibility_passed':passed,'oracle_correct':len(test),
        'reference_priority_head':old_results,'reference_head_exact':True,'test_training_vectors_disjoint':True,
        'cpu_head_seconds':timings,'median_single_head_seconds':statistics.median(timings),'protocol_sha256':sha256_file(PLAN),
        'fixture_sha256':sha256_file(ROOT/'fixtures.json'),'scope':plan['claim_boundary']})
    print('feasibility',passed,flush=True)


if __name__=='__main__':main()
