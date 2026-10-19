"""Matched novel-wording fits with and without explicit old-decision penalties."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from unittest.mock import patch
import torch
from torch import nn
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_language_coverage as study
from mochi.experiments.terrarium_body_contrasts import response_indices,fit
from mochi.experiments.terrarium_dialogue import evaluate,metrics
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/decision-retention-plan-20261016.json')
ROOT=Path('runs/decision-retention-20261016')


def decision_penalty(bank,correction,labels,protected,baseline_gold,margin):
    """Sum of squared violations; full-vocabulary outsiders never receive corrections."""
    scores=bank[protected]+correction[protected];gold_labels=labels[protected]
    gold=scores.gather(1,gold_labels[:,None]).squeeze(1)
    rivals=scores.scatter(1,gold_labels[:,None],-torch.inf).max(1).values
    gold_correction=correction[protected].gather(1,gold_labels[:,None]).squeeze(1)
    bank_violation=torch.relu(margin-(gold-rivals))
    outside_violation=torch.relu(baseline_gold-gold_correction)
    return (bank_violation.square()+outside_violation.square()).sum()


def prepare(p):
    study.cal.retention.prepare(p)
    source=Path(p['data_root'])/'novel'
    for arm in p['penalties']:
        out=ROOT/arm;out.mkdir()
        for name in ['added-rows.json','added-cache.pt','added-fit-inputs.pt']:(out/name).symlink_to((source/name).resolve())
    brain=study.gated.load_gated(p,Path(p['baseline_candidate']))
    protected=[];counts={}
    for name in ['rehearsal','contrast']:
        rows=study.cal.original.rows(name)
        cache=torch.load(ROOT/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
        positions=response_indices(brain,rows,cache['labels'])
        pred=torch.load(Path(p['baseline_prediction_root'])/f'baseline-{name}-predictions.pt',map_location='cpu',weights_only=True)
        assert len(pred)==len(cache['labels'])
        mask=torch.zeros(len(pred),dtype=torch.bool);correct=0
        for pos in positions:
            if torch.equal(pred[pos],cache['labels'][pos]):mask[pos]=True;correct+=1
        assert correct==p['baseline_training_fit'][name]
        protected.append(mask);counts[name]={'correct_rows':correct,'protected_tokens':int(mask.sum())}
    old=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True)
    x=torch.load(p['old_gated_features'],map_location='cpu',weights_only=True).double()
    with torch.no_grad():
        correction=brain.speech_readout.body_gated_calibrator.double()(x)
        mask=torch.cat(protected)
        gold=correction[mask].gather(1,old['labels'][mask,None]).squeeze(1)
        value=decision_penalty(old['bank'],correction,old['labels'],mask,gold,p['decision_margin'])
    torch.save({'protected':mask,'baseline_gold':gold},ROOT/'decision-constraints.pt')
    write_json(ROOT/'constraint-receipt.json',{'counts':counts,'protected_tokens':int(mask.sum()),'old_tokens':len(mask),'initial_unscaled_penalty':float(value),'constraints_sha256':sha256_file(ROOT/'decision-constraints.pt'),'outside_rule':'Old gold correction must not decrease from baseline; outside-bank native logits are frozen. Bank rivals must remain at least margin below gold. Finite penalties are not hard guarantees; actual FP32 whole-reply gates remain authoritative.'})


def arrays(p):
    old=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True)
    extra=torch.load(Path(p['data_root'])/'novel/added-fit-inputs.pt',map_location='cpu',weights_only=True)
    old_x=torch.load(p['old_gated_features'],map_location='cpu',weights_only=True)
    values={k:torch.cat([old_x if k=='z' else old[k],extra[k]]) for k in old}
    n=len(old['labels']);values['weights'][:n]*=1-p['new_mass'];values['weights'][n:]*=p['new_mass']
    values['z']=values['z'].double()
    return values,n


def train(p,arm):
    out=ROOT/arm;assert not (out/'optimization-receipt.json').exists()
    v,n=arrays(p);c=torch.load(ROOT/'decision-constraints.pt',map_location='cpu',weights_only=True)
    baseline=study.gated.load_gated(p,Path(p['baseline_candidate']))
    head=nn.Linear(192,49,dtype=torch.float64,device='cpu')
    head.load_state_dict({k:t.double() for k,t in baseline.speech_readout.body_gated_calibrator.state_dict().items()})
    opt=torch.optim.LBFGS(head.parameters(),lr=1,max_iter=p['fit_iterations'],max_eval=p['fit_evaluations'],tolerance_grad=1e-7,tolerance_change=1e-10,history_size=20,line_search_fn='strong_wolfe')
    losses=[];start=time.perf_counter();complete=False
    try:
        def closure():
            assert time.perf_counter()-start<p['fit_wall_seconds'];opt.zero_grad(set_to_none=True)
            correction=head(v['z'])
            base=study.cal.compressed_loss(v['bank'],v['outside'],correction,v['labels'],v['weights'],p['logit_penalty'])
            penalty=decision_penalty(v['bank'][:n],correction[:n],v['labels'][:n],c['protected'],c['baseline_gold'],p['decision_margin'])
            loss=base+p['penalties'][arm]*penalty
            assert torch.isfinite(loss);loss.backward()
            losses.append({'total':float(loss.detach()),'base':float(base.detach()),'decision_penalty':float(penalty.detach())});return loss
        opt.step(closure);complete=True
    finally:
        torch.save(head.state_dict(),out/'head-fit.pt');torch.save(opt.state_dict(),out/'optimizer-final.pt')
        write_json(out/'optimization-receipt.json',{'complete':complete,'seconds':time.perf_counter()-start,'closure_losses':losses,'penalty_weight':p['penalties'][arm]})
    baseline.speech_readout.body_gated_calibrator.load_state_dict({k:t.float() for k,t in head.state_dict().items()})
    baseline.save_bridge_checkpoint(out/'candidate.pt',extra_meta={'decision_retention_plan_sha256':sha256_file(PLAN),'penalty_weight':p['penalties'][arm],'starting_candidate_sha256':sha256_file(Path(p['baseline_candidate']))})


def gates(p,arm):
    out=ROOT/arm;path=out/'candidate.pt';brain=study.gated.load_gated(p,path)
    baseline=study.gated.load_gated(p,Path(p['baseline_candidate']))
    assert len(study.gated.payload(p,path,'learned'))==54
    assert all(torch.equal(v,dict(brain.named_parameters())[k]) for k,v in baseline.named_parameters() if not k.startswith('speech_readout.body_gated_calibrator.'))
    fits={};data={};caches={}
    for name in ['rehearsal','contrast']:
        data[name]=study.cal.original.rows(name)
        caches[name]=torch.load(ROOT/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
    with patch.object(study.cal.history,'ROOT',out):data['added']=study.cal.history.load_rows('added')
    caches['added']=torch.load(out/'added-cache.pt',map_location='cpu',weights_only=True)
    lost={}
    for name in data:
        cache=caches[name];positions=response_indices(brain,data[name],cache['labels'])
        if name=='added':fits[name]=fit(brain,cache,data[name],positions);continue
        reference=torch.load(Path(p['baseline_prediction_root'])/f'baseline-{name}-predictions.pt',map_location='cpu',weights_only=True)
        with torch.no_grad():
            predictions=torch.cat([brain.speech_logits(cache['hidden'][i:i+128],cache['sensory'][i:i+128],cache['utterances'][i:i+128]).argmax(-1) for i in range(0,len(cache['labels']),128)])
        counts=defaultdict(lambda:{'correct':0,'total':0});lost[name]=[]
        for i,(row,pos) in enumerate(zip(data[name],positions,strict=True)):
            good=torch.equal(predictions[pos],cache['labels'][pos])
            if torch.equal(reference[pos],cache['labels'][pos]) and not good:lost[name].append(i)
            for kind in ['all',row['kind']]:counts[kind]['correct']+=int(good);counts[kind]['total']+=1
        fits[name]=dict(counts)
        torch.save(predictions,out/f'{name}-predictions.pt')
    passed=all(fits[n]['all']['correct']>=p['baseline_training_fit'][n] for n in ['rehearsal','contrast']) and fits['added']['all']['correct']>=p['minimum_added_fit'] and not any(lost.values())
    write_json(out/'training-fit-gate.json',{'fits':fits,'lost_baseline_correct_rows':lost,'passed':passed})
    if not passed:
        write_json(out/'final-gate.json',{'passed':False,'reason':'training_fit'});return
    assert study.cal.language_loss(brain)==study.cal.language_loss(baseline)
    a=study.cal.original.validation.motor_outputs(brain,data['rehearsal'][:24]);b=study.cal.original.validation.motor_outputs(baseline,data['rehearsal'][:24])
    assert all(torch.equal(x,y) for aa,bb in zip(a,b,strict=True) for x,y in zip(aa,bb,strict=True))
    checks={n:study.cache_checks(brain,data[n],caches[n]) for n in data}
    write_json(out/'invariant-gate.json',{'all_131_nonhead_parameter_tensors_exact':True,'protected_payload_tensors':54,'raw_language_losses_exact':28,'motor_cases_exact':24,'cache_gradient_checks':checks})
    replay=evaluate(brain,json.loads(Path(p['original_fixture']).read_text()));write_json(out/'preflight-original-transcripts.json',replay);m=metrics(replay)
    write_json(out/'final-gate.json',{'passed':m['turn_rate']==m['episode_rate']==1,'original_metrics':m})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','gates','score']);parser.add_argument('--arm',choices=['unconstrained','retained']);a=parser.parse_args();p=json.loads(PLAN.read_text())
    study.cal.retention.check(p)
    for f,digest in p['decision_input_sha256'].items():assert sha256_file(Path(f))==digest,f
    torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(study.cal.retention,'ROOT',ROOT),patch.object(study.cal.retention,'PLAN',PLAN),patch.object(study.cal.original,'ROOT',ROOT),patch.object(study.cal.original,'PLAN',PLAN):
        if a.operation=='prepare':prepare(p)
        elif a.operation=='train':assert a.arm;train(p,a.arm)
        elif a.operation=='gates':assert a.arm;gates(p,a.arm)
        else:
            assert json.loads((ROOT/'retained/final-gate.json').read_text())['passed']
            names=['baseline','retained']
            if json.loads((ROOT/'unconstrained/final-gate.json').read_text())['passed']:names.append('unconstrained')
            for arm in names:
                out=ROOT/arm;out.mkdir(exist_ok=True);path=Path(p['baseline_candidate']) if arm=='baseline' else out/'candidate.pt'
                study.cal.original.evaluate(study.gated.load_gated(p,path),p,out,'embedding')


if __name__=='__main__':main()
