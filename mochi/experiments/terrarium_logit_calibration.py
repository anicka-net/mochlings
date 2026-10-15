"""CPU convex calibration of speech-token scores on a wholly frozen controller."""
import argparse
import json
import time
import statistics
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_body_contrasts import response_indices,fit
from mochi.experiments.terrarium_dialogue import evaluate,metrics
from mochi.experiments.terrarium_repair import write_json,language_loss
from mochi.experiments.terrarium_width_recovery import check_expanded_payload

PLAN=Path('research/tasks/logit-calibration-plan-20261015.json')
ROOT=Path('runs/logit-calibration-20261015')
NATIVE_LOADER=retention.LOADER
CHECK_PAYLOAD=original.validation.check_payload


def latent(brain,h,f,u):
    condition=brain.speech_readout_conditioner(f)+brain.speech_body_conditioner[2](brain.speech_body_features(f[...,:4]))+brain.speech_utterance_conditioner(u)
    if h.ndim==3:condition=condition.unsqueeze(1)
    return brain.speech_readout[1](brain.speech_readout[0](h)+condition)


def compressed_loss(bank,outside,correction,targets,weights,penalty):
    scores=bank+correction
    nll=torch.logaddexp(torch.logsumexp(scores,dim=-1),outside)-scores.gather(1,targets[:,None]).squeeze(1)
    return (weights*(nll+penalty*correction.square().mean(-1))).sum()


def install(brain,ids):
    head=nn.Linear(64,len(ids),device='cpu')
    with torch.no_grad():head.weight.zero_();head.bias.zero_()
    brain.speech_readout.add_module('logit_calibrator',head)
    brain.speech_readout.register_buffer('calibration_token_ids',ids.clone())
    native=brain.speech_logits
    def logits(h,f,u=None):
        assert u is not None
        value=native(h,f,u)
        return value.index_add(-1,brain.speech_readout.calibration_token_ids,head(latent(brain,h,f,u)))
    brain.speech_logits=logits
    save=brain.save_bridge_checkpoint
    def calibrated_save(path,extra_meta=None):
        save(path,extra_meta={**(extra_meta or {}),'experimental_loader_required':True,'experimental_loader':'mochi.experiments.terrarium_logit_calibration.load_calibrated','speech_logit_calibration':True})
    brain.save_bridge_checkpoint=calibrated_save


def load_calibrated(plan,path):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    assert payload['metadata']['speech_logit_calibration']
    brain=NATIVE_LOADER(plan,reset=False);install(brain,payload['speech_readout']['calibration_token_ids']);brain.load_bridge_checkpoint(path);return brain.requires_grad_(False)


def check_payload(plan,path):
    initial=ROOT/'calibration-initial.pt';delta=json.loads((ROOT/'vocabulary.json').read_text())['added_parameters']
    protected=check_expanded_payload(plan['parent'],initial,path,delta)
    left=torch.load(plan['parent'],map_location='cpu',weights_only=True);right=torch.load(path,map_location='cpu',weights_only=True)
    for name,a in left.items():
        if name in ['metadata','bridge_parameter_count']:continue
        if isinstance(a,dict):
            for key,value in a.items():
                if isinstance(value,torch.Tensor):assert torch.equal(value,right[name][key]),(name,key)
    return protected


def prepare(p):
    retention.prepare(p);brain=NATIVE_LOADER(p,reset=False).eval().requires_grad_(False)
    datasets={n:original.rows(n) for n in ['rehearsal','contrast']};caches={n:torch.load(ROOT/f'embedding-{n}-cache.pt',map_location='cpu',weights_only=True) for n in datasets}
    ids=torch.unique(torch.cat([c['labels'] for c in caches.values()]),sorted=True);assert 1<len(ids)<256
    write_json(ROOT/'vocabulary.json',{'token_ids':ids.tolist(),'tokens':len(ids),'added_parameters':65*len(ids),'source':'Only existing training reply+EOS tokenizer IDs, not question types or response templates.'})
    # Original controller tensors remain frozen throughout fitting and inference.
    install(brain,ids);initial=ROOT/'calibration-initial.pt';brain.save_bridge_checkpoint(initial)
    native=NATIVE_LOADER(p,reset=False).eval()
    cache=caches['contrast'];selection=torch.cat([torch.arange(512),torch.arange(len(cache['labels'])-512,len(cache['labels']))])
    with torch.no_grad():
        for start in range(0,len(selection),128):
            h,f,u=[cache[k][selection[start:start+128]] for k in ['hidden','sensory','utterances']]
            assert torch.equal(brain.speech_logits(h,f,u),native.speech_logits(h,f,u))
    protected=check_payload(p,initial);restored=load_calibrated(p,initial)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in brain.state_dict().items())
    try:NATIVE_LOADER({**p,'parent':str(initial)},reset=False)
    except ValueError:pass
    else:raise AssertionError('Native strict loader must reject calibration keys')
    replies=evaluate(restored,json.loads(Path(p['original_fixture']).read_text())[:3]);archive=json.loads(Path(p['initial_original_archive']).read_text())[:3]
    assert [t['generated'] for e in replies for t in e['turns']]==[t['generated'] for e in archive for t in e['turns']]
    write_json(ROOT/'feature-preflight.json',{'initial_token_logits_exact':1024,'initial_original_replies_exact':15,'all_original_payload_tensors_exact':True,'protected_payload_tensors':len(protected),'ordinary_loader_rejected':True,'state_roundtrip_exact':True})
    times={'native':[],'calibrated':[]}
    with torch.no_grad():
        h,f,u=[cache[k][:1] for k in ['hidden','sensory','utterances']]
        for _ in range(20):native.speech_logits(h,f,u);brain.speech_logits(h,f,u)
        for _ in range(7):
            for name,model in [('native',native),('calibrated',brain)]:
                start=time.perf_counter()
                for _ in range(50):model.speech_logits(h,f,u)
                times[name].append((time.perf_counter()-start)/50)
    medians={k:statistics.median(v) for k,v in times.items()};ratio=medians['calibrated']/medians['native']
    write_json(ROOT/'cpu-preflight.json',{'seconds':times,'medians':medians,'ratio':ratio,'threads':2,'device':'cpu','scope':'Full cached-hidden single-token speech_logits only, not ancestor forward/full reply.'})
    assert medians['calibrated']<=.02 and ratio<=1.25
    arrays={k:[] for k in ['z','bank','outside','labels','weights']};baseline_fit={};normalizer_error=0.
    for name,rows in datasets.items():
        cache=caches[name];indices=response_indices(native,rows,cache['labels']);baseline_fit[name]=fit(native,cache,rows,indices)
        schedule=json.loads((ROOT/('schedule.json' if name=='rehearsal' else 'contrast-schedule.json')).read_text());weights=torch.zeros(len(cache['labels']),dtype=torch.float64)
        other='contrast' if name=='rehearsal' else 'rehearsal';other_rows=datasets[other];oi=response_indices(native,other_rows,caches[other]['labels']);other_schedule=json.loads((ROOT/('schedule.json' if other=='rehearsal' else 'contrast-schedule.json')).read_text())
        for batch,other_batch in zip(schedule,other_schedule,strict=True):
            pos=torch.cat([indices[i] for i in batch]);tokens=len(pos)+sum(len(oi[i]) for i in other_batch)
            weights.index_add_(0,pos,torch.full((len(pos),),1/(len(schedule)*tokens),dtype=torch.float64))
        assert (weights>0).all()
        with torch.no_grad():
            for start in range(0,len(cache['labels']),128):
                h,f,u=[cache[k][start:start+128] for k in ['hidden','sensory','utterances']];z=latent(native,h,f,u);scores=native.speech_logits(h,f,u).double();full_normalizer=torch.logsumexp(scores,dim=-1);bank=scores[:,ids].clone();scores[:,ids]=-torch.inf;outside=torch.logsumexp(scores,dim=-1)
                decomposed=torch.logaddexp(torch.logsumexp(bank,dim=-1),outside);torch.testing.assert_close(full_normalizer,decomposed,atol=1e-10,rtol=1e-10);normalizer_error=max(normalizer_error,float((full_normalizer-decomposed).abs().max()))
                arrays['z'].append(z);arrays['bank'].append(bank);arrays['outside'].append(outside)
        arrays['labels'].append(torch.searchsorted(ids,cache['labels']));arrays['weights'].append(weights)
    values={k:torch.cat(v) for k,v in arrays.items()};assert abs(float(values['weights'].sum())-1)<1e-9
    torch.save(values,ROOT/'fit-inputs.pt');write_json(ROOT/'baseline-training-fit.json',baseline_fit)
    write_json(ROOT/'fit-input-receipt.json',{'sha256':sha256_file(ROOT/'fit-inputs.pt'),'tokens':len(values['labels']),'weighted_schedule_steps':p['steps'],'weights_sum':float(values['weights'].sum()),'all_rows_covered':True,'all_token_normalizer_max_error':normalizer_error})


def train(p):
    values=torch.load(ROOT/'fit-inputs.pt',map_location='cpu',weights_only=True);k=len(json.loads((ROOT/'vocabulary.json').read_text())['token_ids'])
    head=nn.Linear(64,k,dtype=torch.float64,device='cpu');nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    z,bank,outside,labels,weights=[values[n].double() if n not in ['labels'] else values[n] for n in ['z','bank','outside','labels','weights']]
    optimizer=torch.optim.LBFGS(head.parameters(),lr=1,max_iter=p['fit_iterations'],max_eval=p['fit_evaluations'],tolerance_grad=1e-7,tolerance_change=1e-10,history_size=20,line_search_fn='strong_wolfe')
    losses=[];start=time.perf_counter();out=ROOT/'calibrated';out.mkdir(exist_ok=False);complete=False
    try:
        def closure():
            assert time.perf_counter()-start<p['fit_wall_seconds']
            optimizer.zero_grad(set_to_none=True);value=compressed_loss(bank,outside,head(z),labels,weights,p['logit_penalty']);assert torch.isfinite(value);value.backward();losses.append(float(value.detach()));return value
        optimizer.step(closure);complete=True
    finally:
        torch.save(head.state_dict(),out/'head-fit.pt');torch.save(optimizer.state_dict(),out/'optimizer-final.pt');write_json(out/'optimization-receipt.json',{'complete':complete,'closure_losses':losses,'seconds':time.perf_counter()-start,'algorithm':'Full-corpus weighted convex LBFGS on frozen-controller features; not an AdamW-budget-matched continuation.'})
    brain=load_calibrated(p,ROOT/'calibration-initial.pt').eval().requires_grad_(False)
    with torch.no_grad():brain.speech_readout.logit_calibrator.load_state_dict({n:v.float() for n,v in head.state_dict().items()})
    path=out/'candidate.pt';brain.save_bridge_checkpoint(path,extra_meta={'experiment_plan_sha256':sha256_file(PLAN),'question_feature_mode':'embedding','optimized_parameter_count':65*k,'all_original_parameters_frozen':True})
    check_payload(p,path);scores={}
    for name in ['rehearsal','contrast']:
        rows=original.rows(name);cache=torch.load(ROOT/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True);scores[name]=fit(brain,cache,rows,response_indices(brain,rows,cache['labels']))
    baseline=json.loads((ROOT/'baseline-training-fit.json').read_text());fit_gate=all(scores[n]['all']['correct']>=baseline[n]['all']['correct'] for n in scores)
    write_json(out/'training-fit-gate.json',{'baseline':baseline,'calibrated':scores,'passed':fit_gate})
    if not fit_gate:return
    reference=NATIVE_LOADER(p,reset=False).eval().requires_grad_(False)
    assert all(torch.equal(v,dict(brain.named_parameters())[name]) for name,v in reference.named_parameters())
    raw=language_loss(reference);assert language_loss(brain)==raw
    rows=original.rows('rehearsal');motor=original.validation.motor_outputs(reference,rows[:24]);other=original.validation.motor_outputs(brain,rows[:24])
    assert all(torch.equal(a,b) for x,y in zip(motor,other,strict=True) for a,b in zip(x,y,strict=True))
    checks={};brain.speech_readout.logit_calibrator.requires_grad_(True)
    for name in ['rehearsal','contrast']:
        rows=original.rows(name);cache=torch.load(ROOT/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True);indices=response_indices(brain,rows,cache['labels']);checks[name]={}
        for label,selected in [('first',list(range(12))),('tail',list(range(len(rows)-12,len(rows))))]:
            samples=[rows[i] for i in selected];positions=torch.cat([indices[i] for i in selected]);subset={k:v[positions] for k,v in cache.items()}
            checks[name][label]=history.verify_cache(brain,samples,subset,response_indices(brain,samples,subset['labels']))
    brain.speech_readout.logit_calibrator.requires_grad_(False)
    write_json(out/'invariant-gate.json',{'all_original_model_parameters_exact':True,'original_parameter_tensor_count':len(list(reference.parameters())),'raw_language_losses':raw,'motor_cases_exact':24,'cache_ce_gradient_checks':checks,'scope':'Alloldcontrollerparametersfrozen; twoheadparametersonly optimized in independentfloat64fit thenserializedfloat32.'})
    gold=json.loads(Path(p['original_fixture']).read_text());replay=evaluate(brain,gold);write_json(out/'preflight-original-transcripts.json',replay);m=metrics(replay);passed=m['turn_rate']==1 and m['episode_rate']==1;write_json(out/'preflight-original-gate.json',{'metrics':m,'passed':passed})
    if not passed:return
    original.evaluate(brain,p,out,'embedding')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','native','initial']);a=parser.parse_args();p=json.loads(PLAN.read_text());retention.check(p);assert sha256_file(Path(__file__))==p['logit_calibration_source_sha256'];torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if a.operation=='prepare':prepare(p)
        elif a.operation=='train':train(p)
        else:
            assert (ROOT/'calibrated/preflight-original-gate.json').exists() and json.loads((ROOT/'calibrated/preflight-original-gate.json').read_text())['passed']
            assert json.loads((ROOT/'calibrated/training-fit-gate.json').read_text())['passed']
            original.check(p);out=ROOT/a.operation;out.mkdir(exist_ok=False);parent=p['parent'] if a.operation=='initial' else p['native_candidate'];original.evaluate(NATIVE_LOADER({**p,'parent':parent},reset=False),p,out,'embedding')

if __name__=='__main__':main()
