"""Matched raw/learned physiological gates on a frozen speech latent, CPU only."""
import argparse
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_logit_calibration as cal
from mochi.experiments.terrarium_body_contrasts import response_indices,fit
from mochi.experiments.terrarium_dialogue import evaluate,metrics
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/body-gated-logits-plan-20261016-v2.json')
ROOT=Path('runs/body-gated-logits-20261016-v2')
BASE=Path('runs/logit-calibration-20261015')


def features(z,body,mode,weight,bias):
    # Both controls see the same observable body fields; no query-type routing.
    assert mode in ['raw','learned']
    gates=2*body[...,1:3]-1 if mode=='raw' else 2*((body[...,1:3]*weight+bias)>=0).to(z.dtype)-1
    return torch.cat([z,z*gates[...,0,None],z*gates[...,1,None]],-1)


def install(brain,ids,mode,body_state):
    module=brain.speech_readout
    head=nn.Linear(192,len(ids),device='cpu')
    with torch.no_grad():head.weight.zero_();head.bias.zero_()
    module.add_module('body_gated_calibrator',head)
    module.register_buffer('gated_token_ids',ids.clone())
    for k,v in body_state.items():module.register_buffer('gate_'+k,v.clone())
    native=brain.speech_logits
    def logits(h,f,u=None):
        z=cal.latent(brain,h,f,u);body=f[...,:4]
        if z.ndim==3:body=body.unsqueeze(1)
        x=features(z,body,mode,module.gate_weight,module.gate_bias)
        return native(h,f,u).index_add(-1,module.gated_token_ids,head(x))
    brain.speech_logits=logits
    save=brain.save_bridge_checkpoint
    def gated_save(path,extra_meta=None):
        save(path,extra_meta={**(extra_meta or {}),'body_gate_mode':mode,'experimental_loader_required':True,'experimental_loader':'mochi.experiments.terrarium_body_gated_logits.load_gated'})
    brain.save_bridge_checkpoint=gated_save


def load_gated(p,path):
    value=torch.load(path,map_location='cpu',weights_only=True);s=value['speech_readout']
    expected=torch.load(p['joint_head'],map_location='cpu',weights_only=True)['state_dict']
    assert all(torch.equal(s['gate_'+k],v) for k,v in expected.items())
    assert s['gated_token_ids'].tolist()==json.loads((BASE/'vocabulary.json').read_text())['token_ids']
    b=cal.NATIVE_LOADER(p,reset=False)
    install(b,s['gated_token_ids'],value['metadata']['body_gate_mode'],{k:s['gate_'+k] for k in ['weight','bias']})
    b.load_bridge_checkpoint(path)
    return b.eval().requires_grad_(False)


def payload(p,path,mode):
    kept=cal.check_expanded_payload(p['parent'],ROOT/f'{mode}-initial.pt',path,9457)
    a=torch.load(p['parent'],map_location='cpu',weights_only=True);b=torch.load(path,map_location='cpu',weights_only=True)
    for name,values in a.items():
        if isinstance(values,dict) and name!='metadata':
            for k,v in values.items():
                if isinstance(v,torch.Tensor):assert torch.equal(v,b[name][k]),(name,k)
    return kept


def prepare(p):
    cal.retention.prepare(p)
    values=torch.load(BASE/'fit-inputs.pt',map_location='cpu',weights_only=True)
    body=torch.cat([torch.load(ROOT/f'embedding-{n}-cache.pt',map_location='cpu',weights_only=True)['sensory'][:,:4] for n in ['rehearsal','contrast']])
    assert len(body)==len(values['z'])==75175
    state=torch.load(p['joint_head'],map_location='cpu',weights_only=True)['state_dict']
    ids=torch.tensor(json.loads((BASE/'vocabulary.json').read_text())['token_ids'])
    native=cal.NATIVE_LOADER(p,reset=False).eval().requires_grad_(False)
    cache=torch.load(ROOT/'embedding-contrast-cache.pt',map_location='cpu',weights_only=True)
    timings={};preflights={}
    for mode in ['raw','learned']:
        brain=cal.NATIVE_LOADER(p,reset=False).eval().requires_grad_(False);install(brain,ids,mode,state)
        initial=ROOT/f'{mode}-initial.pt';brain.save_bridge_checkpoint(initial)
        assert len(payload(p,initial,mode))==54
        restored=load_gated(p,initial)
        assert all(torch.equal(v,restored.state_dict()[k]) for k,v in brain.state_dict().items())
        try:cal.NATIVE_LOADER({**p,'parent':str(initial)},reset=False)
        except ValueError:pass
        else:raise AssertionError('Gated checkpoint requires its custom loader')
        with torch.no_grad():
            for positions in [slice(0,512),slice(-512,None)]:
                h,f,u=[cache[k][positions] for k in ['hidden','sensory','utterances']]
                assert torch.equal(brain.speech_logits(h,f,u),native.speech_logits(h,f,u))
        gold=json.loads(Path(p['original_fixture']).read_text())[:3];replay=evaluate(restored,gold)
        old=json.loads(Path(p['initial_original_archive']).read_text())[:3]
        assert [t['generated'] for e in replay for t in e['turns']]==[t['generated'] for e in old for t in e['turns']]
        measures={k:[] for k in ['native',mode]}
        with torch.no_grad():
            h,f,u=[cache[k][:1] for k in ['hidden','sensory','utterances']]
            for _ in range(20):native.speech_logits(h,f,u);brain.speech_logits(h,f,u)
            for _ in range(7):
                for name,model in [('native',native),(mode,brain)]:
                    start=time.perf_counter()
                    for _ in range(50):model.speech_logits(h,f,u)
                    measures[name].append((time.perf_counter()-start)/50)
        medians={k:statistics.median(v) for k,v in measures.items()};ratio=medians[mode]/medians['native']
        timings[mode]={'seconds':measures,'medians':medians,'ratio':ratio,'passed':medians[mode]<=.02 and ratio<=1.35}
        x=features(values['z'],body,mode,state['weight'],state['bias'])
        torch.save(x,ROOT/f'{mode}-features.pt')
        preflights[mode]={'initial_logits_exact':1024,'original_replies_exact':15,'all_state_roundtrip_exact':True,'protected_tensors':54,'ordinary_loader_rejected':True,'features_shape':list(x.shape),'features_sha256':sha256_file(ROOT/f'{mode}-features.pt')}
    write_json(ROOT/'feature-preflight.json',preflights)
    write_json(ROOT/'cpu-preflight.json',{'arms':timings,'threads':2,'scope':'Isolated cached-hidden speech_logits, excludes ancestor forward and whole replies.'})
    assert all(v['passed'] for v in timings.values())


def train(p,mode):
    assert all(v['passed'] for v in json.loads((ROOT/'cpu-preflight.json').read_text())['arms'].values())
    values=torch.load(BASE/'fit-inputs.pt',map_location='cpu',weights_only=True)
    x=torch.load(ROOT/f'{mode}-features.pt',map_location='cpu',weights_only=True).double()
    head=nn.Linear(192,49,dtype=torch.float64);nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    optimizer=torch.optim.LBFGS(head.parameters(),lr=1,max_iter=p['fit_iterations'],max_eval=p['fit_evaluations'],tolerance_grad=1e-7,tolerance_change=1e-10,history_size=20,line_search_fn='strong_wolfe')
    out=ROOT/mode;out.mkdir(exist_ok=False);losses=[];start=time.perf_counter();complete=False
    try:
        def closure():
            assert time.perf_counter()-start<p['fit_wall_seconds']
            optimizer.zero_grad(set_to_none=True)
            loss=cal.compressed_loss(values['bank'],values['outside'],head(x),values['labels'],values['weights'],p['logit_penalty'])
            assert torch.isfinite(loss);loss.backward();losses.append(float(loss.detach()));return loss
        optimizer.step(closure);complete=True
    finally:
        torch.save(head.state_dict(),out/'head-fit.pt');torch.save(optimizer.state_dict(),out/'optimizer-final.pt')
        write_json(out/'optimization-receipt.json',{'complete':complete,'seconds':time.perf_counter()-start,'closure_losses':losses})
    b=load_gated(p,ROOT/f'{mode}-initial.pt')
    b.speech_readout.body_gated_calibrator.load_state_dict({k:v.float() for k,v in head.state_dict().items()})
    path=out/'candidate.pt';b.save_bridge_checkpoint(path,extra_meta={'experiment_plan_sha256':sha256_file(PLAN),'all_original_parameters_frozen':True,'optimized_parameter_count':9457})
    assert len(payload(p,path,mode))==54
    baseline=json.loads((BASE/'baseline-training-fit.json').read_text());scores={}
    for n in ['rehearsal','contrast']:
        rows=cal.original.rows(n);cache=torch.load(ROOT/f'embedding-{n}-cache.pt',map_location='cpu',weights_only=True)
        scores[n]=fit(b,cache,rows,response_indices(b,rows,cache['labels']))
    passed=all(scores[n]['all']['correct']>=baseline[n]['all']['correct'] for n in scores)
    write_json(out/'training-fit-gate.json',{'baseline':baseline,'candidate':scores,'passed':passed})
    if not passed:return
    reference=cal.NATIVE_LOADER(p,reset=False).eval().requires_grad_(False)
    assert all(torch.equal(v,dict(b.named_parameters())[k]) for k,v in reference.named_parameters())
    assert cal.language_loss(b)==cal.language_loss(reference)
    rows=cal.original.rows('rehearsal');a=cal.original.validation.motor_outputs(b,rows[:24]);c=cal.original.validation.motor_outputs(reference,rows[:24])
    assert all(torch.equal(x,y) for aa,cc in zip(a,c,strict=True) for x,y in zip(aa,cc,strict=True))
    b.speech_readout.body_gated_calibrator.requires_grad_(True);checks={}
    for n in ['rehearsal','contrast']:
        rows=cal.original.rows(n);cache=torch.load(ROOT/f'embedding-{n}-cache.pt',map_location='cpu',weights_only=True);indices=response_indices(b,rows,cache['labels']);checks[n]={}
        for label,selected in [('first',list(range(12))),('tail',list(range(len(rows)-12,len(rows))))]:
            samples=[rows[i] for i in selected];positions=torch.cat([indices[i] for i in selected]);subset={k:v[positions] for k,v in cache.items()}
            checks[n][label]=cal.history.verify_cache(b,samples,subset,response_indices(b,samples,subset['labels']))
    b.requires_grad_(False)
    write_json(out/'invariant-gate.json',{'all_131_old_parameters_exact':True,'raw_language_losses_exact':28,'motor_cases_exact':24,'cache_gradient_checks':checks})
    replay=evaluate(b,json.loads(Path(p['original_fixture']).read_text()));write_json(out/'preflight-original-transcripts.json',replay)
    m=metrics(replay);passed=m['turn_rate']==1 and m['episode_rate']==1
    write_json(out/'preflight-original-gate.json',{'metrics':m,'passed':passed})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','raw','learned','score']);a=parser.parse_args()
    p=json.loads(PLAN.read_text());cal.retention.check(p);assert sha256_file(Path(__file__))==p['body_gated_logits_source_sha256']
    torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(cal.retention,'ROOT',ROOT),patch.object(cal.retention,'PLAN',PLAN),patch.object(cal.original,'ROOT',ROOT),patch.object(cal.original,'PLAN',PLAN):
        if a.operation=='prepare':prepare(p)
        elif a.operation in ['raw','learned']:train(p,a.operation)
        else:
            # No new-fixture scoring unless BOTH prospectively specified arms pass.
            for mode in ['raw','learned']:
                assert json.loads((ROOT/mode/'training-fit-gate.json').read_text())['passed']
                assert json.loads((ROOT/mode/'preflight-original-gate.json').read_text())['passed']
            for mode in ['native','calibrated','raw','learned']:
                out=ROOT/mode;out.mkdir(exist_ok=True)
                b=(cal.NATIVE_LOADER({**p,'parent':p['native_candidate']},reset=False) if mode=='native' else cal.load_calibrated(p,BASE/'calibrated/candidate.pt') if mode=='calibrated' else load_gated(p,out/'candidate.pt'))
                cal.original.evaluate(b,p,out,'embedding')

if __name__=='__main__':main()
