"""Matched new-wording versus repeated-source data on the existing frozen controller."""
import argparse
from collections import defaultdict,Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch
import torch
from torch import nn
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_body_gated_logits as gated
from mochi.experiments import terrarium_word_coverage as coverage
from mochi.experiments.terrarium_body_contrasts import cache_rows,response_indices,fit
from mochi.experiments.terrarium_dialogue import evaluate,metrics
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/language-coverage-plan-20261016.json')
ROOT=Path('runs/language-coverage-20261016')
cal=gated.cal


def question_span(row,tokenizer,previous=False):
    text=row['previous_question'] if previous else row['question']
    needle=tokenizer.encode(f'Caretaker: {text}\nMochi:',add_special_tokens=False)
    ids=row['text_ids'];matches=[i for i in range(len(ids)-len(needle)+1) if ids[i:i+len(needle)]==needle]
    if not matches:return None
    index=matches[-1]
    if not previous:assert index+len(needle)==len(ids)
    return index,len(needle)


def rephrase(row,question,tokenizer,max_tokens,previous=False):
    start,length=question_span(row,tokenizer,previous)
    replacement=tokenizer.encode(f'Caretaker: {question}\nMochi:',add_special_tokens=False)
    result=deepcopy(row)
    result['text_ids']=(row['text_ids'][:start]+replacement+row['text_ids'][start+length:])[-max_tokens:]
    result['text']=tokenizer.decode(result['text_ids'],clean_up_tokenization_spaces=False)
    result['previous_question' if previous else 'question']=question
    result['history_tokens']=len(result['text_ids'])-len(tokenizer.encode(f"Caretaker: {result['question']}\nMochi:",add_special_tokens=False))
    assert result['history_tokens']>=0
    assert question_span(result,tokenizer,previous) is not None
    return result


def compress(brain,cache,ids):
    result={k:[] for k in ['z','bank','outside','labels']};error=0.
    state=torch.load(BODY_HEAD,map_location='cpu',weights_only=True)['state_dict']
    with torch.no_grad():
        for start in range(0,len(cache['labels']),128):
            h,f,u=[cache[k][start:start+128] for k in ['hidden','sensory','utterances']]
            z=cal.latent(brain,h,f,u)
            result['z'].append(gated.features(z,f[:,:4],'learned',state['weight'],state['bias']))
            scores=brain.speech_logits(h,f,u).double();normalizer=torch.logsumexp(scores,1);bank=scores[:,ids].clone();scores[:,ids]=-torch.inf
            outside=torch.logsumexp(scores,1);delta=(normalizer-torch.logaddexp(torch.logsumexp(bank,1),outside)).abs().max()
            error=max(error,float(delta));assert delta<1e-10
            result['bank'].append(bank);result['outside'].append(outside)
    result['labels']=[torch.searchsorted(ids,cache['labels'])]
    assert torch.equal(ids[result['labels'][0]],cache['labels'])
    return {k:torch.cat(v) for k,v in result.items()},error


BODY_HEAD=Path('runs/joint-body-feasibility-20261014/independent_calibrated.pt')


def cache_checks(brain,rows,cache):
    brain.speech_readout.body_gated_calibrator.requires_grad_(True)
    positions=response_indices(brain,rows,cache['labels']);out={}
    for name,selection in [('first',list(range(12))),('tail',list(range(len(rows)-12,len(rows))))]:
        selected=[rows[i] for i in selection];ids=torch.cat([positions[i] for i in selection]);subset={k:v[ids] for k,v in cache.items()}
        out[name]=cal.history.verify_cache(brain,selected,subset,response_indices(brain,selected,subset['labels']))
    brain.requires_grad_(False);return out


def prepare(p):
    used=set(coverage.strings(coverage.PHRASES))
    for path in p['prior_phrase_plans']:used.update(coverage.strings(json.loads(Path(path).read_text())))
    new=list(coverage.strings(p['new_train_phrases']));dev=set(coverage.strings(p['development_phrases']))
    assert len(new)==16==len(set(new)) and not set(new)&(used|dev)
    cal.retention.prepare(p)
    with patch.object(cal.history,'ROOT',ROOT):data={n:cal.history.load_rows(n) for n in ['rehearsal','contrast']}
    lookup={r['question']:r['kind'] for rows in data.values() for r in rows}
    assert not set(new)&set(map(coverage.normalize,lookup))
    brain=gated.load_gated(p,Path(p['baseline_candidate']));native=cal.NATIVE_LOADER(p,reset=False).eval().requires_grad_(False)
    groups=defaultdict(list);excluded=0
    for i,row in enumerate(data['contrast']):
        previous=row['kind']=='why'
        if previous:
            if not row['previous_question']:continue
            kind=lookup[row['previous_question']]
        else:kind=row['kind']
        if kind not in p['new_train_phrases']:continue
        if question_span(row,brain.tokenizer,previous) is None:excluded+=1;continue
        body=row['observation'].body_state;groups[(previous,kind,body.hunger>=.35,body.fatigue>=.85)].append(i)
    assert len(groups)==32
    selected=[];novel=[];occurrences=Counter()
    for key in sorted(groups):
        candidates=sorted(groups[key],key=lambda i:hashlib.sha256(f"{p['selection_seed']}:{i}".encode()).digest())
        for copy in range(16):
            index=candidates[copy%len(candidates)];row=data['contrast'][index];pool=p['new_train_phrases'][key[1]]
            question=pool[copy%4];novel.append(rephrase(row,question,brain.tokenizer,brain.context.max_tokens,key[0]))
            selected.append({'source_index':index,'previous_role':key[0],'kind':key[1],'hunger_high':key[2],'fatigue_high':key[3],'new_question':question})
            occurrences[index]+=1
    control=[data['contrast'][r['source_index']] for r in selected]
    assert len(control)==len(novel)==512
    old=torch.load(ROOT/'embedding-contrast-cache.pt',map_location='cpu',weights_only=True)
    source_positions=response_indices(brain,data['contrast'],old['labels']);ids=torch.cat([source_positions[r['source_index']] for r in selected])
    caches={'control':{k:v[ids] for k,v in old.items()},'novel':cache_rows(native,novel)}
    assert torch.equal(caches['control']['labels'],caches['novel']['labels'])
    for a,b in zip(control,novel,strict=True):
        for k in ['observation','memories','target','kind','seed']:
            assert cal.history.serialize(a)[k]==cal.history.serialize(b)[k],k
    write_json(ROOT/'selection.json',selected);receipts={}
    token_ids=brain.speech_readout.gated_token_ids
    for arm,rows in [('control',control),('novel',novel)]:
        out=ROOT/arm;out.mkdir();write_json(out/'added-rows.json',[cal.history.serialize(r) for r in rows]);torch.save(caches[arm],out/'added-cache.pt')
        checks=cache_checks(brain,rows,caches[arm]);compressed,error=compress(native,caches[arm],token_ids)
        weights=torch.zeros(len(compressed['labels']),dtype=torch.float64)
        for pos in response_indices(brain,rows,caches[arm]['labels']):weights[pos]=1/(len(rows)*len(pos))
        assert abs(float(weights.sum())-1)<1e-12
        compressed['weights']=weights;torch.save(compressed,out/'added-fit-inputs.pt')
        raw=cal.history.row_audit(data['rehearsal']+data['contrast']+rows)
        active=cal.history.active_input_audit(brain,control+rows)
        receipts[arm]={'checks':checks,'all_token_full_normalizer_max_error':error,'raw_all_source_plus_added_audit':raw,'active_selected_control_and_added_audit':active,'tokens':len(weights),'reply_balanced_weights_sum':float(weights.sum()),'fit_input_sha256':sha256_file(out/'added-fit-inputs.pt')}
    write_json(ROOT/'preflight.json',{'arms':receipts,'rows_per_arm':512,'source_unique_indices':len(occurrences),'source_repetitions':512-len(occurrences),'excluded_missing_question_span':excluded,'all_original_physical_fields_and_targets_exact':True,'all_added_label_tokens_matched':True,'groups':{str(k):len(v) for k,v in groups.items()},'scope':'Existing source rows sampled with replacement within32role/kind/bodyquadrant strata; matched control exact repeatedsource rows. No newphysicalstates/factorialcells; botharms same reweighting/targets.'})


def train(p,arm):
    receipt=json.loads((ROOT/'preflight.json').read_text())
    assert receipt['rows_per_arm']==512 and set(receipt['arms'])=={'control','novel'}
    old=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True);x=torch.load(p['old_gated_features'],map_location='cpu',weights_only=True)
    added=torch.load(ROOT/arm/'added-fit-inputs.pt',map_location='cpu',weights_only=True)
    values={k:torch.cat([x if k=='z' else old[k],added[k]]) for k in old}
    n=len(old['labels']);values['weights'][:n]*=1-p['new_mass'];values['weights'][n:]*=p['new_mass']
    assert (values['weights']>0).all() and abs(float(values['weights'].sum())-1)<1e-12
    features=values['z'].double()
    brain=gated.load_gated(p,Path(p['baseline_candidate']));head=nn.Linear(192,49,dtype=torch.float64,device='cpu')
    head.load_state_dict({k:v.double() for k,v in brain.speech_readout.body_gated_calibrator.state_dict().items()})
    optimizer=torch.optim.LBFGS(head.parameters(),lr=1,max_iter=p['fit_iterations'],max_eval=p['fit_evaluations'],tolerance_grad=1e-7,tolerance_change=1e-10,history_size=20,line_search_fn='strong_wolfe')
    out=ROOT/arm;losses=[];start=time.perf_counter();complete=False
    try:
        def closure():
            assert time.perf_counter()-start<p['fit_wall_seconds'];optimizer.zero_grad(set_to_none=True)
            loss=cal.compressed_loss(values['bank'],values['outside'],head(features),values['labels'],values['weights'],p['logit_penalty'])
            assert torch.isfinite(loss);loss.backward();losses.append(float(loss.detach()));return loss
        optimizer.step(closure);complete=True
    finally:
        torch.save(head.state_dict(),out/'head-fit.pt');torch.save(optimizer.state_dict(),out/'optimizer-final.pt')
        write_json(out/'optimization-receipt.json',{'complete':complete,'seconds':time.perf_counter()-start,'closure_losses':losses})
    brain.speech_readout.body_gated_calibrator.load_state_dict({k:v.float() for k,v in head.state_dict().items()})
    path=out/'candidate.pt';brain.save_bridge_checkpoint(path,extra_meta={'language_coverage_plan_sha256':sha256_file(PLAN),'starting_candidate_sha256':sha256_file(Path(p['baseline_candidate']))})
    assert len(gated.payload(p,path,'learned'))==54
    baseline=gated.load_gated(p,Path(p['baseline_candidate']));assert all(torch.equal(v,dict(brain.named_parameters())[k]) for k,v in baseline.named_parameters() if not k.startswith('speech_readout.body_gated_calibrator.'))
    fits={};checks={}
    for name in ['rehearsal','contrast']:
        rows=cal.original.rows(name);cache=torch.load(ROOT/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
        fits[name]=fit(brain,cache,rows,response_indices(brain,rows,cache['labels']));checks[name]=cache_checks(brain,rows,cache)
    with patch.object(cal.history,'ROOT',out):rows=cal.history.load_rows('added')
    cache=torch.load(out/'added-cache.pt',map_location='cpu',weights_only=True)
    fits['added']=fit(brain,cache,rows,response_indices(brain,rows,cache['labels']));checks['added']=cache_checks(brain,rows,cache)
    passed=all(fits[n]['all']['correct']>=p['baseline_training_fit'][n] for n in ['rehearsal','contrast']) and fits['added']['all']['correct']>=p['minimum_added_fit']
    write_json(out/'training-fit-gate.json',{'fits':fits,'baseline':p['baseline_training_fit'],'minimum_added_fit':p['minimum_added_fit'],'passed':passed})
    if not passed:return
    assert cal.language_loss(brain)==cal.language_loss(baseline)
    rows=cal.original.rows('rehearsal')[:24];a=cal.original.validation.motor_outputs(brain,rows);b=cal.original.validation.motor_outputs(baseline,rows)
    assert all(torch.equal(x,y) for aa,bb in zip(a,b,strict=True) for x,y in zip(aa,bb,strict=True))
    write_json(out/'invariant-gate.json',{'all_nonhead_parameters_exact':True,'protected_payload_tensors':54,'raw_language_losses_exact':28,'motor_cases_exact':24,'cache_gradient_checks':checks})
    replay=evaluate(brain,json.loads(Path(p['original_fixture']).read_text()));write_json(out/'preflight-original-transcripts.json',replay);m=metrics(replay)
    write_json(out/'preflight-original-gate.json',{'metrics':m,'passed':m['turn_rate']==m['episode_rate']==1})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','control','novel','score']);a=parser.parse_args();p=json.loads(PLAN.read_text())
    cal.retention.check(p);assert sha256_file(Path(__file__))==p['language_coverage_source_sha256'];torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(cal.retention,'ROOT',ROOT),patch.object(cal.retention,'PLAN',PLAN),patch.object(cal.original,'ROOT',ROOT),patch.object(cal.original,'PLAN',PLAN):
        if a.operation=='prepare':prepare(p)
        elif a.operation in ['control','novel']:train(p,a.operation)
        else:
            for arm in ['control','novel']:
                assert json.loads((ROOT/arm/'training-fit-gate.json').read_text())['passed']
                assert json.loads((ROOT/arm/'preflight-original-gate.json').read_text())['passed']
            for arm in ['baseline','control','novel']:
                out=ROOT/arm;out.mkdir(exist_ok=True);path=Path(p['baseline_candidate']) if arm=='baseline' else out/'candidate.pt'
                cal.original.evaluate(gated.load_gated(p,path),p,out,'embedding')

if __name__=='__main__':main()
