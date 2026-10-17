"""Reconstruct paired supervision, retention masks, objectives and actual fits."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_why_history_coverage as ex

torch.set_num_threads(2)
p=json.loads(ex.PLAN.read_text());root=ex.ROOT
lock=json.loads(Path('research/tasks/why-coverage-fit-lock-20261017.json').read_text())
assert lock['protocol_sha256']==sha256_file(ex.PLAN) and lock['manifest_sha256']==sha256_file(root/'manifest.json')
for name,digest in p['experiment_input_sha256'].items():assert sha256_file(Path(name))==digest,name
for name,digest in json.loads((root/'manifest.json').read_text())['sha256'].items():assert sha256_file(root/name)==digest,name
base=ex.study.gated.load_gated(p,Path(p['starting_candidate']))
native=ex.study.cal.NATIVE_LOADER(p,reset=False).eval().requires_grad_(False)
data={n:ex.rows(n) for n in ['rehearsal','contrast','prior']}
caches={n:ex.cache(n) for n in data}


def positions(data,labels):
    out=[];offset=0
    for row in data:
        gold=base.tokenizer.encode(row['target'],add_special_tokens=False)+[base.tokenizer.eos_token_id]
        assert labels[offset:offset+len(gold)].tolist()==gold
        out.append(torch.arange(offset,offset+len(gold)));offset+=len(gold)
    assert offset==len(labels)
    return out


pos={n:positions(data[n],caches[n]['labels']) for n in data}
reference={n:torch.load(root/f'reference-{n}-predictions.pt',map_location='cpu',weights_only=True) for n in data}
mask=[]
for name in data:
    flags=[torch.equal(reference[name][s],caches[name]['labels'][s]) for s in pos[name]]
    assert sum(flags)==p['starting_fit'][name]
    part=torch.zeros(len(reference[name]),dtype=torch.bool)
    for good,s in zip(flags,pos[name],strict=True):
        if good:part[s]=True
    mask.append(part)
    if name!='prior':assert torch.equal(reference[name],torch.load(Path(p['starting_prediction_root'])/f'{name}-predictions.pt',map_location='cpu',weights_only=True))
mask=torch.cat(mask);constraints=torch.load(root/'decision-constraints.pt',map_location='cpu',weights_only=True)
assert torch.equal(mask,constraints['protected']) and int(mask.sum())==lock['protected_tokens']==77709
original_path=Path('runs/decision-retention-20261016/decision-constraints.pt')
assert sha256_file(original_path)==p['slack_input_sha256'][str(original_path)]
original_mask=torch.load(original_path,map_location='cpu',weights_only=True)['protected']
assert mask[:len(original_mask)][original_mask].all()
outside=torch.load(root/'outside-max.pt',map_location='cpu',weights_only=True)
old_outside=torch.load(p['old_outside_max'],map_location='cpu',weights_only=True)
assert torch.equal(outside[:len(old_outside)],old_outside)
with torch.no_grad():
    maxima=[];normalizers=[]
    for i in range(0,len(caches['prior']['labels']),128):
        logits=native.speech_logits(*[caches['prior'][k][i:i+128] for k in ['hidden','sensory','utterances']]).double()
        logits[:,base.speech_readout.gated_token_ids]=-torch.inf
        maxima.append(logits.max(1).values);normalizers.append(torch.logsumexp(logits,1))
assert torch.equal(outside[len(old_outside):],torch.cat(maxima))
assert torch.equal(torch.cat(normalizers),torch.load(root/'prior-fit-inputs.pt',map_location='cpu',weights_only=True)['outside'])
selection=json.loads((root/'selection.json').read_text())
assert len(selection)==256 and len({r['source_index'] for r in selection})==32
result={}
for arm in ['control','novel']:
    added=ex.rows('why',arm);values=ex.cache('why',arm)
    assert len(added)==512
    for i,chosen in enumerate(selection):
        source=data['contrast'][chosen['source_index']]
        question=source['question'] if arm=='control' else chosen['new_question']
        prompt=base.tokenizer.encode(f'Caretaker: {question}\nMochi:',add_special_tokens=False)
        old_prompt=base.tokenizer.encode(f"Caretaker: {source['question']}\nMochi:",add_special_tokens=False)
        assert source['text_ids'][-len(old_prompt):]==old_prompt
        prefix=source['text_ids'][:-len(old_prompt)]
        for warm,row in enumerate(added[2*i:2*i+2]):
            actual=ex.study.cal.history.serialize(row);original=ex.study.cal.history.serialize(source)
            assert all(actual[k]==original[k] for k in ['seed','observation','memories','kind'])
            assert row['question']==question and row['previous_question']==(source['previous_question'] if warm else '')
            assert row['target']==(source['target'] if warm else 'Why what?')
            assert row['history_tokens']==(len(prefix) if warm else 0)
            assert row['text_ids']==(prefix+prompt if warm else prompt)
    rebuilt=ex.cache_rows(native,added)
    assert all(torch.equal(v,rebuilt[k]) for k,v in values.items())
    vectors,n=ex.arrays(p,arm)
    assert n==len(mask)
    extra=torch.load(root/arm/'added-fit-inputs.pt',map_location='cpu',weights_only=True)
    old=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True)
    prior=torch.load(root/'prior-fit-inputs.pt',map_location='cpu',weights_only=True)
    assert torch.equal(vectors['weights'],torch.cat([old['weights']*.81,prior['weights']*.09,extra['weights']*.1]))
    assert torch.equal(base.speech_readout.gated_token_ids[extra['labels']],values['labels'])
    for s in positions(added,values['labels']):assert torch.equal(extra['weights'][s],torch.full((len(s),),1/(512*len(s)),dtype=torch.float64))
    head=torch.load(root/arm/'head-fit.pt',map_location='cpu',weights_only=True)
    start={k:v.double() for k,v in base.speech_readout.body_gated_calibrator.state_dict().items()}
    def objective(state):
        correction=F.linear(vectors['z'],state['weight'],state['bias']);scores=vectors['bank']+correction
        targets=vectors['labels'];gold=scores.gather(1,targets[:,None]).squeeze(1)
        base_loss=(vectors['weights']*(torch.logsumexp(torch.cat([scores,vectors['outside'][:,None]],1),1)-gold+p['logit_penalty']*correction.square().mean(1))).sum()
        protected_scores=scores[:n][mask];labels=targets[:n][mask]
        rivals=protected_scores.clone();rivals[torch.arange(len(labels)),labels]=-torch.inf
        gaps=gold[:n][mask]-torch.maximum(rivals.max(1).values,outside[mask])
        penalty=torch.clamp(.02-gaps,min=0).square().sum()
        return {'base':float(base_loss),'decision_penalty':float(penalty),'total':float(base_loss+1000/int(mask.sum())*penalty),'minimum_protected_margin':float(gaps.min())}
    receipt=json.loads((root/arm/'optimization-receipt.json').read_text())
    assert receipt['complete'] and receipt['penalty_weight']==1000/77709
    first,last=objective(start),objective(head)
    assert all(abs(first[k]-receipt['closure_losses'][0][k])<1e-8 for k in ['base','decision_penalty','total'])
    assert all(abs(last[k]-receipt['closure_losses'][-1][k])<1e-8 for k in ['base','decision_penalty','total'])
    opt=torch.load(root/arm/'optimizer-final.pt',map_location='cpu',weights_only=True)
    state=next(iter(opt['state'].values()));assert state['func_evals']==len(receipt['closure_losses']) and state['n_iter']<=300
    assert opt['param_groups'][0]['tolerance_change']==1e-14 and opt['param_groups'][0]['max_eval']==600
    brain=ex.study.gated.load_gated(p,root/arm/'candidate.pt')
    frozen={k:v for k,v in base.named_parameters() if not k.startswith('speech_readout.body_gated_calibrator.')}
    assert len(frozen)==131 and all(torch.equal(v,dict(brain.named_parameters())[k]) for k,v in frozen.items())
    assert len(ex.study.gated.payload(p,root/arm/'candidate.pt','learned'))==54
    assert all(torch.equal(v.float(),brain.speech_readout.body_gated_calibrator.state_dict()[k]) for k,v in head.items())
    all_data={**data,'why':added};all_caches={**caches,'why':values};fits,lost={},{}
    for name,samples in all_data.items():
        cached=all_caches[name];boundaries=positions(samples,cached['labels'])
        with torch.no_grad():actual=torch.cat([brain.speech_logits(*[cached[k][i:i+128] for k in ['hidden','sensory','utterances']]).argmax(-1) for i in range(0,len(cached['labels']),128)])
        assert torch.equal(actual,torch.load(root/arm/f'{name}-predictions.pt',map_location='cpu',weights_only=True))
        flags=[torch.equal(actual[s],cached['labels'][s]) for s in boundaries]
        fits[name]={'correct':sum(flags),'total':len(flags)}
        if name!='why':lost[name]=[i for i,s in enumerate(boundaries) if torch.equal(reference[name][s],cached['labels'][s]) and not flags[i]]
        else:
            fits['cold']={'correct':sum(flags[::2]),'total':256};fits['warm']={'correct':sum(flags[1::2]),'total':256}
    gate=json.loads((root/arm/'training-fit-gate.json').read_text())
    assert fits==gate['fits'] and lost==gate['lost_starting_correct_rows']
    passed=not any(lost.values()) and all(fits[k]['correct']>=v for k,v in p['starting_fit'].items()) and fits['why']['correct']>=487 and fits['cold']['correct']>=244 and fits['warm']['correct']>=244
    assert passed==gate['passed']
    assert ex.study.cal.language_loss(brain)==ex.study.cal.language_loss(base)
    a=ex.study.cal.original.validation.motor_outputs(brain,data['rehearsal'][:24]);b=ex.study.cal.original.validation.motor_outputs(base,data['rehearsal'][:24])
    assert all(torch.equal(x,y) for aa,bb in zip(a,b,strict=True) for x,y in zip(aa,bb,strict=True))
    checks={name:ex.study.cache_checks(brain,samples,all_caches[name]) for name,samples in all_data.items()}
    result[arm]={'fits':fits,'lost_starting_correct_rows':lost,'training_gate_passed':passed,'candidate_sha256':sha256_file(root/arm/'candidate.pt'),
                 'initial_objective':first,'final_objective':last,'iterations':state['n_iter'],'closure_calls':state['func_evals'],'seconds':receipt['seconds'],
                 'all_512_added_rows_replayed_exact':True,'full_131_frozen_and_54_payload_exact':True,'head_serialization_exact':True,
                 'raw_language_cases_exact':28,'motor_cases_exact':24,'cache_gradient_checks':checks}
    print(arm,{k:v['correct'] for k,v in fits.items()}, {k:len(v) for k,v in lost.items()},passed,flush=True)
assert not any(root.rglob('fresh-transcripts.json'))
assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
output={'protected_mask_reconstructed_exact':True,'protected_tokens':77709,'all_original_baseline_correct_tokens_still_protected':True,
        'prior_body_outside_max_and_normalizers_replayed_exact':True,'paired_supervision_reconstructed_exact':True,'arms':result,
        'new90000_unscored_at_audit':True,'reserved_hash_unchanged':True}
Path(__file__).with_name('verification.json').write_text(json.dumps(output,indent=2)+'\n')
