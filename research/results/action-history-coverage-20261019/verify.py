"""Independent prepared-row/mask/objective and fitted FP32 retention audit."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_action_history_coverage as ex
from mochi.experiments.terrarium_body_contrasts import cache_rows

parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','fit']);args=parser.parse_args()
torch.set_num_threads(2)
p=json.loads(ex.PLAN.read_text());root=ex.ROOT
for f,h in p['experiment_input_sha256'].items():assert sha256_file(Path(f))==h,f
for f,h in json.loads((root/'manifest.json').read_text())['sha256'].items():assert sha256_file(root/f)==h,f
assert not any(root.rglob('fresh-transcripts.json'))
base=ex.study.gated.load_gated(p,Path(p['starting_candidate']))
native=ex.study.cal.NATIVE_LOADER(p,reset=False).eval().requires_grad_(False)
data={n:ex.rows(n) for n in ex.RETAINED};caches={n:ex.cache(n) for n in ex.RETAINED}


def positions(rows,labels):
    result=[];offset=0
    for row in rows:
        ids=base.tokenizer.encode(row['target'],add_special_tokens=False)+[base.tokenizer.eos_token_id]
        assert labels[offset:offset+len(ids)].tolist()==ids
        result.append(torch.arange(offset,offset+len(ids)));offset+=len(ids)
    assert offset==len(labels)
    return result


pos={n:positions(data[n],caches[n]['labels']) for n in data}
references={};parts=[];retention={}
for name in data:
    pred=ex.shared.predictions(base,caches[name]);references[name]=pred
    assert torch.equal(pred,torch.load(root/f'reference-{name}-predictions.pt',map_location='cpu',weights_only=True))
    flags=[torch.equal(pred[s],caches[name]['labels'][s]) for s in pos[name]]
    assert sum(flags)==p['starting_fit'][name]
    part=torch.zeros(len(pred),dtype=torch.bool)
    for flag,s in zip(flags,pos[name],strict=True):
        if flag:part[s]=True
    parts.append(part);retention[name]={'correct':sum(flags),'protected_tokens':int(part.sum())}
mask=torch.cat(parts)
assert torch.equal(mask,torch.load(root/'decision-constraints.pt',map_location='cpu',weights_only=True)['protected'])
original=torch.load(p['original_constraints'],map_location='cpu',weights_only=True)['protected']
assert mask[:len(original)][original].all()
outside=torch.load(root/'outside-max.pt',map_location='cpu',weights_only=True)
oldoutside=torch.load(p['reuse_outside_max'],map_location='cpu',weights_only=True)
assert torch.equal(outside[:len(oldoutside)],oldoutside)
with torch.no_grad():
    peaks=[];normalizers=[]
    for i in range(0,len(caches['why']['labels']),128):
        s=native.speech_logits(*[caches['why'][k][i:i+128] for k in ['hidden','sensory','utterances']]).double()
        s[:,base.speech_readout.gated_token_ids]=-torch.inf
        peaks.append(s.max(1).values);normalizers.append(torch.logsumexp(s,1))
    assert torch.equal(outside[len(oldoutside):],torch.cat(peaks))
    assert torch.equal(torch.cat(normalizers),torch.load(root/'why-fit-inputs.pt',map_location='cpu',weights_only=True)['outside'])
source=json.loads((root/'rehearsal-rows.json').read_text());groups=defaultdict(list)
for i,r in enumerate(source):
    if r['kind'] in ['tried','happened']:
        b=r['observation']['body_state'];groups[(r['kind'],r['target'],b['hunger']>=.35,b['fatigue']>=.85)].append(i)
selection=[]
for target in sorted({g[:2] for g in groups}):
    strata=sorted(g for g in groups if g[:2]==target)
    for g in strata:
        indices=sorted(groups[g],key=lambda i:hashlib.sha256(f"{p['selection_seed']}:{i}".encode()).digest())
        selection.extend({'source_index':indices[j%len(indices)],'group':list(g),'draw':j} for j in range(32//len(strata)))
assert selection==json.loads((root/'selection.json').read_text()) and len(selection)==256 and len(groups)==24
arm_data={};arm_caches={}
for arm in p['arms']:
    rows=ex.rows('added',arm);cache=ex.cache('added',arm);arm_data[arm]=rows;arm_caches[arm]=cache
    for i,chosen in enumerate(selection):
        original=source[chosen['source_index']]
        prompt=base.tokenizer.encode(f"Caretaker: {original['question']}\nMochi:",add_special_tokens=False)
        assert original['text_ids'][-len(prompt):]==prompt and original['history_tokens']==len(original['text_ids'])-len(prompt)>0
        for offset,row in enumerate(rows[2*i:2*i+2]):
            actual=ex.study.cal.history.serialize(row);cold=arm=='coverage' and offset==0
            assert all(actual[k]==original[k] for k in ['seed','question','target','kind','observation','memories'])
            assert row['previous_question']==('' if cold else original['previous_question'])
            assert row['text_ids']==(prompt if cold else original['text_ids'])
            assert row['history_tokens']==(0 if cold else original['history_tokens'])
    assert len(rows)==512
    indices=positions(rows,cache['labels'])
    extra=torch.load(root/arm/'added-fit-inputs.pt',map_location='cpu',weights_only=True)
    assert torch.equal(base.speech_readout.gated_token_ids[extra['labels']],cache['labels'])
    for s in indices:assert torch.equal(extra['weights'][s],torch.full((len(s),),1/(512*len(s)),dtype=torch.float64))
    v,n=ex.arrays(p,arm)
    old=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True)
    priors=[torch.load(root/f'{x}-fit-inputs.pt',map_location='cpu',weights_only=True) for x in ['prior','why']]
    assert torch.equal(v['weights'],torch.cat([a['weights']*m for a,m in zip([old]+priors+[extra],p['masses'],strict=True)]))
    if args.stage=='prepare':
        assert not (root/arm/'candidate.pt').exists()
        live=cache_rows(native,rows)
        assert all(torch.equal(value,cache[k]) for k,value in live.items())
        pred=ex.shared.predictions(base,cache)
        assert torch.equal(pred,torch.load(root/arm/'starting-predictions.pt',map_location='cpu',weights_only=True))
output={'stage':args.stage,'selection_reconstructed':True,'source_unique_rows':len({s['source_index'] for s in selection}),
        'paired_rows_reconstructed':True,'retention':retention,'protected_tokens':int(mask.sum()),'original_mask_subset':True,
        'outside_max_and_lse_verified':True,'exposure_and_reply_weights_verified':True,'arms':{}}
if args.stage=='fit':
    lock=json.loads(Path(p['fit_lock']).read_text());assert lock['protected_tokens']==int(mask.sum())
    assert lock['audit_source_sha256']==sha256_file(Path(__file__))
    for arm in p['arms']:
        v,n=ex.arrays(p,arm)
        head=torch.load(root/arm/'head-fit.pt',map_location='cpu',weights_only=True)
        start={k:w.double() for k,w in base.speech_readout.body_gated_calibrator.state_dict().items()}
        def objective(state):
            c=F.linear(v['z'],state['weight'],state['bias']);scores=v['bank']+c;labels=v['labels']
            gold=scores.gather(1,labels[:,None]).squeeze(1)
            base_loss=(v['weights']*(torch.logsumexp(torch.cat([scores,v['outside'][:,None]],1),1)-gold+p['logit_penalty']*c.square().mean(1))).sum()
            rivals=scores[:n][mask].clone();targets=labels[:n][mask];rivals[torch.arange(len(targets)),targets]=-torch.inf
            gaps=gold[:n][mask]-torch.maximum(rivals.max(1).values,outside[mask])
            hinge=torch.clamp(p['decision_margin']-gaps,min=0).square().sum()
            return {'base':float(base_loss),'decision_penalty':float(hinge),'total':float(base_loss+p['mean_penalty_weight']/int(mask.sum())*hinge),'minimum_margin':float(gaps.min())}
        receipt=json.loads((root/arm/'optimization-receipt.json').read_text());first,last=objective(start),objective(head)
        assert receipt['complete'] and receipt['penalty_weight']==1000/int(mask.sum())
        for result,closure in [(first,receipt['closure_losses'][0]),(last,receipt['closure_losses'][-1])]:
            assert all(abs(result[k]-closure[k])<1e-8 for k in ['base','decision_penalty','total'])
        opt=torch.load(root/arm/'optimizer-final.pt',map_location='cpu',weights_only=True)
        state=next(iter(opt['state'].values()));group=opt['param_groups'][0]
        assert state['func_evals']==len(receipt['closure_losses']) and state['n_iter']<=300
        assert group['tolerance_change']==1e-14 and group['max_eval']==600
        brain=ex.study.gated.load_gated(p,root/arm/'candidate.pt')
        frozen={k:w for k,w in base.named_parameters() if not k.startswith('speech_readout.body_gated_calibrator.')}
        assert len(frozen)==131 and all(torch.equal(w,dict(brain.named_parameters())[k]) for k,w in frozen.items())
        assert len(ex.study.gated.payload(p,root/arm/'candidate.pt','learned'))==54
        assert all(torch.equal(w.float(),brain.speech_readout.body_gated_calibrator.state_dict()[k]) for k,w in head.items())
        fits,lost={},{}
        for name in ex.RETAINED+['added']:
            rows,cache=(data[name],caches[name]) if name!='added' else (arm_data[arm],arm_caches[arm])
            pred=ex.shared.predictions(brain,cache);indices=positions(rows,cache['labels'])
            assert torch.equal(pred,torch.load(root/arm/f'{name}-predictions.pt',map_location='cpu',weights_only=True))
            flags=[torch.equal(pred[s],cache['labels'][s]) for s in indices]
            fits[name]={'correct':sum(flags),'total':len(flags)}
            if name!='added':lost[name]=[i for i,s in enumerate(indices) if torch.equal(references[name][s],cache['labels'][s]) and not flags[i]]
            elif arm=='coverage':fits['cold']={'correct':sum(flags[::2]),'total':256};fits['warm']={'correct':sum(flags[1::2]),'total':256}
        common=ex.shared.predictions(brain,arm_caches['coverage']);cp=positions(arm_data['coverage'],arm_caches['coverage']['labels'])
        fits['common_cold_probe']={'correct':sum(torch.equal(common[s],arm_caches['coverage']['labels'][s]) for s in cp[::2]),'total':256}
        passed=not any(lost.values()) and all(fits[k]['correct']>=v for k,v in p['starting_fit'].items()) and fits['added']['correct']>=487
        if arm=='coverage':passed=passed and fits['cold']['correct']>=244 and fits['warm']['correct']>=244
        gate=json.loads((root/arm/'training-fit-gate.json').read_text())
        assert fits==gate['fits'] and lost==gate['lost_starting_correct_rows'] and passed==gate['passed']
        output['arms'][arm]={'fits':fits,'lost':lost,'qualification':passed,'first':first,'final':last,'iterations':state['n_iter'],
                            'evaluations':state['func_evals'],'seconds':receipt['seconds'],'candidate_sha256':sha256_file(root/arm/'candidate.pt')}
else:output['all_added_cache_tensors_replayed_exact']=True
assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
Path(__file__).with_name(f'verification-{args.stage}.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output,indent=2))
