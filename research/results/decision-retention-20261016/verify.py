"""Independent constraint, objective, serialized fit and invariant audit."""
import json
import sys
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_decision_retention as ex
from mochi.experiments.terrarium_exact_retention import exact_penalty as full_margin_penalty
from mochi.experiments.terrarium_body_contrasts import fit,response_indices

torch.set_num_threads(2)
slack='--slack' in sys.argv
scale='--scale' in sys.argv
budget='--budget' in sys.argv
precision='--precision' in sys.argv or budget or scale
exact='--exact' in sys.argv or precision
if scale:
    from mochi.experiments import terrarium_retention_scale as followup
elif budget:
    from mochi.experiments import terrarium_retention_budget as followup
elif precision:
    from mochi.experiments import terrarium_retention_precision as followup
elif exact:
    from mochi.experiments import terrarium_exact_retention as followup
elif slack:
    from mochi.experiments import terrarium_retention_slack as followup
plan=followup.PLAN if slack or exact else ex.PLAN
root=followup.ROOT if slack or exact else ex.ROOT
p=json.loads(plan.read_text());s=ex.study
baseline=s.gated.load_gated(p,Path(p['baseline_candidate']))
with patch.object(s.cal.history,'ROOT',root):rows={n:s.cal.history.load_rows(n) for n in ['rehearsal','contrast']}
caches={n:torch.load(root/f'embedding-{n}-cache.pt',map_location='cpu',weights_only=True) for n in rows}
protected=[];positions={}
for n,data in rows.items():
    positions[n]=response_indices(baseline,data,caches[n]['labels'])
    predictions=torch.load(Path(p['baseline_prediction_root'])/f'baseline-{n}-predictions.pt',map_location='cpu',weights_only=True)
    mask=torch.zeros(len(predictions),dtype=torch.bool)
    for pos in positions[n]:
        if predictions[pos].tolist()==caches[n]['labels'][pos].tolist():mask[pos]=True
    protected.append(mask)
mask=torch.cat(protected);c=torch.load(root/'decision-constraints.pt',map_location='cpu',weights_only=True)
assert torch.equal(mask,c['protected'])
old=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True)
x=torch.load(p['old_gated_features'],map_location='cpu',weights_only=True).double()
initial={k:v.double() for k,v in baseline.speech_readout.body_gated_calibrator.state_dict().items()}
correction=F.linear(x,initial['weight'],initial['bias'])
gold=correction[mask,old['labels'][mask]]
assert torch.equal(gold,c['baseline_gold'])
start_state=initial
if slack or exact:
    warm=s.gated.load_gated(p,Path(p['warmstart_candidate']))
    assert all(torch.equal(v,dict(warm.named_parameters())[k]) for k,v in baseline.named_parameters() if k!='speech_readout.body_gated_calibrator.bias')
    assert torch.equal(warm.speech_readout.body_gated_calibrator.bias,baseline.speech_readout.body_gated_calibrator.bias+p['initial_bias_shift'])
    assert sha256_file(root/'decision-constraints.pt')==sha256_file(Path(p['reuse_root'])/'decision-constraints.pt')
    assert sha256_file(root/'development.json')==sha256_file(Path(p['reuse_root'])/'development.json')
    preflight=Path(p['warmstart_candidate']).parent.parent/'warmstart-preflight.json'
    assert json.loads(preflight.read_text())['passed']
    start_state={k:v.double() for k,v in warm.speech_readout.body_gated_calibrator.state_dict().items()}
assert sha256_file(root/'decision-constraints.pt')==json.loads((root/'constraint-receipt.json').read_text())['constraints_sha256']
if exact:
    outside_peak=torch.load(root/'outside-max.pt',map_location='cpu',weights_only=True)
    if precision:
        assert sha256_file(root/'outside-max.pt')==sha256_file(Path(p['reuse_root'])/'outside-max.pt')
        previous=json.loads(Path('research/results/exact-retention-20261016/verification.json').read_text())
        assert previous['all_outside_maxima_and_normalizers_recomputed']
    else:
        rebuilt=[];normalizers=[]
        with torch.no_grad():
            for name,cache in caches.items():
                for i in range(0,len(cache['labels']),128):
                    logits=baseline.speech_logits(cache['hidden'][i:i+128],cache['sensory'][i:i+128],cache['utterances'][i:i+128]).double()
                    logits[:,baseline.speech_readout.gated_token_ids]=-torch.inf
                    rebuilt.append(logits.max(1).values);normalizers.append(torch.logsumexp(logits,1))
        assert torch.equal(torch.cat(rebuilt),outside_peak)
        assert torch.equal(torch.cat(normalizers),old['outside'])
    assert sha256_file(root/'outside-max.pt')==json.loads((root/'manifest.json').read_text())['outside_max_sha256']
extra=torch.load(Path(p['data_root'])/'novel/added-fit-inputs.pt',map_location='cpu',weights_only=True)
features=torch.cat([x,extra['z'].double()]);bank=torch.cat([old['bank'],extra['bank']]);outside=torch.cat([old['outside'],extra['outside']]);labels=torch.cat([old['labels'],extra['labels']])
weights=torch.cat([old['weights']*(1-p['new_mass']),extra['weights']*p['new_mass']]);n=len(mask)
def objective(state,coefficient):
    corr=F.linear(features,state['weight'],state['bias']);scores=bank+corr
    base=float((weights*(torch.logsumexp(torch.cat([scores,outside[:,None]],1),1)-scores[torch.arange(len(labels)),labels]+p['logit_penalty']*corr.square().mean(1))).sum())
    active=scores[:n][mask];rivals=active.clone();rivals[torch.arange(len(active)),old['labels'][mask]]=-torch.inf
    gaps=active[torch.arange(len(active)),old['labels'][mask]]-rivals.max(1).values
    gold_corr=corr[:n][mask][torch.arange(len(active)),old['labels'][mask]]
    bank_penalty=float(torch.clamp(.02-gaps,min=0).square().sum())
    outside_violation=torch.clamp(.02-(active[torch.arange(len(active)),old['labels'][mask]]-outside_peak[mask]),min=0) if exact else torch.clamp(gold-gold_corr,min=0)
    outside_penalty=float(outside_violation.square().sum())
    penalty=float(torch.maximum(torch.clamp(.02-gaps,min=0),outside_violation).square().sum()) if exact else bank_penalty+outside_penalty
    return {'base':base,'decision_penalty':penalty,'total':base+coefficient*penalty,'bank_penalty':bank_penalty,'outside_penalty':outside_penalty,'minimum_protected_bank_gap':float(gaps.min()),'minimum_protected_full_gap':float(torch.minimum(gaps,active[torch.arange(len(active)),old['labels'][mask]]-outside_peak[mask]).min()) if exact else None,'gold_correction_decrease_tokens':int((gold_corr<gold).sum())}
result={}
for arm,coefficient in p['penalties'].items():
    out=root/arm;path=out/'candidate.pt';brain=s.gated.load_gated(p,path)
    assert not any(t.requires_grad for t in brain.parameters())
    frozen={k:v for k,v in baseline.named_parameters() if not k.startswith('speech_readout.body_gated_calibrator.')}
    assert len(frozen)==131 and all(torch.equal(v,dict(brain.named_parameters())[k]) for k,v in frozen.items())
    assert len(s.gated.payload(p,path,'learned'))==54
    head=torch.load(out/'head-fit.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(v.float(),brain.speech_readout.body_gated_calibrator.state_dict()[k]) for k,v in head.items())
    receipt=json.loads((out/'optimization-receipt.json').read_text());assert receipt['complete'] and receipt['penalty_weight']==coefficient
    trace_prefix_check=None
    if budget and arm=='retained':
        previous_trace=json.loads((Path(p['reuse_root'])/'retained/optimization-receipt.json').read_text())['closure_losses'][:500]
        current_trace=receipt['closure_losses'][:500]
        assert len(previous_trace)==len(current_trace)==500
        trace_prefix_check={'first_500_closure_losses_bit_exact':previous_trace==current_trace,'max_abs_difference':max(abs(a[k]-b[k]) for a,b in zip(previous_trace,current_trace,strict=True) for k in a)}
    opt=torch.load(out/'optimizer-final.pt',map_location='cpu',weights_only=True);state=next(iter(opt['state'].values()))
    assert state['func_evals']==len(receipt['closure_losses']) and state['n_iter']<=p['fit_iterations']
    first=objective(start_state,coefficient);last=objective(head,coefficient)
    gradient_diagnostic=None
    if exact:
        w=head['weight'].clone().requires_grad_(True);b=head['bias'].clone().requires_grad_(True)
        corr=F.linear(features,w,b)
        loss=s.cal.compressed_loss(bank,outside,corr,labels,weights,p['logit_penalty'])+coefficient*full_margin_penalty(bank[:n],corr[:n],labels[:n],mask,outside_peak,p['decision_margin'])
        assert abs(float(loss.detach())-last['total'])<1e-8
        gradients=torch.cat([g.flatten() for g in torch.autograd.grad(loss,(w,b))])
        change_tolerance=p['optimizer_change_tolerance'] if precision and arm=='retained' else 1e-10
        assert opt['param_groups'][0]['tolerance_change']==change_tolerance
        gradient_diagnostic={'final_objective_gradient_inf_norm':float(gradients.abs().max()),'optimizer_gradient_tolerance':1e-7,'optimizer_change_tolerance':change_tolerance}
    for k in (['base','total'] if exact and arm=='unconstrained' else ['base','decision_penalty','total']):
        assert abs(last[k]-receipt['closure_losses'][-1][k])<1e-8
        assert abs(first[k]-receipt['closure_losses'][0][k])<1e-8
    for name in ['added-cache.pt','added-fit-inputs.pt','added-rows.json']:
        assert sha256_file(out/name)==sha256_file(Path(p['data_root'])/'novel'/name)
    gate=json.loads((out/'training-fit-gate.json').read_text());fits={};lost={}
    for name in rows:
        native=brain.speech_logits;captured=[]
        def recording_logits(*args):
            logits=native(*args);captured.append(logits.argmax(-1));return logits
        with patch.object(brain,'speech_logits',recording_logits):fits[name]=fit(brain,caches[name],rows[name],positions[name])
        pred=torch.load(out/f'{name}-predictions.pt',map_location='cpu',weights_only=True)
        assert torch.equal(torch.cat(captured),pred)
        ref=torch.load(Path(p['baseline_prediction_root'])/f'baseline-{name}-predictions.pt',map_location='cpu',weights_only=True)
        lost[name]=[i for i,pos in enumerate(positions[name]) if torch.equal(ref[pos],caches[name]['labels'][pos]) and not torch.equal(pred[pos],caches[name]['labels'][pos])]
    with patch.object(s.cal.history,'ROOT',out):added=s.cal.history.load_rows('added')
    cache=torch.load(out/'added-cache.pt',map_location='cpu',weights_only=True)
    fits['added']=fit(brain,cache,added,response_indices(brain,added,cache['labels']))
    assert fits==gate['fits'] and lost==gate['lost_baseline_correct_rows']
    passed=not any(lost.values()) and all(fits[k]['all']['correct']>=p['baseline_training_fit'][k] for k in rows) and fits['added']['all']['correct']>=p['minimum_added_fit']
    assert passed==gate['passed']
    assert s.cal.language_loss(brain)==s.cal.language_loss(baseline)
    a=s.cal.original.validation.motor_outputs(brain,rows['rehearsal'][:24]);b=s.cal.original.validation.motor_outputs(baseline,rows['rehearsal'][:24])
    assert all(torch.equal(x,y) for aa,bb in zip(a,b,strict=True) for x,y in zip(aa,bb,strict=True))
    result[arm]={'candidate_sha256':sha256_file(path),'frozen_131_tensors_exact':True,'protected_payload_tensors':54,'raw_language_losses_exact':28,'motor_cases_exact':24,'serialized_FP64_to_FP32_head_exact':True,'iterations':state['n_iter'],'closure_calls':state['func_evals'],'initial_objective':first,'final_objective':last,'gradient_diagnostic':gradient_diagnostic,'budget_trace_prefix_check':trace_prefix_check,'independently_recounted_fits':fits,'lost_baseline_correct_rows':lost,'training_gate_recomputed':passed}
assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
for previous in ['language-coverage-20261016','coverage-backtrack-20261016']:
    assert not any((Path('runs')/previous).rglob('*fresh*transcript*.json'))
output=Path('research/results/retention-budget-20261016/verification.json') if budget else Path('research/results/retention-precision-20261016/verification.json') if precision else Path('research/results/exact-retention-20261016/verification.json') if exact else Path('research/results/retention-slack-20261016/verification.json') if slack else Path(__file__).with_name('verification.json')
if scale:
    assert int(mask.sum())==p['penalty_normalizer']==75122
    assert p['penalties']['retained']==p['mean_penalty_weight']/p['penalty_normalizer']
    output=Path('research/results/retention-scale-20261017/verification.json')
output.parent.mkdir(exist_ok=True)
output.write_text(json.dumps({'protected_mask_and_baseline_gold_exact':True,'protected_tokens':int(mask.sum()),'data_reuse_sha_exact':True,'slack_followup':slack,'exact_margin_followup':exact,'optimizer_precision_followup':precision,'larger_budget_followup':budget,'all_outside_maxima_and_normalizers_recomputed':exact and not precision,'outside_max_reused_from_verified_sha256':precision,'warmstart_uniform_bias_and_original_anchor_verified':slack or exact,'arms':result,'reserved_hash_unchanged':True,'old86000_and87000_unscored':True},indent=2)+'\n')
print({arm:{'fits':{k:v['all'] for k,v in r['independently_recounted_fits'].items()},'lost':{k:len(v) for k,v in r['lost_baseline_correct_rows'].items()},'training_gate':r['training_gate_recomputed']} for arm,r in result.items()},flush=True)
