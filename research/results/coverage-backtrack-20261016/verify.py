"""Retrospective independent replay of every saved partial update and gate."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_coverage_backtrack as ex
from mochi.experiments.terrarium_body_contrasts import fit, response_indices
from mochi.experiments.terrarium_dialogue import metrics

torch.set_num_threads(2)
p=json.loads(ex.PLAN.read_text()); root=ex.ROOT; study=ex.study
baseline=study.gated.load_gated(p,Path(p['baseline_candidate']))
initial=baseline.speech_readout.body_gated_calibrator.state_dict()
with patch.object(study.cal.history,'ROOT',root):
    rows={n:study.cal.history.load_rows(n) for n in ['rehearsal','contrast']}
caches={n:torch.load(root/f'embedding-{n}-cache.pt',map_location='cpu',weights_only=True) for n in rows}
positions={n:response_indices(baseline,rows[n],caches[n]['labels']) for n in rows}
old=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True)
old_x=torch.load(p['old_gated_features'],map_location='cpu',weights_only=True)
results={}
for arm in ['control','novel']:
    out=root/arm; proposal=Path(p['proposal_root'])/arm
    for name in ['added-rows.json','added-cache.pt','added-fit-inputs.pt']:
        assert sha256_file(out/name)==sha256_file(proposal/name)
    receipt=json.loads((out/'selection-receipt.json').read_text())
    attempts=receipt['attempts']; assert [a['alpha'] for a in attempts]==p['alphas'][:len(attempts)]
    target=torch.load(proposal/'candidate.pt',map_location='cpu',weights_only=True)['speech_readout']
    brain=study.gated.load_gated(p,Path(p['baseline_candidate']))
    head=brain.speech_readout.body_gated_calibrator
    for i,attempt in enumerate(attempts):
        state=torch.load(out/f"alpha-{attempt['alpha']}-head.pt",map_location='cpu',weights_only=True)
        assert all(torch.equal(state[k],torch.lerp(v,target['body_gated_calibrator.'+k],attempt['alpha'])) for k,v in initial.items())
        head.load_state_dict(state)
        recounted={n:fit(brain,caches[n],rows[n],positions[n]) for n in attempt['fits']}
        assert recounted==attempt['fits']
        passed=len(recounted)==2 and all(recounted[n]['all']['correct']>=p['baseline_training_fit'][n] for n in rows)
        assert passed==attempt['old_retention_passed']
        if passed:assert i==len(attempts)-1 and receipt['selected_alpha']==attempt['alpha']
    if receipt['selected_alpha'] is None:
        assert len(attempts)==len(p['alphas']) and not (out/'candidate.pt').exists()
    else:
        candidate=study.gated.load_gated(p,out/'candidate.pt')
        assert all(torch.equal(v,dict(candidate.named_parameters())[k]) for k,v in baseline.named_parameters() if not k.startswith('speech_readout.body_gated_calibrator.'))
        assert all(torch.equal(v,candidate.speech_readout.body_gated_calibrator.state_dict()[k]) for k,v in head.state_dict().items())
        assert len(study.gated.payload(p,out/'candidate.pt','learned'))==54
        with patch.object(study.cal.history,'ROOT',out): added=study.cal.history.load_rows('added')
        cache=torch.load(out/'added-cache.pt',map_location='cpu',weights_only=True)
        score=fit(candidate,cache,added,response_indices(candidate,added,cache['labels']))
        gate=json.loads((out/'training-fit-gate.json').read_text()); assert score==gate['added_fit']
        extra=torch.load(out/'added-fit-inputs.pt',map_location='cpu',weights_only=True)
        x=torch.cat([old_x,extra['z']]).double(); bank=torch.cat([old['bank'],extra['bank']]); outside=torch.cat([old['outside'],extra['outside']]); labels=torch.cat([old['labels'],extra['labels']])
        weights=torch.cat([old['weights']*(1-p['new_mass']),extra['weights']*p['new_mass']])
        def objective(state):
            correction=F.linear(x,state['weight'].double(),state['bias'].double()); logits=bank+correction
            return float((weights*(torch.logsumexp(torch.cat([logits,outside[:,None]],1),1)-logits.gather(1,labels[:,None]).squeeze(1)+p['logit_penalty']*correction.square().mean(1))).sum())
        assert abs(objective(initial)-gate['objective_before'])<1e-10
        assert abs(objective(head.state_dict())-gate['objective_after'])<1e-10
        assert gate['passed'] and score['all']['correct']>=p['minimum_added_fit']
        assert gate['objective_before']-gate['objective_after']>p['minimum_objective_gain']
        assert study.cal.language_loss(candidate)==study.cal.language_loss(baseline)
        a=study.cal.original.validation.motor_outputs(candidate,rows['rehearsal'][:24]); b=study.cal.original.validation.motor_outputs(baseline,rows['rehearsal'][:24])
        assert all(torch.equal(x,y) for aa,bb in zip(a,b,strict=True) for x,y in zip(aa,bb,strict=True))
        replay=json.loads((out/'preflight-original-transcripts.json').read_text()); m=metrics(replay)
        assert m['turn_rate']==m['episode_rate']==1
    results[arm]={'selected_alpha':receipt['selected_alpha'],'saved_heads_exact_lerp':True,'all_recorded_training_fits_recounted':True,'attempts':attempts}
for trial in [root,Path(p['proposal_root'])]:
    assert not any(trial.rglob('*fresh*transcript*.json'))
assert not json.loads((root/'comparison-gate.json').read_text())['fresh_scoring_permitted']
assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
Path(__file__).with_name('verification.json').write_text(json.dumps({'arms':results,'data_reuse_sha_exact':True,'control_serialized_invariants_and_objectives_passed':True,'all_86000_and_87000_scoring_skipped':True,'reserved_hash_unchanged':True},indent=2)+'\n')
print('All saved updates, recorded fits, selection and stop gates verified.')
