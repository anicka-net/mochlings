"""Predeclared training-only backtracking of the failed data-study proposals."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_language_coverage as study
from mochi.experiments.terrarium_body_contrasts import response_indices,fit
from mochi.experiments.terrarium_dialogue import evaluate,metrics
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/coverage-backtrack-plan-20261016.json')
ROOT=Path('runs/coverage-backtrack-20261016')


def prepare(p):
    study.cal.retention.prepare(p)
    for arm in ['control','novel']:
        child=ROOT/arm;child.mkdir()
        for name in ['added-rows.json','added-cache.pt','added-fit-inputs.pt']:
            (child/name).symlink_to((Path(p['proposal_root'])/arm/name).resolve())
    write_json(ROOT/'reuse-receipt.json',{'proposal_root':p['proposal_root'],'no_data_or_optimizer_changes':True,
        'original86000_comparison_remains_failed_and_unscored':True,'alphas':p['alphas'],'selection_uses_training_only':True})


def select(p,arm):
    root=ROOT/arm;proposal=Path(p['proposal_root'])/arm
    assert json.loads((proposal/'training-fit-gate.json').read_text())['passed'] is False
    brain=study.gated.load_gated(p,Path(p['baseline_candidate']));head=brain.speech_readout.body_gated_calibrator
    initial={k:v.clone() for k,v in head.state_dict().items()}
    payload=torch.load(proposal/'candidate.pt',map_location='cpu',weights_only=True)['speech_readout']
    target={k:payload['body_gated_calibrator.'+k] for k in initial}
    datasets={n:study.cal.original.rows(n) for n in ['rehearsal','contrast']}
    caches={n:torch.load(ROOT/f'embedding-{n}-cache.pt',map_location='cpu',weights_only=True) for n in datasets}
    positions={n:response_indices(brain,rows,caches[n]['labels']) for n,rows in datasets.items()}
    attempts=[];selected=None
    for alpha in p['alphas']:
        assert 0<alpha<1
        head.load_state_dict({k:torch.lerp(initial[k],target[k],alpha) for k in initial})
        torch.save(head.state_dict(),root/f'alpha-{alpha}-head.pt')
        fits={};passed=True
        for name in ['rehearsal','contrast']:
            fits[name]=fit(brain,caches[name],datasets[name],positions[name])
            if fits[name]['all']['correct']<p['baseline_training_fit'][name]:passed=False;break
        attempts.append({'alpha':alpha,'fits':fits,'old_retention_passed':passed})
        write_json(root/'selection-receipt.json',{'attempts':attempts,'selected_alpha':alpha if passed else None,'scope':'Descending predeclared positive steps, choose first preserving both oldtrainingcounts. No fresh/original/added-fit result used for alpha selection. Rejected head tensors all preserved.'})
        if passed:selected=alpha;break
    if selected is None:
        write_json(root/'final-gate.json',{'passed':False,'reason':'No positive predeclared step preserves old training fit','selected_alpha':None});return
    with patch.object(study.cal.history,'ROOT',root):added=study.cal.history.load_rows('added')
    extra=torch.load(root/'added-cache.pt',map_location='cpu',weights_only=True)
    score=fit(brain,extra,added,response_indices(brain,added,extra['labels']))
    path=root/'candidate.pt';brain.save_bridge_checkpoint(path,extra_meta={'coverage_backtrack_plan_sha256':sha256_file(PLAN),'selected_alpha':selected,'full_step_candidate_sha256':sha256_file(proposal/'candidate.pt')})
    assert len(study.gated.payload(p,path,'learned'))==54
    baseline=study.gated.load_gated(p,Path(p['baseline_candidate']))
    assert all(torch.equal(v,dict(brain.named_parameters())[k]) for k,v in baseline.named_parameters() if not k.startswith('speech_readout.body_gated_calibrator.'))
    # The accepted point must still move down the SAME convex training objective.
    old=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True);old_x=torch.load(p['old_gated_features'],map_location='cpu',weights_only=True)
    new=torch.load(root/'added-fit-inputs.pt',map_location='cpu',weights_only=True)
    x=torch.cat([old_x,new['z']]).double();bank=torch.cat([old['bank'],new['bank']]);outside=torch.cat([old['outside'],new['outside']]);labels=torch.cat([old['labels'],new['labels']])
    weights=torch.cat([(1-p['new_mass'])*old['weights'],p['new_mass']*new['weights']])
    def objective(state):
        correction=torch.nn.functional.linear(x,state['weight'].double(),state['bias'].double())
        return float(study.cal.compressed_loss(bank,outside,correction,labels,weights,p['logit_penalty']))
    before=objective(initial);after=objective(head.state_dict())
    valid=score['all']['correct']>=p['minimum_added_fit'] and after<before-p['minimum_objective_gain']
    write_json(root/'training-fit-gate.json',{'selected_alpha':selected,'old_fits':attempts[-1]['fits'],'added_fit':score,'objective_before':before,'objective_after':after,'passed':valid})
    if not valid:
        write_json(root/'final-gate.json',{'passed':False,'reason':'Selected training-retaining step misses added-fit or objective gate','selected_alpha':selected});return
    checks={name:study.cache_checks(brain,datasets[name],cache) for name,cache in caches.items()};checks['added']=study.cache_checks(brain,added,extra)
    assert study.cal.language_loss(brain)==study.cal.language_loss(baseline)
    a=study.cal.original.validation.motor_outputs(brain,datasets['rehearsal'][:24]);b=study.cal.original.validation.motor_outputs(baseline,datasets['rehearsal'][:24])
    assert all(torch.equal(x,y) for aa,bb in zip(a,b,strict=True) for x,y in zip(aa,bb,strict=True))
    write_json(root/'invariant-gate.json',{'all_131_nonhead_parameters_exact':True,'protected_payload_tensors':54,'raw_language_losses_exact':28,'motor_cases_exact':24,'cache_gradient_checks':checks})
    replay=evaluate(brain,json.loads(Path(p['original_fixture']).read_text()));write_json(root/'preflight-original-transcripts.json',replay);m=metrics(replay)
    write_json(root/'final-gate.json',{'passed':m['turn_rate']==m['episode_rate']==1,'selected_alpha':selected,'original_metrics':m})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','control','novel','score']);a=parser.parse_args();p=json.loads(PLAN.read_text())
    study.cal.retention.check(p);assert sha256_file(Path(__file__))==p['coverage_backtrack_source_sha256'];torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(study.cal.retention,'ROOT',ROOT),patch.object(study.cal.retention,'PLAN',PLAN),patch.object(study.cal.original,'ROOT',ROOT),patch.object(study.cal.original,'PLAN',PLAN):
        if a.operation=='prepare':prepare(p)
        elif a.operation in ['control','novel']:select(p,a.operation)
        else:
            for arm in ['control','novel']:assert json.loads((ROOT/arm/'final-gate.json').read_text())['passed']
            for arm in ['baseline','control','novel']:
                out=ROOT/arm;out.mkdir(exist_ok=True);path=Path(p['baseline_candidate']) if arm=='baseline' else out/'candidate.pt'
                study.cal.original.evaluate(study.gated.load_gated(p,path),p,out,'embedding')

if __name__=='__main__':main()
