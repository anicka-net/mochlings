"""Separate fixed initialization control; reuse the frozen retention algorithm."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_decision_retention as core
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/retention-slack-plan-20261016.json')
ROOT=Path('runs/retention-slack-20261016')


def prepare(p):
    ROOT.mkdir(exist_ok=False);source=Path(p['reuse_root'])
    for f in source.iterdir():
        if f.is_file() and f.name!='manifest.json':(ROOT/f.name).symlink_to(f.resolve())
    for arm in ['warmstart','unconstrained','retained']:
        out=ROOT/arm;out.mkdir()
        for name in ['added-rows.json','added-cache.pt','added-fit-inputs.pt']:(out/name).symlink_to((source/'retained'/name).resolve())
    brain=core.study.gated.load_gated(p,Path(p['baseline_candidate']))
    with torch.no_grad():brain.speech_readout.body_gated_calibrator.bias.add_(p['initial_bias_shift'])
    path=ROOT/'warmstart/candidate.pt'
    brain.save_bridge_checkpoint(path,extra_meta={'retention_slack_plan_sha256':sha256_file(PLAN),'uniform_bank_bias_shift':p['initial_bias_shift'],'reference_candidate_sha256':sha256_file(Path(p['baseline_candidate']))})
    # Run the unchanged strict fit checks; failure of added fit is expected for
    # an initialization and does not qualify this head for any fresh evaluation.
    core.gates(p,'warmstart')
    g=json.loads((ROOT/'warmstart/training-fit-gate.json').read_text())
    passed=not any(g['lost_baseline_correct_rows'].values()) and all(g['fits'][n]['all']['correct']>=p['baseline_training_fit'][n] for n in ['rehearsal','contrast'])
    write_json(ROOT/'warmstart-preflight.json',{'passed':passed,'initialization_only':True,'added_fit_is_not_a_preflight_requirement':True,'old_fits':g['fits'],'lost_baseline_correct_rows':g['lost_baseline_correct_rows'],'uniform_bias_shift':p['initial_bias_shift'],'warmstart_sha256':sha256_file(path),'original_reference_and_constraint_anchor_unchanged':True})
    write_json(ROOT/'manifest.json',{'plan_sha256':sha256_file(PLAN),'reuse_root':p['reuse_root'],'reused_source_manifest_sha256':sha256_file(source/'manifest.json'),'development_sha256':sha256_file(ROOT/'development.json'),'constraints_sha256':sha256_file(ROOT/'decision-constraints.pt'),'fresh88000_never_scored_in_previous_trial':True})
    assert passed


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','gates','score']);parser.add_argument('--arm',choices=['unconstrained','retained']);a=parser.parse_args();p=json.loads(PLAN.read_text())
    core.study.cal.retention.check(p)
    for f,digest in {**p['decision_input_sha256'],**p['slack_input_sha256']}.items():assert sha256_file(Path(f))==digest,f
    assert not any(Path(p['reuse_root']).rglob('*fresh*transcript*.json'))
    torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(core,'ROOT',ROOT),patch.object(core,'PLAN',PLAN),patch.object(core.study.cal.original,'ROOT',ROOT),patch.object(core.study.cal.original,'PLAN',PLAN):
        if a.operation=='prepare':prepare(p)
        elif a.operation=='train':
            assert a.arm and json.loads((ROOT/'warmstart-preflight.json').read_text())['passed']
            assert sha256_file(ROOT/'warmstart/candidate.pt')==json.loads((ROOT/'warmstart-preflight.json').read_text())['warmstart_sha256']
            core.train({**p,'baseline_candidate':str(ROOT/'warmstart/candidate.pt')},a.arm)
        elif a.operation=='gates':assert a.arm;core.gates(p,a.arm)
        else:
            assert json.loads((ROOT/'retained/final-gate.json').read_text())['passed']
            arms=['baseline','retained']
            if json.loads((ROOT/'unconstrained/final-gate.json').read_text())['passed']:arms.append('unconstrained')
            for arm in arms:
                out=ROOT/arm;out.mkdir(exist_ok=True);path=Path(p['baseline_candidate']) if arm=='baseline' else out/'candidate.pt'
                core.study.cal.original.evaluate(core.study.gated.load_gated(p,path),p,out,'embedding')


if __name__=='__main__':main()
