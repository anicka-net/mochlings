"""Fixed optimizer precision control on the unchanged full-vocabulary loss."""
import argparse
import importlib
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_exact_retention as exact
from mochi.experiments.terrarium_repair import write_json

core=exact.core
PLAN=Path('research/tasks/retention-precision-plan-20261016.json')
ROOT=Path('runs/retention-precision-20261016')


def prepare(p):
    ROOT.mkdir(exist_ok=False);source=Path(p['reuse_root'])
    for f in source.iterdir():
        if f.is_file() and f.name not in ['manifest.json','comparison-gate.json']:(ROOT/f.name).symlink_to(f.resolve())
    for arm in ['retained','unconstrained']:
        out=ROOT/arm;out.mkdir()
        names=['added-rows.json','added-cache.pt','added-fit-inputs.pt']
        if arm=='unconstrained':names+=['candidate.pt','head-fit.pt','optimizer-final.pt','optimization-receipt.json']
        for name in names:(out/name).symlink_to((source/arm/name).resolve())
    write_json(ROOT/'manifest.json',{'plan_sha256':sha256_file(PLAN),'outside_max_sha256':sha256_file(ROOT/'outside-max.pt'),'constraints_sha256':sha256_file(ROOT/'decision-constraints.pt'),'fixture_sha256':sha256_file(ROOT/'development.json'),'same_saved_warmstart_sha256':sha256_file(Path(p['warmstart_candidate'])),'reused_previous_measurements_and_control':True,'optimizer_change_tolerance':p['optimizer_change_tolerance'],'line_search_change_tolerance':p['line_search_change_tolerance']})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','gates','score']);a=parser.parse_args();p=json.loads(PLAN.read_text())
    core.study.cal.retention.check(p)
    for f,digest in {**p['decision_input_sha256'],**p['slack_input_sha256'],**p['exact_input_sha256'],**p['precision_input_sha256']}.items():assert sha256_file(Path(f))==digest,f
    assert not any(Path(p['reuse_root']).rglob('*fresh*transcript*.json'))
    torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(core,'ROOT',ROOT),patch.object(core,'PLAN',PLAN),patch.object(core.study.cal.original,'ROOT',ROOT),patch.object(core.study.cal.original,'PLAN',PLAN):
        if a.operation=='prepare':prepare(p)
        elif a.operation=='train':
            assert sha256_file(ROOT/'outside-max.pt')==json.loads((ROOT/'manifest.json').read_text())['outside_max_sha256']
            outside=torch.load(ROOT/'outside-max.pt',map_location='cpu',weights_only=True)
            def penalty(bank,correction,labels,protected,baseline_gold,margin):return exact.exact_penalty(bank,correction,labels,protected,outside,margin)
            optimizer=torch.optim.LBFGS;module=importlib.import_module('torch.optim.lbfgs');search=module._strong_wolfe
            def configured_optimizer(*args,**kwargs):
                assert kwargs['tolerance_change']==1e-10
                return optimizer(*args,**{**kwargs,'tolerance_change':p['optimizer_change_tolerance']})
            def configured_search(*args,**kwargs):return search(*args,**{**kwargs,'tolerance_change':p['line_search_change_tolerance']})
            with patch.object(core,'decision_penalty',penalty),patch.object(torch.optim,'LBFGS',configured_optimizer),patch.object(module,'_strong_wolfe',configured_search):
                core.train({**p,'baseline_candidate':p['warmstart_candidate']},'retained')
        elif a.operation=='gates':
            for arm in ['unconstrained','retained']:core.gates(p,arm)
        else:
            assert json.loads((ROOT/'retained/final-gate.json').read_text())['passed']
            arms=['baseline','retained']
            if json.loads((ROOT/'unconstrained/final-gate.json').read_text())['passed']:arms.append('unconstrained')
            for arm in arms:
                out=ROOT/arm;out.mkdir(exist_ok=True);path=Path(p['baseline_candidate']) if arm=='baseline' else out/'candidate.pt'
                core.study.cal.original.evaluate(core.study.gated.load_gated(p,path),p,out,'embedding')


if __name__=='__main__':main()
