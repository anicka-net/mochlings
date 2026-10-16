import importlib
import json
import sys
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_retention_precision as ex


def test_precision_overrides_apply_during_fit_and_restore_optimizer(monkeypatch,tmp_path):
    plan={'seed':1,'reuse_root':str(tmp_path/'unused'),'warmstart_candidate':'unused',
          'optimizer_change_tolerance':1e-14,'line_search_change_tolerance':1e-14,
          **{k:{} for k in ['decision_input_sha256','slack_input_sha256','exact_input_sha256','precision_input_sha256']}}
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
    torch.save(torch.zeros(1),tmp_path/'outside-max.pt')
    (tmp_path/'manifest.json').write_text(json.dumps({'outside_max_sha256':sha256_file(tmp_path/'outside-max.pt')}))
    monkeypatch.setattr(ex,'PLAN',path);monkeypatch.setattr(ex,'ROOT',tmp_path)
    monkeypatch.setattr(ex.core.study.cal.retention,'check',lambda p:None)
    monkeypatch.setattr(sys,'argv',['precision','train'])
    module=importlib.import_module('torch.optim.lbfgs');original=torch.optim.LBFGS;seen={}
    def search(*args,**kwargs):seen['line_floor']=kwargs['tolerance_change']
    monkeypatch.setattr(module,'_strong_wolfe',search)
    def fit(p,arm):
        optimizer=torch.optim.LBFGS([torch.nn.Parameter(torch.zeros(1))],tolerance_change=1e-10)
        seen['optimizer_floor']=optimizer.param_groups[0]['tolerance_change']
        module._strong_wolfe('configuration_probe')
        assert arm=='retained'
    monkeypatch.setattr(ex.core,'train',fit)
    with torch.random.fork_rng(devices=[]):ex.main()
    assert seen=={'optimizer_floor':1e-14,'line_floor':1e-14}
    assert torch.optim.LBFGS is original and module._strong_wolfe is search
