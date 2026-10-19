"""One larger evaluation budget for the fixed, precision-checked objective."""
import json
from pathlib import Path
import time
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_retention_precision as trial

PLAN=Path('research/tasks/retention-budget-plan-20261016.json')
ROOT=Path('runs/retention-budget-20261016')


def main():
    p=json.loads(PLAN.read_text())
    for f,digest in p['budget_input_sha256'].items():assert sha256_file(Path(f))==digest,f
    native=torch.optim.LBFGS
    def logging_optimizer(*args,**kwargs):
        optimizer=native(*args,**kwargs);step=optimizer.step
        def logged_step(closure):
            calls=0;best=float('inf');start=time.perf_counter()
            def logged_closure():
                nonlocal calls,best
                value=closure();calls+=1;best=min(best,float(value.detach()))
                if calls%100==0:print(json.dumps({'closures':calls,'trial_objective':float(value.detach()),'best_tested_objective':best,'seconds':time.perf_counter()-start}),flush=True)
                return value
            return step(logged_closure)
        optimizer.step=logged_step
        return optimizer
    with patch.object(trial,'PLAN',PLAN),patch.object(trial,'ROOT',ROOT),patch.object(torch.optim,'LBFGS',logging_optimizer):trial.main()


if __name__=='__main__':main()
