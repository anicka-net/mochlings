import json,hashlib,inspect,torch
from pathlib import Path
root=Path('runs/exact-retention-20261016/retained');state=next(iter(torch.load(root/'optimizer-final.pt',map_location='cpu',weights_only=True)['state'].values()))
r=json.loads(Path('research/results/exact-retention-20261016/verification.json').read_text())['arms']['retained']
final=r['final_objective']['total'];delta=abs(final-state['prev_loss']);step=float((state['d']*state['t']).abs().max());gtd=float(state['prev_flat_grad'].dot(state['d']))
source=Path(inspect.getsourcefile(torch.optim.LBFGS))
result={'torch_version':torch.__version__,'lbfgs_source':str(source),'lbfgs_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'iterations':state['n_iter'],'evaluations':state['func_evals'],'final_gradient_inf':r['gradient_diagnostic']['final_objective_gradient_inf_norm'],'gradient_tolerance':1e-7,'previous_loss':state['prev_loss'],'accepted_final_loss':final,'absolute_loss_change':delta,'change_tolerance':1e-10,'accepted_step_multiplier':float(state['t']),'max_abs_parameter_step':step,'previous_gradient_dot_direction':gtd,'gradient_criterion_met':r['gradient_diagnostic']['final_objective_gradient_inf_norm']<=1e-7,'parameter_change_criterion_met':step<=1e-10,'loss_change_criterion_met':delta<1e-10,'iteration_cap_reached':state['n_iter']>=300,'evaluation_cap_reached':state['func_evals']>=600,'interpretation':'Installed LBFGS stop ordering and saved accepted state identify loss-change termination, not gradient convergence or iteration/evaluation cap. This is not a proof about model capacity or joint constraint feasibility.'}
assert result['loss_change_criterion_met'] and not any(result[k] for k in ['gradient_criterion_met','parameter_change_criterion_met','iteration_cap_reached','evaluation_cap_reached'])
assert gtd < -1e-10 and float(state['t'])!=1
Path('research/results/exact-retention-20261016/optimizer-stop.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
