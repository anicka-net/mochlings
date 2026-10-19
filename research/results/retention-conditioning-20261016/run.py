"""Training-feature conditioning and invertible-coordinate parity; no model fit."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_decision_retention import arrays

plan_path=Path('research/tasks/retention-conditioning-20261016.json');p=json.loads(plan_path.read_text())
for f,digest in p['input_sha256'].items():assert sha256_file(Path(f))==digest,f
torch.set_num_threads(2);original=json.loads(Path(p['training_plan']).read_text());v,n=arrays(original)
x=torch.cat([v['z'],torch.ones(len(v['z']),1,dtype=torch.float64)],1)
gram=x.T@(v['weights'][:,None]*x);gram=(gram+gram.T)/2
e,u=torch.linalg.eigh(gram);positive=e>e.max()*p['support_relative_cutoff']
condition=float(e.max()/e[positive].min());ridge=float(e.max())*p['relative_ridge']
scales=(e.clamp(min=0)+ridge).sqrt();forward=(u/scales)@u.T;inverse=(u*scales)@u.T
torch.testing.assert_close(forward@inverse,torch.eye(193,dtype=torch.float64),atol=1e-8,rtol=1e-8)
payload=torch.load(original['warmstart_candidate'],map_location='cpu',weights_only=True)['speech_readout']
w=payload['body_gated_calibrator.weight'].double();b=payload['body_gated_calibrator.bias'].double()
initial=torch.cat([w,b[:,None]],1);coordinate=initial@inverse
white=x@forward;folded=coordinate@forward.T
error=float((F.linear(white,coordinate)-F.linear(v['z'],w,b)).abs().max())
fold_error=float((folded-initial).abs().max())
assert coordinate.numel()==9457
passed=condition>p['minimum_condition'] and error<p['maximum_parity_error'] and fold_error<p['maximum_parity_error']
target=Path(__file__).with_name('transform.pt');torch.save({'forward':forward,'inverse':inverse,'gram_eigenvalues':e},target)
result={'protocol_sha256':sha256_file(plan_path),'feature_dimensions_including_intercept':193,'tokens':len(x),'supported_rank':int(positive.sum()),'support_relative_cutoff':p['support_relative_cutoff'],'supported_condition':condition,'minimum_eigenvalue':float(e.min()),'maximum_eigenvalue':float(e.max()),'relative_ridge':p['relative_ridge'],'ridge':ridge,'maximum_all_token_correction_parity_error':error,'maximum_fold_back_coefficient_error':fold_error,'same_scalars':9457,'transform_sha256':sha256_file(target),'whitening_feasibility_gate_passed':passed,'no_model_fit_or_generation':True,'scope':p['scope']}
Path(__file__).with_name('result.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
