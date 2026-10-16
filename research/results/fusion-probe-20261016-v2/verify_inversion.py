"""Independent log1p inversion and fixed-readout prediction reconstruction."""
from pathlib import Path
import json
import torch

torch.set_num_threads(2)
OUT=Path(__file__).parent;ROOT=Path('runs/fusion-probe-20261016-v2')
values=torch.load(ROOT/'features.pt',map_location='cpu',weights_only=True)
weights=torch.load(ROOT/'probe-weights.pt',map_location='cpu',weights_only=True)['joint_pre_tanh']['true']
result=json.loads((OUT/'inversion-check.json').read_text());receipt={}
for split in ['train','test']:
    z=values[split]['joint_tanh'].double().clamp(-result['atanh_clip_z'],result['atanh_clip_z'])
    inverse=.5*(torch.log1p(z)-torch.log1p(-z))
    torch.testing.assert_close(inverse,torch.atanh(z),atol=1e-12,rtol=1e-12)
    pre=values[split]['joint_pre_tanh'].double();truth=values[split+'_labels']
    for name,x in [('pre',pre),('native_tanh',values[split]['joint_tanh'].double()),('clipped_pre',pre.clamp(-result['pre_clip'],result['pre_clip'])),('inverse_tanh',inverse)]:
        normalized=x/torch.linalg.vector_norm(x,dim=1,keepdim=True).clamp_min(1e-12)
        pred=(torch.cat([normalized,torch.ones(len(x),1,dtype=torch.float64)],1)@weights).argmax(1)
        assert pred.tolist()==result['splits'][split]['scores'][name]['predictions']
        assert int((pred==truth).sum())==result['splits'][split]['scores'][name]['correct']
    receipt[split]={'all_four_prediction_vectors_recomputed':True,'inverse_and_clipped_pre_predictions_identical':result['splits'][split]['scores']['inverse_tanh']['predictions']==result['splits'][split]['scores']['clipped_pre']['predictions']}
old=Path('runs/fusion-probe-20261016')
receipt['superseded_pilot_all28_prediction_vectors_match_corrected_run']=json.loads((old/'predictions.json').read_text())==json.loads((ROOT/'predictions.json').read_text())
(OUT/'inversion-verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt)
