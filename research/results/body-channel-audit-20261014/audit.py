"""Frozen body-category calibration and direct conditioning scale, no training."""
from itertools import product
import json
from pathlib import Path
import torch
from torch import nn
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_repair import write_json


def main():
    torch.set_num_threads(2)
    checkpoint=Path('runs/readout-retention-20261014/readout/embedding/candidate.pt')
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert bool(payload['speech_readout']['use_care_body_categories'])
    head=nn.Sequential(nn.Linear(4,16),nn.ReLU(),nn.Linear(16,3))
    head.load_state_dict({k:v for k,v in payload['speech_start_head'].items() if k in head.state_dict()});head.requires_grad_(False);head.eval()
    weights=payload['speech_body_conditioner']['2.weight'];sensory_weights=payload['speech_readout_conditioner']['weight'];combined=weights[:,3:7]+sensory_weights[:,:4];before={k:v.clone() for k,v in head.state_dict().items()}
    results={}
    paths={'native_training':'runs/self-history-contrast-20261012/native-train.json','consumed_70000':'runs/readout-retention-20261014/development.json'}
    with torch.no_grad():
        for name,path in paths.items():
            episodes=json.loads(Path(path).read_text())
            unique=sorted({tuple(t['observation']['body_state'][k] for k in ['energy','hunger','fatigue','curiosity']) for ep in episodes for t in ep['turns']})
            x=torch.tensor(unique);gold=torch.tensor([1 if b[2]>=.85 else 0 if b[1]>=.35 else 2 for b in unique])
            pred=head(x).argmax(-1);matrix=[[int(((gold==i)&(pred==j)).sum()) for j in range(3)] for i in range(3)]
            results[name]={'unique_body_states':len(unique),'correct':int((pred==gold).sum()),'confusion_true_rows_pred_cols_hungry_sleepy_play':matrix}
        contrasts=[]
        for energy,fatigue,curiosity in product([.45,.65,.85],[.15,.84,.86,.9],[.25,.5,.75]):
            x=torch.tensor([[energy,h,fatigue,curiosity] for h in [.34,.36]])
            hidden=head[1](head[0](x));categories=torch.nn.functional.one_hot(head(x).argmax(-1),3).float()
            feature=torch.nn.functional.pad(torch.cat([categories,x],-1),(0,9));gamma=feature@weights.T;direct_gamma=gamma+x@sensory_weights[:,:4].T
            contrasts.append({'energy':energy,'fatigue':fatigue,'curiosity':curiosity,'categories':categories.argmax(-1).tolist(),
                'combined_direct_delta_norm':float((direct_gamma[1]-direct_gamma[0]).norm()),'feature_delta_norm':float((feature[1]-feature[0]).norm()),'conditioning_delta_norm':float((gamma[1]-gamma[0]).norm()),
                'hidden_trunk_delta_norm':float((hidden[1]-hidden[0]).norm())})
    assert all(torch.equal(before[k],v) for k,v in head.state_dict().items())
    result={'checkpoint_sha256':sha256_file(checkpoint),'source_sha256':sha256_file(Path(__file__)),
        'input_sha256':{p:sha256_file(Path(p)) for p in paths.values()},'category_calibration':results,
        'combined_direct_raw_body_column_norms':combined.norm(dim=0).tolist(),'body_conditioner_column_norms':weights.norm(dim=0).tolist(),'boundary_contrasts':contrasts,
        'scope':'Explicit frozen body-module computation, not layer localization or information-absence claim. Raw numerical body channels remain present. Counterfactual tensor inputs only; no simulator mutation, training, new heldout fixture or runtime change.'}
    write_json(Path(__file__).with_name('audit.json'),result)
    print(results);print('Raw body column norms',weights[:,3:7].norm(dim=0).tolist())
    for same in [False,True]:
        group=[r for r in contrasts if (r['categories'][0]==r['categories'][1])==same]
        print('same category',same,'pairs',len(group),'gamma delta',[min(r['conditioning_delta_norm'] for r in group),max(r['conditioning_delta_norm'] for r in group)] if group else [])


if __name__=='__main__':main()
