"""Frozen training-gradient balance, without optimizer updates or development data."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments import terrarium_soft_retention as soft
from mochi.experiments.terrarium_body_contrasts import response_indices
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/objective-balance-audit-20261014.json')
OUT=Path(__file__).with_name('objective-audit.json')


def main():
    plan=json.loads(PLAN.read_text())
    for path,digest in plan['input_sha256'].items():assert sha256_file(Path(path))==digest,path
    torch.set_num_threads(2)
    source=Path(plan['source_root']);schedules={n:json.loads((source/file).read_text()) for n,file in [('rehearsal','schedule.json'),('contrast','contrast-schedule.json')]}
    caches={n:torch.load(source/f'embedding-{n}-cache.pt',map_location='cpu',weights_only=True) for n in schedules}
    protection=torch.load(source/'protection.pt',map_location='cpu',weights_only=True)
    parent=torch.load(plan['parent'],map_location='cpu',weights_only=True);results={}
    for variant,path in plan['checkpoints'].items():
        brain=readout.retention.LOADER({'parent':path,'rates':plan['rates']},reset=False)
        groups=readout.CONFIGURE(brain,'readout',plan['rates']);parameters=[p for g in groups for p in g['params']]
        before={k:v.clone() for k,v in brain.state_dict().items()}
        modules={name:deepcopy(getattr(brain,name)).requires_grad_(False).eval() for name in readout.original.validation.TRAINED}
        for name,module in modules.items():module.load_state_dict(parent[name])
        teacher=SimpleNamespace(**modules)
        rows={n:json.loads((source/f'{n}-rows.json').read_text()) for n in schedules}
        indices={n:response_indices(brain,rows[n],caches[n]['labels']) for n in schedules}
        sums={k:torch.zeros(sum(p.numel() for p in parameters)) for k in ['ce','residual','canonical']};losses={k:[] for k in sums}
        for step in range(plan['steps']-plan['batches'],plan['steps']):
            positions={n:torch.cat([indices[n][i] for i in schedules[n][step]]) for n in schedules}
            joined={k:torch.cat([caches[n][k][positions[n]] for n in schedules]) for k in caches['rehearsal']}
            h,f,u=joined['hidden'],joined['sensory'],joined['utterances']
            delta=readout.residual(brain,brain,h,f,u)
            with torch.no_grad():target=readout.residual(brain,teacher,h,f,u)
            values={'ce':F.cross_entropy(brain.speech_logits(h,f,u),joined['labels']),
                'residual':readout.residual_mse(delta,target),
                'canonical':soft.penalty(brain.speech_utterance_conditioner.weight,protection['initial'],protection['protected_features'].float())}
            for name,value in values.items():
                gradients=torch.autograd.grad(value,parameters,retain_graph=True,allow_unused=True)
                sums[name]+=torch.cat([(torch.zeros_like(p) if g is None else g).flatten().detach() for p,g in zip(parameters,gradients,strict=True)])
                losses[name].append(float(value.detach()))
        averages={k:v/plan['batches'] for k,v in sums.items()};retention=averages['residual']+averages['canonical'];ce=averages['ce']
        assert all(torch.equal(before[k],v) for k,v in brain.state_dict().items())
        results[variant]={'loss_mean':{k:sum(v)/len(v) for k,v in losses.items()},'mean_gradient_norm':{k:float(v.norm()) for k,v in averages.items()},
            'ce_retention_cosine':float(F.cosine_similarity(ce,retention,dim=0)),
            'total_mean_gradient_norm':float((ce+retention).norm()),'parameters_exact':True}
    write_json(OUT,{'results':results,'protocol_sha256':sha256_file(PLAN),'scope':plan['claim_boundary']});print(results)


if __name__=='__main__':main()
