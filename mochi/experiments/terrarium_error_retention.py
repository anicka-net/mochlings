"""Training-only residual-retention gradients on remaining errors and matched correct rows."""
from collections import defaultdict
from copy import deepcopy
import json,random,statistics
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments.terrarium_body_contrasts import response_indices
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/error-retention-audit-20261014.json')
ROOT=Path('runs/error-retention-audit-20261014')


def main():
    plan=json.loads(PLAN.read_text())
    for p,h in plan['input_sha256'].items():assert sha256_file(Path(p))==h,p
    torch.set_num_threads(2);ROOT.mkdir(exist_ok=False);source=Path(plan['source_root'])
    brain=readout.retention.LOADER({'parent':plan['candidate'],'rates':plan['rates']});groups=readout.CONFIGURE(brain,'readout',plan['rates'])
    params=[p for g in groups for p in g['params']];before={k:v.clone() for k,v in brain.state_dict().items()}
    parent=torch.load(plan['teacher'],map_location='cpu',weights_only=True)
    modules={n:deepcopy(getattr(brain,n)).requires_grad_(False).eval() for n in readout.original.validation.TRAINED}
    for n,m in modules.items():m.load_state_dict(parent[n])
    teacher=SimpleNamespace(**modules)
    rows=json.loads((source/'contrast-rows.json').read_text());cache=torch.load(source/'embedding-contrast-cache.pt',map_location='cpu',weights_only=True)
    indices=response_indices(brain,rows,cache['labels']);correct={}
    for name,model in [('native',brain),('teacher',teacher)]:
        values=[]
        with torch.no_grad():
            for start in range(0,len(cache['labels']),256):
                h,f,u=[cache[k][start:start+256] for k in ['hidden','sensory','utterances']]
                logits=brain.model.get_output_embeddings()(h+readout.residual(brain,model,h,f,u))
                values.append(logits.argmax(-1)==cache['labels'][start:start+256])
        values=torch.cat(values);correct[name]=[bool(values[ids].all()) for ids in indices]
    rng=random.Random(plan['seed']);wrong=rng.sample([i for i,v in enumerate(correct['native']) if not v],plan['cohort_size'])
    available=defaultdict(list)
    for i,v in enumerate(correct['native']):
        if v:available[(rows[i]['kind'],rows[i]['target'])].append(i)
    matched=[]
    for i in wrong:
        choices=available[rows[i]['kind'],rows[i]['target']];j=rng.choice(choices);matched.append(j);choices.remove(j)
    measurements=[]
    for cohort,selected in [('wrong',wrong),('matched_correct',matched)]:
        for i in selected:
            ids=indices[i];h,f,u=[cache[k][ids] for k in ['hidden','sensory','utterances']]
            delta=readout.residual(brain,brain,h,f,u)
            with torch.no_grad():target=readout.residual(brain,teacher,h,f,u)
            ce=F.cross_entropy(brain.model.get_output_embeddings()(h+delta),cache['labels'][ids]);retention=readout.residual_mse(delta,target)
            def gradient(value):
                gradients=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
                return torch.cat([(torch.zeros_like(p) if g is None else g).flatten().detach() for p,g in zip(params,gradients,strict=True)])
            a,b=gradient(ce),gradient(retention)
            zero=gradient(readout.residual_mse(delta,delta.detach()));assert zero.count_nonzero()==0
            measurements.append({'cohort':cohort,'row':i,'kind':rows[i]['kind'],'target':rows[i]['target'],'teacher_correct':correct['teacher'][i],
                'ce':float(ce.detach()),'residual_mse':float(retention.detach()),'cosine':float(F.cosine_similarity(a,b,dim=0)),
                'ce_gradient_norm':float(a.norm()),'residual_gradient_norm':float(b.norm()),'residual_to_ce_norm':float(b.norm()/a.norm().clamp_min(1e-12))})
    summary={}
    for cohort in ['wrong','matched_correct']:
        selected=[r for r in measurements if r['cohort']==cohort]
        summary[cohort]={'mean_cosine':statistics.mean(r['cosine'] for r in selected),'median_norm_ratio':statistics.median(r['residual_to_ce_norm'] for r in selected),
            'teacher_wrong':sum(not r['teacher_correct'] for r in selected),'total':len(selected)}
    s=summary['wrong'];gate=s['mean_cosine']<=-.3 and s['median_norm_ratio']>=.1 and s['teacher_wrong']>=plan['cohort_size']//2
    assert all(torch.equal(v,brain.state_dict()[k]) for k,v in before.items())
    write_json(ROOT/'results.json',{'summary':summary,'measurements':measurements,'correct_only_retention_trial_gate':gate,'all_model_state_exact':True,
        'native_wrong_rows':len(rows)-sum(correct['native']),'teacher_wrong_rows':len(rows)-sum(correct['teacher']),
        'zero_teacher_difference_gradient_control':True,'protocol_sha256':sha256_file(PLAN),'scope':plan['scope']})
    print(summary,'gate',gate,flush=True)

if __name__=='__main__':main()
