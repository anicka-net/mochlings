"""Training-only previous-word constrained regression; current half is unchanged."""
import json
from pathlib import Path
import torch
from unittest.mock import patch
from mochi.experiments import terrarium_self_history as history
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments.terrarium_dialogue import PHRASES
from mochi.experiments.terrarium_body_contrasts import fit,response_indices
from mochi.experiments.terrarium_repair import write_json,language_loss
from mochi.experiments import terrarium_speech_adapter as validation

PLAN=Path('research/tasks/previous-projection-20261014.json')
ROOT=Path('runs/previous-projection-20261014')


def solve_delta(features,residual,protected,alpha):
    """Minimum ridge correction in the protected input subspace's orthogonal complement."""
    _,s,right=torch.linalg.svd(protected,full_matrices=False)
    rank=int((s>s[0]*1e-9).sum());basis=right[:rank].T
    novel=features-(features@basis)@basis.T
    dual=torch.linalg.solve(novel@novel.T+alpha*torch.eye(len(novel),dtype=novel.dtype),residual)
    delta=(novel.T@dual).T
    assert float((delta@protected.T).abs().max())<1e-8
    return delta,rank


def main():
    plan=json.loads(PLAN.read_text())
    for p,h in plan['input_sha256'].items():assert sha256_file(Path(p))==h,p
    assert json.loads(Path(plan['oracle_result']).read_text())['previous_only_gate']
    torch.set_num_threads(2);torch.manual_seed(20261014);ROOT.mkdir(exist_ok=False)
    with patch.object(history,'ROOT',Path(plan['source_root'])):
        data={n:history.load_rows(n) for n in ['rehearsal','contrast']}
    kinds={}
    for rows in data.values():
        for row in rows:
            q,k=row['question'],row['kind'];assert q not in kinds or kinds[q]==k;kinds[q]=k
    canonical={('clarify' if k=='ambiguous' else k):qs[0] for k,qs in PHRASES['train'].items()}
    protected=sorted({r['previous_question'] for r in data['rehearsal'] if r['previous_question']}|{q for qs in PHRASES['train'].values() for q in qs})
    queries=sorted(set(kinds)-set(protected));assert queries
    brain=retention.LOADER(plan);brain.requires_grad_(False);brain.eval()
    raw=language_loss(brain);motor=validation.motor_outputs(brain,data['rehearsal'][:24])
    before={k:v.clone() for k,v in brain.state_dict().items()};weight=brain.speech_utterance_conditioner.weight
    with torch.no_grad():
        x=brain.speech_utterance_features([{'previous_question':q} for q in queries])[:,brain.d_model:].double()
        p=brain.speech_utterance_features([{'previous_question':q} for q in protected])[:,brain.d_model:].double()
        c=brain.speech_utterance_features([{'previous_question':canonical[kinds[q]]} for q in queries])[:,brain.d_model:].double()
        initial=weight[:,brain.d_model:].double();targets=c@initial.T;residual=targets-x@initial.T
        scale=brain.d_model**.5;delta,rank=solve_delta(x/scale,residual,p/scale,plan['ridge_alpha']);updated=(initial+delta/scale).float()
        error=float(((updated.double()-initial)@p.T).abs().max());assert error<plan['protected_max_error']
        initial_mse=float(residual.square().mean());final_mse=float((targets-x@updated.double().T).square().mean())
        weight[:,brain.d_model:].copy_(updated)
    assert all(torch.equal(v,brain.state_dict()[k]) for k,v in before.items() if k!='speech_utterance_conditioner.weight')
    assert torch.equal(weight[:,:brain.d_model],before['speech_utterance_conditioner.weight'][:,:brain.d_model])
    scores={};baseline=retention.LOADER(plan)
    for n,rows in data.items():
        cache=torch.load(Path(plan['source_root'])/f'embedding-{n}-cache.pt',map_location='cpu',weights_only=True)
        indices=response_indices(brain,rows,cache['labels']);scores[n]={'initial':fit(baseline,cache,rows,indices),'projected':fit(brain,cache,rows,indices)}
    path=ROOT/'candidate.pt';brain.save_bridge_checkpoint(path,extra_meta={'experiment_plan_sha256':sha256_file(PLAN),'experimental_loader_required':False,'offline_constrained_previous_conditioning_projection':True})
    preserved=validation.check_payload(plan['parent'],path,'readout')
    assert language_loss(brain)==raw
    assert all(torch.equal(a,b) for x,y in zip(motor,validation.motor_outputs(brain,data['rehearsal'][:24]),strict=True) for a,b in zip(x,y,strict=True))
    restored=retention.LOADER({**plan,'parent':str(path)})
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in brain.state_dict().items())
    passed=final_mse<=initial_mse*plan['maximum_mse_ratio'] and scores['rehearsal']['projected']['all']['correct']>=scores['rehearsal']['initial']['all']['correct']
    write_json(ROOT/'results.json',{'preflight_passed':passed,'semantic_mse_initial':initial_mse,'semantic_mse_final':final_mse,'protected_max_condition_change':error,
        'protected_questions':len(protected),'protected_rank':rank,'fitted_questions':len(queries),'all_nonword_states_exact':True,'current_word_half_exact':True,
        'ordinary_loader_roundtrip_exact':True,'protected_payload_tensors':len(preserved),'raw_language_losses':raw,'motor_cases_exact':24,'candidate_sha256':sha256_file(path),'training_fit':scores,'protocol_sha256':sha256_file(PLAN),
        'scope':'Offline type annotations only fit continuous canonical word-conditioning targets. Folded into native512→64 previous word matrix; no query classifier/dictionary/branch at inference. Training support fit is not generation acceptance; no heldout rows train these weights.'})
    print('gate',passed,'mse',initial_mse,final_mse,'protectederror',error,flush=True)

if __name__=='__main__':main()
