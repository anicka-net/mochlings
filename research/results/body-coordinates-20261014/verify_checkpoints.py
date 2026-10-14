"""Explicit-mode serialized replay, nonempty cache gradient checks and train fit."""
import json
from pathlib import Path
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_question_encoding as ex
from mochi.experiments.terrarium_dialogue import evaluate
from mochi.experiments.terrarium_body_contrasts import fit,response_indices
from mochi.experiments.terrarium_self_history import verify_cache
from mochi.experiments.terrarium_speech_adapter import configure,check_payload
from mochi.terrarium.session import TerrariumSession
from mochi.terrarium.habitat import TerrariumHabitat

from mochi.experiments import terrarium_body_coordinates as budget
ex.ROOT=budget.ROOT
ex.PLAN=budget.PLAN
OUT=Path(__file__).parent
plan=json.loads(ex.PLAN.read_text());ex.check(plan);torch.set_num_threads(plan['threads'])
episodes=json.loads((ex.ROOT/'development.json').read_text())[:3]
results={}
for variant in plan['variants']:
    arm='embedding'
    ex.ROOT=budget.ROOT/variant
    ex.check(plan)
    receipts=json.loads((ex.ROOT/'cache-receipts.json').read_text())
    checkpoint=ex.ROOT/arm/'candidate.pt'
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert payload['metadata']['question_feature_mode']==arm
    assert payload['metadata']['experimental_loader_required']==(arm=='contextual')
    brain=TerrariumSession(checkpoint_path=checkpoint,habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    (budget.retention.word_configure if variant=='word' else budget.readout.CONFIGURE)(brain,'readout',plan['rates'])
    with ex.mode(brain,arm,reuse=True): restored=evaluate(brain,episodes)
    archived=json.loads((ex.ROOT/arm/'fresh-transcripts.json').read_text())[:3]
    assert [t['generated'] for e in restored for t in e['turns']]==[t['generated'] for e in archived for t in e['turns']]
    preserved=check_payload(plan['parent'],checkpoint,'readout');checks={};scores={}
    reference=budget.retention.LOADER(plan,reset=False);added_fit={}
    for name in ['rehearsal','contrast']:
        path=ex.ROOT/f'{arm}-{name}-cache.pt';assert sha256_file(path)==receipts[f'{arm}-{name}']['sha256']
        cache=torch.load(path,map_location='cpu',weights_only=True);rows=ex.rows(name)
        indices=response_indices(brain,rows,cache['labels']);scores[name]=fit(brain,cache,rows,indices)
        if name=='contrast':
            added=rows[plan['base_contrast_rows']:];positions=torch.cat(indices[plan['base_contrast_rows']:])
            ac={k:v[positions] for k,v in cache.items()};ai=response_indices(brain,added,ac['labels'])
            added_fit={'initial':fit(reference,ac,added,ai),'final':fit(brain,ac,added,ai)}
        start=((len(rows)-12)//12)*12
        samples=rows[start:start+12];lo=int(indices[start][0]);hi=int(indices[start+11][-1])+1
        subset={k:v[lo:hi] for k,v in cache.items()};local=response_indices(brain,samples,subset['labels'])
        with ex.mode(brain,arm): checks[name]={'batch_start':start,'history_lengths':[len(r['text_ids']) for r in samples],**verify_cache(brain,samples,subset,local)}
    optimizer=torch.load(ex.ROOT/arm/'optimizer-final.pt',map_location='cpu',weights_only=True)
    actual_steps=sorted({int(state['step']) for state in optimizer['state'].values()})
    assert actual_steps==[plan['steps']]
    policies=[g['body_affine_coordinates'] for g in optimizer['param_groups'] if 'body_affine_coordinates' in g]
    assert len(policies)==(1 if variant=='centered' else 0)
    if policies:
        mean,scale=budget.body_statistics(plan)
        assert policies[0]=={'mean':mean.tolist(),'scale':scale.tolist(),'weight_decay_space':'normalized'}
    for name in ['rehearsal-rows.json','contrast-rows.json','schedule.json','contrast-schedule.json','embedding-rehearsal-cache.pt','embedding-contrast-cache.pt']:
        assert sha256_file(ex.ROOT/name)==sha256_file(Path(plan['previous_root'])/name)

    assert all(value.device.type=='cpu' for state in optimizer['state'].values() for value in state.values() if isinstance(value,torch.Tensor))
    frozen=[name for name,p in brain.named_parameters() if not p.requires_grad]
    assert all(torch.equal(dict(brain.named_parameters())[name],dict(reference.named_parameters())[name]) for name in frozen)
    results[variant]={'optimizer_stage_steps':actual_steps,'optimizer_cpu_only':True,'coordinate_policy_verified':True,'source_rows_caches_schedules_exact':True,'all_frozen_parameters_exact':True,'frozen_parameter_count':len(frozen),'candidate_sha256':sha256_file(checkpoint),'serialized_replay_exact':True,'serialized_replay_turns':15,
        'preserved_tensor_count':len(preserved),'nonempty_cache_gradient_checks':checks,'training_fit':scores,'added_training_fit':added_fit,
        'training_fit_scope':'Post-hoc complete teacher-forced response+EOS; not free-generation/heldout acceptance or candidate selection.'}
(OUT/'checkpoint-verification.json').write_text(json.dumps(results,indent=2)+'\n')
print({a:{n:s['all'] for n,s in r['training_fit'].items()} for a,r in results.items()})
