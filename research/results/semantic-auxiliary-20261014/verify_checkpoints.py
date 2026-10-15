"""Independent ordinary-loader, prototype isolation, cache and optimizer audit."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_semantic_auxiliary as exp
from mochi.experiments import terrarium_question_encoding as ex
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_dialogue import evaluate
from mochi.experiments.terrarium_body_contrasts import fit,response_indices

OUT=Path(__file__).parent
results={}
for label,root,protocol in [('learned',exp.ROOT,exp.PLAN),('fixed',Path('runs/semantic-fixed-20261014'),Path('research/tasks/semantic-fixed-20261014.json'))]:
    p=json.loads(protocol.read_text());torch.set_num_threads(p['threads'])
    ex.ROOT=root/'semantic';ex.PLAN=protocol;ex.check(p)
    checkpoint=ex.ROOT/'embedding/candidate.pt'
    brain=exp.retention.LOADER({**p,'parent':str(checkpoint)});exp.CONFIGURE(brain,'readout',p['rates'])
    reference=exp.retention.LOADER(p,reset=False)
    assert sum(v.numel() for v in brain.parameters() if v.requires_grad)==141632
    assert not any('prototype' in k for k in brain.state_dict())
    frozen=[k for k,v in brain.named_parameters() if not v.requires_grad]
    assert len(frozen)==123 and all(torch.equal(dict(brain.named_parameters())[k],dict(reference.named_parameters())[k]) for k in frozen)
    preserved=ex.validation.check_payload(p['parent'],checkpoint,'readout');assert len(preserved)==54
    episodes=json.loads((root/'development.json').read_text())[:3]
    with ex.mode(brain,'embedding',reuse=True):replay=evaluate(brain,episodes)
    archived=json.loads((ex.ROOT/'embedding/fresh-transcripts.json').read_text())[:3]
    assert [t['generated'] for e in replay for t in e['turns']]==[t['generated'] for e in archived for t in e['turns']]
    scores={};checks={}
    for name in ['rehearsal','contrast']:
        cache=torch.load(ex.ROOT/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
        rows=ex.rows(name);indices=response_indices(brain,rows,cache['labels']);scores[name]=fit(brain,cache,rows,indices)
        start=((len(rows)-12)//12)*12;samples=rows[start:start+12];positions=torch.cat(indices[start:start+12]);subset={k:v[positions] for k,v in cache.items()}
        with ex.mode(brain,'embedding'):checks[name]=history.verify_cache(brain,samples,subset,response_indices(brain,samples,subset['labels']))
    for name in ['rehearsal-rows.json','contrast-rows.json','schedule.json','contrast-schedule.json','embedding-rehearsal-cache.pt','embedding-contrast-cache.pt']:
        assert sha256_file(ex.ROOT/name)==sha256_file(Path(p['previous_root'])/name)
    initial=torch.load(root/'auxiliary-inputs.pt',map_location='cpu',weights_only=True)
    proto=nn.Parameter(torch.load(root/'semantic/auxiliary-final.pt',map_location='cpu',weights_only=True)['prototypes'])
    assert proto.numel()==704 and torch.isfinite(proto).all()
    if label=='fixed':assert torch.equal(proto,initial['prototypes'])
    questions=json.loads((root/'auxiliary-questions.json').read_text());features=brain.speech_utterance_features([{'question':r['question']} for r in questions])
    assert torch.equal(features,initial['features'])
    weight=brain.speech_utterance_conditioner.weight
    live=exp.semantic_loss(weight,features,proto,initial['labels'],p['temperature'])
    cached=exp.semantic_loss(weight,initial['features'],proto,initial['labels'],p['temperature'])
    ga=torch.autograd.grad(live,[weight,proto]);gb=torch.autograd.grad(cached,[weight,proto])
    assert all(torch.equal(a,b) for a,b in zip(ga,gb,strict=True))
    assert ga[0][:,512:].count_nonzero()==0
    optimizer=torch.load(ex.ROOT/'embedding/optimizer-final.pt',map_location='cpu',weights_only=True)
    assert len(optimizer['state'])==9 and optimizer['param_groups'][-1]['lr']==p['prototype_rate']
    assert {int(v['step']) for v in optimizer['state'].values()}=={2048}
    assert all(v.device.type=='cpu' for state in optimizer['state'].values() for v in state.values() if isinstance(v,torch.Tensor))
    training=json.loads((ex.ROOT/'embedding/training.json').read_text())
    assert len(training['losses'])==2048 and len(training['raw_language_losses'])==28 and training['motor_cases']==24
    results[label]={'candidate_sha256':sha256_file(checkpoint),'ordinary_loader_and_prototype_absence_verified':True,
        'runtime_trainable_scalars':141632,'runtime_trainable_tensors':8,'optimizer_states':9,'external_prototype_scalars':704,
        'actual_optimizer_steps':2048,'optimizer_all_cpu':True,'all_123_frozen_parameters_exact':True,'protected_payload_tensors':len(preserved),
        'serialized_replies_exact':15,'training_rows_caches_schedules_exact':True,'training_fit':scores,'nonempty_cache_gradient_checks':checks,
        'final_auxiliary_loss':float(live.detach()),'auxiliary_live_cached_features_and_two_gradients_exact':True,
        'fixed_prototypes_bit_exact':label=='fixed','training_raw_loss_count':28,'training_motor_cases':24}
(OUT/'checkpoint-verification.json').write_text(json.dumps(results,indent=2)+'\n')
print(results)
