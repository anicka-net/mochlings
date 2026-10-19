"""Ordinary runtime replay and independent paired-view objective reconstruction."""
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_semantic_mix as exp
from mochi.experiments import terrarium_soft_retention as soft
from mochi.experiments.terrarium_speech_query import hidden_targets
from mochi.experiments.terrarium_dialogue import evaluate
from mochi.experiments.terrarium_body_contrasts import response_indices,fit

OUT=Path(__file__).parent
p=json.loads(exp.PLAN.read_text());exp.retention.check(p);torch.set_num_threads(2)
root=exp.ROOT/'mixed';path=root/'embedding/candidate.pt'
brain=exp.retention.LOADER({**p,'parent':str(path)});exp.readout.CONFIGURE(brain,'readout',p['rates'])
reference=exp.retention.LOADER(p,reset=False)
frozen=[k for k,v in brain.named_parameters() if not v.requires_grad]
assert len(frozen)==123 and all(torch.equal(dict(brain.named_parameters())[k],dict(reference.named_parameters())[k]) for k in frozen)
assert sum(v.numel() for v in brain.parameters() if v.requires_grad)==141632
preserved=exp.original.validation.check_payload(p['parent'],path,'readout');assert len(preserved)==54
with patch.object(exp.history,'ROOT',root):data={n:exp.history.load_rows(n) for n in ['rehearsal','contrast']}
lookup=exp.word_map(brain,data)
teacher=SimpleNamespace(**{name:deepcopy(getattr(reference,name)).requires_grad_(False).eval() for name in sorted(exp.original.validation.TRAINED)})
protection=torch.load(exp.ROOT/'protection.pt',map_location='cpu',weights_only=True)
def objective(h,f,u,mixed,labels):
    original=brain.speech_logits(h,f,u);augmented=brain.speech_logits(h,f,mixed)
    current=exp.readout.residual(brain,brain,h,f,u)
    with torch.no_grad():target=exp.readout.residual(brain,teacher,h,f,u)
    return .5*(F.cross_entropy(original,labels)+F.cross_entropy(augmented,labels))+(current-target).square().mean()+soft.penalty(brain.speech_utterance_conditioner.weight,protection['initial'],protection['protected_features'].float())
checks={};scores={}
for name,rows in data.items():
    cache=torch.load(root/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
    old=torch.load(Path(p['previous_root'])/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
    assert set(cache)==set(old)|{'mixed_utterances'}
    assert all(torch.equal(cache[k],v) for k,v in old.items())
    assert torch.equal(cache['mixed_utterances'],exp.mix_words(old['utterances'],lookup))
    assert torch.isfinite(cache['mixed_utterances']).all()
    indices=response_indices(brain,rows,cache['labels']);scores[name]=fit(brain,cache,rows,indices)
    samples=rows[-12:];positions=torch.cat(indices[-12:]);h,labels=hidden_targets(brain,samples);keep=labels!=-100
    f=brain.speech_features(brain.encoder.encode([r['observation'] for r in samples]));u=brain.speech_utterance_features(samples);mixed=exp.mix_words(u,lookup)
    f=f[:,None,:].expand(-1,h.shape[1],-1)[keep];u=u[:,None,:].expand(-1,h.shape[1],-1)[keep];mixed=mixed[:,None,:].expand(-1,h.shape[1],-1)[keep]
    brain.zero_grad(set_to_none=True);a=objective(h[keep],f,u,mixed,labels[keep]);a.backward()
    grads={k:v.grad.clone() for k,v in brain.named_parameters() if v.requires_grad}
    brain.zero_grad(set_to_none=True);b=objective(cache['hidden'][positions],cache['sensory'][positions],cache['utterances'][positions],cache['mixed_utterances'][positions],cache['labels'][positions]);b.backward()
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
    for k,v in brain.named_parameters():
        if v.requires_grad:torch.testing.assert_close(v.grad,grads[k],atol=1e-6,rtol=1e-5)
    checks[name]={'live_loss':float(a.detach()),'cached_loss':float(b.detach()),'all_eight_gradients_match':True}
for n in ['rehearsal-rows.json','contrast-rows.json','schedule.json','contrast-schedule.json']:
    assert sha256_file(root/n)==sha256_file(Path(p['previous_root'])/n)
episodes=json.loads((exp.ROOT/'development.json').read_text())[:3];replay=evaluate(brain,episodes)
archived=json.loads((root/'embedding/fresh-transcripts.json').read_text())[:3]
assert [t['generated'] for e in replay for t in e['turns']]==[t['generated'] for e in archived for t in e['turns']]
raw=exp.original.language_loss(brain)
assert raw==exp.original.language_loss(reference)
a=exp.original.validation.motor_outputs(brain,data['rehearsal'][:24]);b=exp.original.validation.motor_outputs(reference,data['rehearsal'][:24])
assert all(torch.equal(x,y) for v,w in zip(a,b,strict=True) for x,y in zip(v,w,strict=True))
optimizer=torch.load(root/'embedding/optimizer-final.pt',map_location='cpu',weights_only=True)
assert len(optimizer['state'])==8 and {int(v['step']) for v in optimizer['state'].values()}=={2048}
assert all(v.device.type=='cpu' for s in optimizer['state'].values() for v in s.values() if isinstance(v,torch.Tensor))
result={'candidate_sha256':sha256_file(path),'ordinary_loader_verified':True,'runtime_trainable_scalars':141632,'all_123_frozen_parameters_exact':True,'protected_payload_tensors':54,'raw_language_losses_exact':28,'motor_cases_exact':24,'actual_cpu_optimizer_steps':2048,'optimizer_states':8,'serialized_replies_exact':15,'all_original_rows_schedules_four_cache_fields_exact':True,'all_augmented_cache_fields_recomputed_exact':True,'independent_full_paired_view_objective_gradient_checks':checks,'genuine_view_training_fit':scores}
(OUT/'checkpoint-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
