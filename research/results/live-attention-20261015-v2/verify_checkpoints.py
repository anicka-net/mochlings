"""Independent normal-runtime loading, retention and accumulated-gradient audit."""
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_live_attention as exp
from mochi.experiments import terrarium_live_attention_preflight as base
from mochi.experiments import terrarium_live_attention_buckets as buckets
from mochi.experiments.terrarium_dialogue import evaluate
from mochi.experiments.terrarium_body_contrasts import response_indices

OUT=Path(__file__).parent
p=json.loads(exp.PLAN.read_text());exp.retention.check(p);torch.set_num_threads(2)
reference=exp.load_checkpoint(p['parent']);reference.eval()
teacher=SimpleNamespace(**{name:deepcopy(getattr(reference,name)).requires_grad_(False).eval() for name in sorted(exp.adapter.TRAINED)})
samples=[];chunks=[];data={}
for name in ['rehearsal','contrast']:
    with patch.object(exp.history,'ROOT',exp.ROOT):data[name]=exp.history.load_rows(name)
    rows=data[name];schedule=json.loads((exp.ROOT/('schedule.json' if name=='rehearsal' else 'contrast-schedule.json')).read_text())
    assert len(schedule)==1280 and all(len(b)==16 for b in schedule)
    assert {i for b in schedule for i in b}==set(range(len(rows)))
    cache=torch.load(exp.ROOT/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
    indices=response_indices(reference,rows,cache['labels']);ids=schedule[0]
    samples += [rows[i] for i in ids];positions=torch.cat([indices[i] for i in ids]);chunks.append({k:v[positions] for k,v in cache.items()})
joined={k:torch.cat([c[k] for c in chunks]) for k in chunks[0]}
raw=exp.language_loss(reference);motor=exp.adapter.motor_outputs(reference,data['rehearsal'][:24]);results={}
for arm in p['variants']:
    root=exp.ROOT/arm/'embedding';path=root/'candidate.pt';brain=exp.load_checkpoint(path);brain.eval()
    assert bool(brain.speech_attention_adapters.enabled)==(arm=='attention')
    exp.adapter.configure(brain,arm,p['rates'])
    names=[k for k,v in brain.named_parameters() if v.requires_grad]
    assert len(names)==(12 if arm=='attention' else 8)
    assert sum(v.numel() for v in brain.parameters() if v.requires_grad)==(174400 if arm=='attention' else 141632)
    frozen=[k for k,v in brain.named_parameters() if not v.requires_grad]
    assert len(frozen)==(119 if arm=='attention' else 123)
    assert all(torch.equal(dict(brain.named_parameters())[k],dict(reference.named_parameters())[k]) for k in frozen)
    assert exp.language_loss(brain)==raw
    assert all(torch.equal(a,b) for x,y in zip(motor,exp.adapter.motor_outputs(brain,data['rehearsal'][:24]),strict=True) for a,b in zip(x,y,strict=True))
    protected=exp.adapter.check_payload(p['parent'],path,arm);assert len(protected)==(49 if arm=='attention' else 54)
    optimizer=torch.load(root/'optimizer-final.pt',map_location='cpu',weights_only=True)
    assert len(optimizer['state'])==len(names)
    assert {int(v['step']) for v in optimizer['state'].values()}=={1280}
    assert all(v.device.type=='cpu' for s in optimizer['state'].values() for v in s.values() if isinstance(v,torch.Tensor))
    receipt=json.loads((root/'optimization-receipt.json').read_text())
    assert receipt['steps']==len(receipt['losses'])==1280 and all(torch.isfinite(torch.tensor(receipt['losses'])))
    assert receipt['candidate_sha256']==sha256_file(path) and receipt['optimizer_sha256']==sha256_file(root/'optimizer-final.pt')
    fixture=json.loads((exp.ROOT/'development.json').read_text())[:3]
    replay=evaluate(brain,fixture);archive=json.loads((root/'fresh-transcripts.json').read_text())[:3]
    assert [t['generated'] for e in replay for t in e['turns']]==[t['generated'] for e in archive for t in e['turns']]
    for name in ['rehearsal-rows.json','contrast-rows.json','embedding-rehearsal-cache.pt','embedding-contrast-cache.pt']:
        assert sha256_file(exp.ROOT/name)==sha256_file(Path(p['previous_root'])/name)
    protection=torch.load(exp.ROOT/'protection.pt',map_location='cpu',weights_only=True)
    def canonical():return exp.soft.penalty(brain.speech_utterance_conditioner.weight,protection['initial'],protection['protected_features'].float())
    brain.zero_grad(set_to_none=True);full=base.objective(brain,samples,joined,teacher)+canonical();full.backward()
    grads={k:v.grad.clone() for k,v in brain.named_parameters() if v.requires_grad}
    brain.zero_grad(set_to_none=True);accumulated=buckets.backward(brain,samples,joined,teacher);penalty=canonical();penalty.backward();accumulated+=penalty.detach()
    torch.testing.assert_close(full.detach(),accumulated,atol=1e-6,rtol=1e-6)
    diffs={}
    for k,v in brain.named_parameters():
        if v.requires_grad:
            torch.testing.assert_close(v.grad,grads[k],atol=1e-6,rtol=1e-4);diffs[k]=float((v.grad-grads[k]).abs().max())
    results[arm]={'ordinary_runtime_loader_preserves_adapter_flag':True,'trainable_tensors':len(names),
        'all_frozen_parameters_exact':True,'frozen_parameter_tensors':len(frozen),'raw_language_losses_exact':28,'motor_cases_exact':24,
        'protected_payload_tensors':len(protected),'actual_optimizer_steps':1280,'all_optimizer_states_cpu':True,
        'serialized_fresh_replies_exact':15,'training_rows_caches_exact':True,'shared_schedules_all_rows_covered':True,
        'final_full_vs_accumulated_loss':float(full.detach()),'final_accumulated_loss':float(accumulated),
        'all_trainable_gradient_parity':diffs,'candidate_sha256':sha256_file(path)}
(OUT/'checkpoint-verification.json').write_text(json.dumps(results,indent=2)+'\n')
print(results)
