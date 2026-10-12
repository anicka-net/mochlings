"""Saved-checkpoint replay and a post-training speech-path isolation control."""
import json
from pathlib import Path
import torch
from mochi.experiments.terrarium_dialogue import evaluate, flatten
from mochi.experiments.terrarium_speech_query import hidden_targets
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession
from mochi.checkpoints import sha256_file

ROOT=Path('runs/speech-adapter-20261012')
OUT=Path(__file__).parent
plan=json.loads(Path('research/tasks/speech-adapter-plan-20261012.json').read_text())
episodes=json.loads((ROOT/'development.json').read_text())[:3]
torch.set_num_threads(2)
receipt={}
for arm in ['readout','attention']:
    checkpoint=ROOT/arm/'candidate.pt'
    brain=TerrariumSession(checkpoint_path=checkpoint,habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    assert bool(brain.speech_attention_adapters.enabled)==(arm=='attention')
    assert sha256_file(checkpoint)==json.loads((ROOT/arm/'training.json').read_text())['candidate_sha256']
    restored=evaluate(brain,episodes)
    expected=json.loads((ROOT/arm/'fresh-transcripts.json').read_text())[:3]
    assert [t['generated'] for e in restored for t in e['turns']]==[t['generated'] for e in expected for t in e['turns']]
    receipt[arm]={'serialized_replay_turns':15,'exact_generated_replay':True,'checkpoint_sha256':sha256_file(checkpoint)}
    if arm=='attention':
        samples=flatten(brain,episodes)[:3]
        sample=samples[0]
        ids=torch.tensor([sample['text_ids']])
        batch=brain.encoder.encode([sample['observation']])
        with torch.no_grad():
            on,_=hidden_targets(brain,samples)
            raw_on=brain.model(ids).logits
            motor_on=brain.forward_prefix_and_text(batch,ids,torch.ones_like(ids))[:2]
            brain.speech_attention_adapters.enabled.fill_(False)
            try:
                off,_=hidden_targets(brain,samples)
                raw_off=brain.model(ids).logits
                motor_off=brain.forward_prefix_and_text(batch,ids,torch.ones_like(ids))[:2]
            finally:
                brain.speech_attention_adapters.enabled.fill_(True)
        assert not torch.equal(on,off),'Trained adapters must have an actual speech-path effect'
        assert torch.equal(raw_on,raw_off)
        assert all(torch.equal(a,b) for a,b in zip(motor_on,motor_off))
        assert all(not layer.attn.c_attn._forward_hooks for layer in brain.model.base_model.h[-2:])
        receipt[arm].update(trained_adapter_speech_effect=True,max_hidden_difference=float((on-off).abs().max()),
                            raw_logits_exact_when_toggling=True,motor_logits_exact_when_toggling=True,hooks_removed=True)
(OUT/'checkpoint-verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(receipt)
