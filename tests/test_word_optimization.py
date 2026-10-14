from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from mochi.experiments.terrarium_word_optimization import restore_optimizer
from mochi.experiments import terrarium_word_optimization as experiment
from mochi.experiments.terrarium_speech_adapter import frozen_digest


def test_restored_adamw_reproduces_next_update_and_rejects_wrong_step():
    original = torch.nn.Parameter(torch.tensor([.2, -.4]))
    old = torch.optim.AdamW([original], lr=.0001)
    original.grad = torch.tensor([.3, -.2]); old.step()
    state = deepcopy(old.state_dict()); clone = torch.nn.Parameter(original.detach().clone())
    resumed = torch.optim.AdamW([clone], lr=.0001)
    with pytest.raises(AssertionError): restore_optimizer(resumed, state, 2, .0001)
    restore_optimizer(resumed, state, 1, .0001)
    original.grad = torch.tensor([-.1, .4]); clone.grad = original.grad.clone()
    old.step(); resumed.step()
    assert torch.equal(original, clone)
    assert int(next(iter(resumed.state.values()))['step']) == 2


def test_continuation_loader_sets_flags_before_frozen_snapshot(tmp_path):
    brain = torch.nn.Module()
    brain.speech_utterance_conditioner = torch.nn.Linear(2, 1, bias=False)
    brain.other = torch.nn.Linear(2, 1)
    brain.speech_attention_adapters = torch.nn.Module()
    brain.speech_attention_adapters.register_buffer('enabled', torch.tensor(False))
    checkpoint = tmp_path/'candidate.pt'
    torch.save({'speech_utterance_conditioner': brain.speech_utterance_conditioner.state_dict()}, checkpoint)
    plan = {'starting_candidate': str(checkpoint), 'rates': {'speech_utterance_conditioner': .0001}}
    with patch.object(experiment.retention, 'TerrariumSession', return_value=SimpleNamespace(brain=brain)):
        loaded = experiment.load_continuation(plan)
    assert all(not module.training for module in loaded.modules())
    assert [n for n,p in loaded.named_parameters() if p.requires_grad] == ['speech_utterance_conditioner.weight']
    before = frozen_digest(loaded)
    experiment.retention.word_configure(loaded, 'readout', plan['rates'])
    assert frozen_digest(loaded) == before
