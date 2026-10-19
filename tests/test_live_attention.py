"""Changing the student hidden state must be visible to teacher retention."""
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from mochi.experiments import terrarium_live_attention_preflight as module


def test_retention_penalizes_changed_hidden_even_when_residual_stays_zero():
    hidden = torch.tensor([[[2., 0.]]], requires_grad=True)
    labels = torch.tensor([[0]])
    cache = {'hidden': torch.zeros(1, 2), 'labels': labels.flatten(),
             'sensory': torch.zeros(1, 1), 'utterances': torch.zeros(1, 1)}
    brain = SimpleNamespace(speech_logits=lambda h, f, u: h * 0)
    with patch.object(module, 'hidden_targets', return_value=(hidden, labels)), \
         patch.object(module.readout, 'residual', side_effect=lambda b, m, h, f, u: h * 0):
        value = module.objective(brain, [{}], cache, object())
    assert float(value.detach()) == pytest.approx(float(torch.log(torch.tensor(2.))) + 2.)
    value.backward()
    assert torch.equal(hidden.grad, torch.tensor([[[2., 0.]]]))
