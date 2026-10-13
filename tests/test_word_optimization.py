from copy import deepcopy
import pytest
import torch
from mochi.experiments.terrarium_word_optimization import restore_optimizer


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
