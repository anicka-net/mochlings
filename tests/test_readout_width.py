from types import SimpleNamespace
import pytest
import torch
from torch import nn
from mochi.experiments.terrarium_readout_width import expand


def test_expansion_preserves_function_and_rng_with_learnable_new_output_columns():
    torch.manual_seed(18)
    b=SimpleNamespace(speech_readout=nn.Sequential(nn.Linear(3,2),nn.Tanh(),nn.Linear(2,3)),
        speech_readout_conditioner=nn.Linear(5,2,bias=False),speech_body_conditioner=nn.Sequential(nn.Linear(4,6),nn.Tanh(),nn.Linear(6,2)),
        speech_utterance_conditioner=nn.Linear(7,2,bias=False))
    x=torch.randn(9,3);body=torch.randn(9,4);f=torch.randn(9,5);u=torch.randn(9,7)
    def result():
        h=b.speech_readout[0](x)+b.speech_body_conditioner(body)+b.speech_readout_conditioner(f)+b.speech_utterance_conditioner(u)
        return b.speech_readout[2](torch.tanh(h))
    old=result().detach();rng=torch.random.get_rng_state();expand(b,4,21)
    assert torch.equal(rng,torch.random.get_rng_state())
    torch.testing.assert_close(result(),old)
    assert not b.speech_readout[2].weight[:,2:].detach().count_nonzero()
    result().square().mean().backward()
    assert b.speech_readout[2].weight.grad[:,2:].count_nonzero()>0
    with pytest.raises(ValueError,match='increase'):expand(b,4,21)
