import torch
from torch import nn
from mochi.experiments.terrarium_skip_gating import skip_adjustment


def test_zero_skip_adjustment_preserves_native_and_gate_receives_gradients():
    torch.manual_seed(29);hidden=torch.randn(3,5,512);condition=torch.randn(3,64)
    gate=nn.Linear(64,512)
    with torch.no_grad():gate.weight.zero_();gate.bias.zero_()
    delta=torch.randn_like(hidden);adjustment=skip_adjustment(hidden,condition,gate)
    assert adjustment.shape==hidden.shape and adjustment.count_nonzero()==0
    assert torch.equal(hidden+delta+adjustment,hidden+delta)
    (hidden+delta+adjustment).square().mean().backward()
    assert gate.weight.grad.count_nonzero()>0 and gate.bias.grad.count_nonzero()>0
    with torch.no_grad():gate.bias.fill_(.25)
    torch.testing.assert_close(skip_adjustment(hidden,condition,gate),hidden*torch.tanh(torch.tensor(.25)))
