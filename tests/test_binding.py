import torch
from mochi.experiments.terrarium_binding_retention import bound_condition


def test_zero_binding_exact_and_differentiable():
    torch.manual_seed(42)
    world=torch.randn(7,64,requires_grad=True);words=torch.randn(7,64,requires_grad=True)
    gate=torch.zeros(64,requires_grad=True)
    assert torch.equal(bound_condition(world,words,gate),world+words)
    bound_condition(world,words,gate).square().mean().backward()
    assert gate.grad.count_nonzero()==64
    assert torch.isfinite(world.grad).all() and torch.isfinite(words.grad).all()
    with torch.no_grad():gate.fill_(.2)
    assert not torch.equal(bound_condition(world,words,gate),world+words)
