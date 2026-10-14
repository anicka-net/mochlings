import torch
from mochi.experiments.terrarium_soft_retention import penalty


def test_penalty_preserves_parent_and_has_exact_gradient():
    initial=torch.tensor([[1.,2.,3.],[4.,5.,6.]],dtype=torch.float64)
    features=torch.tensor([[1.,0.,2.],[0.,1.,0.]],dtype=torch.float64)
    weight=initial.clone().requires_grad_()
    loss=penalty(weight,initial,features);loss.backward()
    assert loss.item()==0 and torch.equal(weight.grad,torch.zeros_like(weight))
    with torch.no_grad(): weight.add_(torch.tensor([[.1,.2,.3],[-.2,.1,.4]]))
    weight.grad=None
    delta=(weight.detach()-initial)@features.T
    value=penalty(weight,initial,features);value.backward()
    assert value>0
    assert torch.allclose(weight.grad,2*delta@features/delta.numel())
    assert not initial.requires_grad and not features.requires_grad
