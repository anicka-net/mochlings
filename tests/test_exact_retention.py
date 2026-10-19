import torch
from mochi.experiments.terrarium_exact_retention import exact_penalty


def test_gold_logit_may_drop_safely_but_actual_outside_rival_is_protected():
    bank=torch.tensor([[4.,0.],[4.,0.]],dtype=torch.float64)
    correction=torch.tensor([[-1.,0.],[-1.,0.]],dtype=torch.float64,requires_grad=True)
    labels=torch.tensor([0,0]);mask=torch.tensor([True,True])
    # Both gold corrections decreased. The first still clears every rival;
    # the second falls below a real frozen outside token.
    value=exact_penalty(bank,correction,labels,mask,torch.tensor([1.,3.5]),.02)
    torch.testing.assert_close(value,torch.tensor(.52**2,dtype=torch.float64))
    value.backward();assert not correction.grad[0].any() and correction.grad[1,0]<0
