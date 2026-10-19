import torch
from mochi.experiments.terrarium_decision_retention import decision_penalty


def test_decision_penalty_protects_outsiders_and_bank_rivals_but_ignores_old_errors():
    # Row 0 retains its bank argmax but drops the gold correction toward a frozen
    # outsider. Row 1 keeps the gold correction but lets a bank rival overtake it.
    # Row 2 was already wrong and must not contribute to decision protection.
    bank=torch.tensor([[3.,0.],[0.,0.],[0.,100.]],dtype=torch.float64)
    correction=torch.tensor([[-1.,0.],[0.,1.],[0.,0.]],dtype=torch.float64,requires_grad=True)
    labels=torch.tensor([0,0,0]);protected=torch.tensor([True,True,False])
    value=decision_penalty(bank,correction,labels,protected,torch.zeros(2),.02)
    torch.testing.assert_close(value,torch.tensor(1.+1.02**2,dtype=torch.float64))
    value.backward()
    assert correction.grad[0,0]<0 and correction.grad[1,0]<0 and correction.grad[1,1]>0
    assert not correction.grad[2].any()
    safe=torch.tensor([[0.,0.],[1.,0.],[0.,0.]],dtype=torch.float64)
    assert decision_penalty(bank,safe,labels,protected,torch.zeros(2),.02)==0
