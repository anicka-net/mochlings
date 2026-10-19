import torch
from mochi.experiments.terrarium_semantic_auxiliary import semantic_loss


def test_training_semantic_loss_uses_current_words_and_learns_prototypes():
    torch.manual_seed(8)
    weight=torch.eye(4,8,dtype=torch.float64,requires_grad=True)
    features=torch.cat([torch.eye(4,dtype=torch.float64),torch.zeros(4,4,dtype=torch.float64)],-1)
    prototypes=(torch.eye(4,dtype=torch.float64)+torch.randn(4,4,dtype=torch.float64)*.05).requires_grad_()
    labels=torch.arange(4);right=semantic_loss(weight,features,prototypes,labels,.1)
    wrong=semantic_loss(weight,features,prototypes,labels.roll(1),.1)
    assert right<wrong
    right.backward();assert weight.grad[:,:4].count_nonzero()>0 and weight.grad[:,4:].count_nonzero()==0
    assert prototypes.grad.count_nonzero()>0
