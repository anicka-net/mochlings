import torch
from mochi.experiments.terrarium_semantic_retention import alignment_penalty


def test_alignment_penalty_has_targeted_gradient_and_exact_solution():
    features=torch.eye(3,dtype=torch.float64)
    targets=torch.tensor([[1.,2.,3.],[-1.,0.,2.]],dtype=torch.float64)
    weight=torch.zeros_like(targets,requires_grad=True)
    loss=alignment_penalty(weight,features,targets);loss.backward()
    assert torch.allclose(weight.grad,-2*targets/targets.numel())
    assert alignment_penalty(targets,features,targets)==0
    assert alignment_penalty(targets,features,targets.roll(1,dims=1))>0
