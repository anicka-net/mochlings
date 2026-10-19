import torch
from mochi.experiments.terrarium_conditioning_projection import solve_delta


def test_constrained_ridge_preserves_protected_directions_and_learns_novel():
    torch.manual_seed(17);x=torch.randn(30,6,dtype=torch.float64);protected=torch.eye(6,dtype=torch.float64)[:2]
    desired=torch.randn(3,6,dtype=torch.float64);desired[:,:2]=0
    target=x@desired.T;delta,rank=solve_delta(x,target,protected,.01)
    assert rank==2 and float((delta@protected.T).abs().max())<1e-12
    assert float((x@delta.T-target).square().mean())<float(target.square().mean())*.001
