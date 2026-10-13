import torch
from mochi.experiments.terrarium_word_retention import project_change


def test_projection_preserves_known_conditions_and_keeps_free_change():
    torch.manual_seed(7);initial=torch.randn(3,8)
    basis=torch.linalg.qr(torch.randn(8,3,dtype=torch.float64)).Q
    weight=torch.nn.Parameter(initial+torch.randn_like(initial))
    before=weight.detach().double()-initial.double()
    project_change(weight,initial,basis)
    delta=weight.detach().double()-initial.double()
    assert (delta@basis).abs().max()<1e-6
    assert delta.norm()>0
    assert torch.allclose(delta,before-(before@basis)@basis.T,atol=1e-6)
    project_change(weight,initial,torch.eye(8,dtype=torch.float64))
    assert torch.allclose(weight,initial,atol=1e-6)
