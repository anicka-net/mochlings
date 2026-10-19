import torch
from mochi.experiments.terrarium_nonlinear_words import NonlinearWords


def test_word_residual_starts_exact_and_gets_gradients_before_first_layer():
    torch.manual_seed(17);linear=torch.nn.Linear(1024,64,bias=False);module=NonlinearWords(linear)
    words=torch.randn(4,1024)
    assert torch.equal(linear(words),module(words))
    module(words).square().mean().backward()
    assert module.mlp[2].weight.grad.count_nonzero()>0
    assert module.mlp[0].weight.grad.count_nonzero()==0
    assert module.weight.grad.count_nonzero()>0
    with torch.no_grad():module.mlp[2].weight.add_(.01)
    module.zero_grad();module(words).square().mean().backward()
    assert module.mlp[0].weight.grad.count_nonzero()>0
