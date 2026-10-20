from types import SimpleNamespace

import torch
from torch import nn
from mochi.experiments.terrarium_readout_retention import residual,residual_mse

# Batched and single-row GEMM can use different FP32 reduction orders.
# Assert the same numerical result across CPU microarchitectures, including CI.
def test_residual_matches_native_algebra_and_ignores_padding():
    torch.manual_seed(9)
    body=nn.Sequential(nn.Linear(4,6),nn.Tanh(),nn.Linear(6,3))
    modules=SimpleNamespace(speech_readout=nn.Sequential(nn.Linear(5,3),nn.Tanh(),nn.Linear(3,5)),speech_readout_conditioner=nn.Linear(7,3,bias=False),speech_body_conditioner=body,speech_utterance_conditioner=nn.Linear(8,3,bias=False))
    brain=SimpleNamespace(speech_body_features=lambda x:body[1](body[0](x)))
    hidden=torch.randn(2,4,5);features=torch.randn(2,7);words=torch.randn(2,8)
    condition=modules.speech_readout_conditioner(features)+body[2](brain.speech_body_features(features[:,:4]))+modules.speech_utterance_conditioner(words)
    expected=modules.speech_readout[2](modules.speech_readout[1](modules.speech_readout[0](hidden)+condition[:,None,:]))
    actual=residual(brain,modules,hidden,features,words)
    assert torch.equal(actual,expected)
    torch.testing.assert_close(
        residual(brain, modules, hidden[:, 0], features, words),
        expected[:, 0], rtol=1e-5, atol=1e-6,
    )
    mask=torch.tensor([[True,True,False,False],[True,False,False,False]])
    changed=actual.detach().clone();changed[~mask]+=100
    assert residual_mse(actual,changed,mask)==0
    assert residual_mse(actual,changed)>0
