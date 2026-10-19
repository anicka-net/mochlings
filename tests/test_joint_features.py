from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
from mochi.experiments.terrarium_joint_body import IndependentBodyHead
from mochi.experiments.terrarium_joint_retention import install


def test_joint_slots_preserve_initial_function_and_existing_features():
    torch.manual_seed(29)
    old=lambda body:F.pad(body,(0,12))
    brain=SimpleNamespace(speech_readout=SimpleNamespace(use_care_body_categories=torch.tensor(True)),
        speech_body_conditioner=nn.Sequential(nn.Linear(4,16),nn.Tanh(),nn.Linear(16,3)),speech_body_features=old)
    body=torch.tensor([[.2,.2,.7,.1],[.8,.5,.7,.9],[.2,.2,.9,.9],[.8,.5,.9,.1]])
    before=brain.speech_body_conditioner[2](old(body)).detach()
    head=IndependentBodyHead()
    with torch.no_grad():head.weight.fill_(1);head.bias.copy_(torch.tensor([-.35,-.85]))
    install(brain,head);features=brain.speech_body_features(body)
    assert features.shape==(4,16)
    assert torch.equal(features[:,:7],old(body)[:,:7])
    assert features[:,7:11].argmax(-1).tolist()==[0,1,2,3]
    assert torch.equal(brain.speech_body_conditioner[2](features),before)
    assert all(not value.requires_grad for _,value in brain.speech_body_conditioner.named_buffers())
    brain.speech_body_conditioner[2](features).square().mean().backward()
    assert brain.speech_body_conditioner[2].weight.grad[:,7:11].count_nonzero()>0
