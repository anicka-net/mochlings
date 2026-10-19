"""Affine optimizer coordinates agree with an independently parameterized layer."""
import torch
from mochi.experiments.terrarium_body_coordinates import coordinates,folded,coordinate_gradients


def test_affine_gradients_and_adamw_update_match_direct_autograd():
    torch.manual_seed(13)
    w=torch.randn(3,4,dtype=torch.float64,requires_grad=True);b=torch.randn(3,dtype=torch.float64,requires_grad=True)
    mean=torch.tensor([.4,.35,.85,.5],dtype=torch.float64);scale=torch.tensor([.02,.03,.04,.05],dtype=torch.float64)
    x=torch.randn(7,4,dtype=torch.float64);target=torch.randn(7,3,dtype=torch.float64)
    a,c=[p.detach().requires_grad_() for p in coordinates(w,b,mean,scale)]
    native=x@w.T+b;normalized=((x-mean)/scale)@a.T+c
    torch.testing.assert_close(native,normalized)
    (native-target).square().mean().backward();(normalized-target).square().mean().backward()
    ga,gc=coordinate_gradients(w.grad,b.grad,mean,scale)
    torch.testing.assert_close(ga,a.grad);torch.testing.assert_close(gc,c.grad)
    aw,cb=[p.detach().requires_grad_() for p in coordinates(w,b,mean,scale)]
    aw.grad=ga.clone();cb.grad=gc.clone()
    left=torch.optim.AdamW([aw,cb],lr=.0003,weight_decay=.01)
    right=torch.optim.AdamW([a,c],lr=.0003,weight_decay=.01)
    torch.nn.utils.clip_grad_norm_([aw,cb],1.);torch.nn.utils.clip_grad_norm_([a,c],1.)
    left.step();right.step()
    wf,bf=folded(aw,cb,mean,scale)
    torch.testing.assert_close(x@wf.T+bf,((x-mean)/scale)@a.T+c)
    rw,rb=folded(*coordinates(w,b,mean,scale),mean,scale)
    torch.testing.assert_close(rw,w);torch.testing.assert_close(rb,b)
