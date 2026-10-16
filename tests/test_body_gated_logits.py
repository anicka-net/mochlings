import torch
from mochi.experiments.terrarium_body_gated_logits import features


def test_independent_gates_preserve_both_drives_and_broadcast_over_tokens():
    z=torch.arange(1,7,dtype=torch.float32).reshape(2,1,3).expand(-1,4,-1)
    body=torch.tensor([[.1,.2,.9,.8],[.9,.8,.1,.2]])[:,None,:]
    # Stand-in learned physiological thresholds; no question labels or strings.
    weight=torch.tensor([2.,4.]);bias=torch.tensor([-1.,-2.])
    learned=features(z,body,'learned',weight,bias)
    assert learned.shape==(2,4,9)
    assert torch.equal(learned[0],torch.cat([z[0],-z[0],z[0]],-1))
    assert torch.equal(learned[1],torch.cat([z[1],z[1],-z[1]],-1))
    raw=features(z,body,'raw',weight,bias)
    torch.testing.assert_close(raw,torch.cat([z,z*(2*body[...,1,None]-1),z*(2*body[...,2,None]-1)],-1))
    other=body.clone();other[...,0]=.5;other[...,3]=.5
    assert torch.equal(learned,features(z,other,'learned',weight,bias))
    assert torch.equal(raw,features(z,other,'raw',weight,bias))
