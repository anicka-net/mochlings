import pytest
import torch
from mochi.experiments.terrarium_joint_body import IndependentBodyHead,make_head,fold,joint


def test_independent_body_head_has_correct_axes_and_ignores_nuisance():
    head=IndependentBodyHead()
    with torch.no_grad():head.weight.fill_(1);head.bias.copy_(torch.tensor([-.35,-.85]))
    x=torch.tensor([[.2,.2,.7,.1],[.8,.5,.7,.9],[.2,.2,.9,.9],[.8,.5,.9,.1]])
    assert joint(head(x)>=0).tolist()==[0,1,2,3]  # Explicit oracle control only.
    varied=x.clone();varied[:,0]=1-x[:,0];varied[:,3]=1-x[:,3]
    assert torch.equal(head(x),head(varied))
    corrupted=x[:,[0,2,1,3]]
    assert not torch.equal(head(x)>=0,head(corrupted)>=0)


@pytest.mark.parametrize('family',['full','independent'])
def test_normalization_folds_into_cpu_float32_head(family,tmp_path):
    head=make_head(family)
    with torch.no_grad():
        head.weight.fill_(.75);head.bias.copy_(torch.tensor([-.3,.2],dtype=torch.float64))
    mean=torch.tensor([.4,.35,.85,.5],dtype=torch.float64);scale=torch.tensor([.2,.25,.3,.2],dtype=torch.float64)
    x=torch.tensor([[.1,.2,.7,.9],[.9,.8,.2,.1]],dtype=torch.float64)
    folded=fold(head,mean,scale,family)
    torch.testing.assert_close(folded(x.float()).double(),head((x-mean)/scale),atol=1e-6,rtol=1e-6)
    path=tmp_path/'body.pt';torch.save(folded.state_dict(),path)
    restored=make_head(family,torch.float32);restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    assert torch.equal(folded(x.float()),restored(x.float()))
    assert all(p.device.type=='cpu' and p.dtype==torch.float32 for p in folded.parameters())
