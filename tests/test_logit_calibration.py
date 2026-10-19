import torch
import torch.nn.functional as F
from mochi.experiments.terrarium_logit_calibration import compressed_loss


def test_compressed_full_vocabulary_loss_and_correction_gradients_are_exact():
    torch.manual_seed(8)
    base=torch.randn(4,5,dtype=torch.float64);ids=torch.tensor([1,3]);targets=torch.tensor([0,1,1,0])
    correction=torch.randn(4,2,dtype=torch.float64,requires_grad=True);weights=torch.tensor([.1,.2,.3,.4],dtype=torch.float64)
    outside=base.clone();outside[:,ids]=-torch.inf
    a=compressed_loss(base[:,ids],torch.logsumexp(outside,dim=-1),correction,targets,weights,.001)
    full=base.index_add(-1,ids,correction)
    b=(weights*(F.cross_entropy(full,ids[targets],reduction='none')+.001*correction.square().mean(-1))).sum()
    torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    ga=torch.autograd.grad(a,correction,retain_graph=True)[0];gb=torch.autograd.grad(b,correction)[0]
    torch.testing.assert_close(ga,gb,atol=1e-12,rtol=1e-12)
