import torch
import torch.nn.functional as F
from unittest.mock import patch
from mochi.experiments.terrarium_semantic_mix import paired_cache_loss


def test_mixed_ce_bypasses_original_view_retention_capture():
    class Brain(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.eye(2))
        def speech_logits(self,h,f,u):return h+F.linear(u,self.weight)
    brain=Brain();cache={'hidden':torch.zeros(2,2),'sensory':torch.zeros(2,1),
        'utterances':torch.eye(2),'mixed_utterances':-torch.eye(2),'labels':torch.tensor([0,1])}
    original=brain.speech_logits
    def old(b,c,p):return F.cross_entropy(b.speech_logits(c['hidden'][p],c['sensory'][p],c['utterances'][p]),c['labels'][p])
    with patch.object(brain,'speech_logits',wraps=original) as capture:
        value=paired_cache_loss(old,brain,cache,torch.arange(2));assert capture.call_count==1
    expected=.5*(F.cross_entropy(torch.eye(2),cache['labels'])+F.cross_entropy(-torch.eye(2),cache['labels']))
    torch.testing.assert_close(value,expected);value.backward();assert brain.weight.grad.abs().sum()>0
