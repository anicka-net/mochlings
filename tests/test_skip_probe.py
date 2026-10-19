from copy import deepcopy
import pytest
import torch
from torch import nn
from mochi.experiments.terrarium_skip_probe import skip_logits,validate_contexts


def test_skip_scales_only_direct_hidden_and_retains_output_bias():
    head=nn.Linear(2,2)
    with torch.no_grad():head.weight.copy_(torch.eye(2));head.bias.copy_(torch.tensor([.1,-.1]))
    h=torch.tensor([[3.,0.]]);delta=torch.tensor([[0.,2.]])
    assert skip_logits(head,h,delta,1.).argmax(-1).item()==0  # Known wrong answer.
    assert skip_logits(head,h,delta,0.).argmax(-1).item()==1  # Known rescue.
    torch.testing.assert_close(skip_logits(head,h,delta,1.),head(h+delta))
    torch.testing.assert_close(skip_logits(head,h,delta,0.),head(delta))
    for alpha in [1.,.75,.5,0.]:
        torch.testing.assert_close(skip_logits(head,torch.zeros_like(h),delta,alpha),head(delta))


def test_context_validation_rejects_corrupted_archive_fields():
    turns=[{'question':f'q{i}','target':f't{i}','kind':'state'} for i in range(5)]
    rows=[{'seed':9,'turn_index':i,'population':'fresh' if i<5 else 'warm',
        **(turns[i] if i<5 else {'question':'Hi!','target':'Hi!','kind':'greeting'}),
        'arms':{'full':{'current_question':turns[i]['question'] if i<5 else 'Hi!',
            'previous_question':turns[i-1]['question'] if i else ''}}} for i in range(6)]
    validate_contexts(rows,{9:{'turns':turns}})
    bad=deepcopy(rows);bad[2]['target']='wrong'
    with pytest.raises(AssertionError):validate_contexts(bad,{9:{'turns':turns}})
    bad=deepcopy(rows);bad[5]['arms']['full']['previous_question']='wrong'
    with pytest.raises(AssertionError):validate_contexts(bad,{9:{'turns':turns}})
