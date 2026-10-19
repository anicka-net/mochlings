import torch
import pytest
from mochi.experiments.terrarium_history_positions import alter_prefix


def test_mask_preserves_positions_and_late_condition_only_shifts_text():
    full=torch.zeros(1,8,2);mask=torch.ones(1,8,dtype=torch.long);pos=torch.arange(8).reshape(1,-1)
    _,masked,unchanged=alter_prefix(full,mask,pos,5,2,3,'mask_history')
    assert torch.equal(masked,torch.tensor([[1,1,1,0,0,0,1,1]]))
    assert torch.equal(pos,unchanged) and mask.sum()==8
    short=torch.zeros(1,5,2);short_mask=torch.ones(1,5,dtype=torch.long);short_pos=torch.arange(5).reshape(1,-1)
    _,same,late=alter_prefix(short,short_mask,short_pos,2,2,3,'none_late')
    assert torch.equal(late,torch.tensor([[0,1,2,6,7]]))
    assert torch.equal(same,short_mask) and short_pos[0,-1]==4
    for arm,text,current,history in [('other',5,2,3),('mask_history',5,2,4),('none_early',5,2,3)]:
        with pytest.raises(ValueError):alter_prefix(full,mask,pos,text,current,history,arm)
