import pytest
import torch
from mochi.experiments.terrarium_question_budget import same_state


def test_midpoint_state_control_detects_tampering_and_shape_change():
    torch.manual_seed(7)
    actual=torch.nn.Linear(3,2)
    expected=torch.nn.Linear(3,2);expected.load_state_dict(actual.state_dict())
    receipt=same_state(actual,expected)
    assert receipt['all_model_tensors_exact'] and receipt['tensor_count']==2
    assert same_state(actual,expected)==receipt
    with torch.no_grad():expected.weight[0,0]+=1e-4
    with pytest.raises(AssertionError,match='Midpoint mismatch: weight'):
        same_state(actual,expected)
    with pytest.raises(AssertionError):same_state(actual,torch.nn.Linear(3,1))
