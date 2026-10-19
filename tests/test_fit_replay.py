import torch
from mochi.experiments.terrarium_fit_replay import classify


def test_complete_fit_requires_every_gold_token_including_eos():
    labels=torch.tensor([11,12,0,21,0,31,0])
    predictions=torch.tensor([11,12,99,21,0,99,0])
    positions=[torch.arange(0,3),torch.arange(3,5),torch.arange(5,7)]
    assert classify(predictions,labels,positions)==[False,True,False]
