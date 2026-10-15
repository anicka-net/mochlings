import torch
from mochi.experiments.terrarium_sentence_probe import ridge


def test_ridge_probe_keeps_training_labels_and_bias_explicit():
    train=torch.tensor([[1.,0.],[.9,.1],[0.,1.],[.1,.9]])
    test=torch.tensor([[.7,.3],[.3,.7]])
    labels=torch.tensor([0,0,1,1])
    pred,weight=ridge(train,labels,test,2,.01)
    swapped,_=ridge(train,1-labels,test,2,.01)
    assert pred.tolist()==[0,1] and swapped.tolist()==[1,0]
    assert weight.shape==(3,2) and torch.isfinite(weight).all()
