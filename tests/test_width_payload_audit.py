from copy import deepcopy
import pytest
import torch
from mochi.experiments.terrarium_width_recovery import check_expanded_payload


def test_declared_count_delta_preserves_existing_payload_checks(tmp_path):
    native={'bridge_parameter_count':10,'metadata':{},'frozen':{'weight':torch.tensor([3.])},
        'speech_readout':{k:torch.tensor(False) for k in ['enabled','use_text_query','use_care_body_features','use_care_body_categories']},
        'speech_body_conditioner':{'0.weight':torch.ones(2,4),'0.bias':torch.zeros(2)},
        'speech_readout_conditioner':{},'speech_utterance_conditioner':{},'speech_attention_adapters':{'enabled':torch.tensor(False)}}
    initial=deepcopy(native);initial['bridge_parameter_count']=13;candidate=deepcopy(initial)
    paths=[tmp_path/f'{k}.pt' for k in ['native','initial','candidate']]
    def save():
        for path,value in zip(paths,[native,initial,candidate]):torch.save(value,path)
    save();assert len(check_expanded_payload(*paths,3))==8
    candidate['bridge_parameter_count']=14;save()
    with pytest.raises(AssertionError,match='Endpoint parameter count'):check_expanded_payload(*paths,3)
    candidate['bridge_parameter_count']=13;candidate['frozen']['weight']+=1;save()
    with pytest.raises(AssertionError):check_expanded_payload(*paths,3)
    candidate=deepcopy(initial);initial['frozen']['weight']+=1;save()
    with pytest.raises(AssertionError):check_expanded_payload(*paths,3)
