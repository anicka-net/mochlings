import torch
import pytest
from mochi.experiments.terrarium_speech_adapter import check_payload


def payload():
    return {'metadata':{}, 'motor':{'weight':torch.tensor([1.])},
            'speech_readout':{name:torch.tensor(True) for name in
                ['enabled','use_text_query','use_care_body_features','use_care_body_categories']},
            'speech_body_conditioner':{'0.weight':torch.tensor([1.]),'0.bias':torch.tensor([0.]),'2.weight':torch.tensor([2.])},
            'speech_attention_adapters':{'enabled':torch.tensor(False),'0.1.weight':torch.tensor([0.])}}


def test_adapter_change_allowed_but_motor_and_classifier_tampering_rejected(tmp_path):
    parent=tmp_path/'parent.pt'; child=tmp_path/'child.pt'
    torch.save(payload(),parent)
    edited=payload(); edited['speech_attention_adapters']['enabled'].fill_(True)
    edited['speech_attention_adapters']['0.1.weight'].fill_(2.)
    torch.save(edited,child)
    assert 'motor.weight' in check_payload(parent,child,'attention')
    with pytest.raises(AssertionError): check_payload(parent,child,'readout')
    for section,key in [('motor','weight'),('speech_body_conditioner','0.weight'),('speech_readout','use_text_query')]:
        corrupted={k:({n:t.clone() for n,t in v.items()} if isinstance(v,dict) else v) for k,v in edited.items()}
        corrupted[section][key].zero_()
        torch.save(corrupted,child)
        with pytest.raises(AssertionError): check_payload(parent,child,'attention')


def test_prepare_refuses_existing_evidence_before_loading_models(tmp_path,monkeypatch):
    import mochi.experiments.terrarium_speech_adapter as module
    monkeypatch.setattr(module,'ROOT',tmp_path)
    evidence=tmp_path/'development.json'
    evidence.write_text('preserve this')
    with pytest.raises(FileExistsError): module.prepare({})
    assert evidence.read_text()=='preserve this'
