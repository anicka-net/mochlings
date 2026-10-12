from copy import deepcopy
import torch
import pytest
from mochi.experiments.terrarium_history_path import previous_features,replay_condition
from mochi.core.physiology import BodyState
from mochi.perception.observation import Observation
from tests.test_terrarium_dialogue_audit import FakeBrain


class FeatureBrain(FakeBrain):
    def speech_utterance_features(self,samples):
        sample=samples[0]
        return torch.tensor([[float(len(sample['question'])),1.,float(len(sample['previous_question'])),2.]])

    def generate_grounded_speech(self,observation,**kwargs):
        self.feature=self.speech_utterance_features([{'question':kwargs['current_question'],'previous_question':kwargs['previous_question']}])
        return super().generate_grounded_speech(observation,**kwargs)


def episode():
    return {'seed':7,'turns':[{'question':'Earlier question?','target':'Gold prior.','observation':Observation(body_state=BodyState(hunger=.2)).to_dict(),'memories':[]},
                            {'question':'Hi!','target':'Hello!','observation':Observation(body_state=BodyState(hunger=.5)).to_dict(),'memories':[]}]}


def test_factor_controls_keep_current_words_and_separate_history():
    brain=FeatureBrain();ep=episode();before=deepcopy(ep)
    generated=replay_condition(brain,ep,1,['Wrong prior.'],'generated','keep')
    zero=replay_condition(brain,ep,1,['Wrong prior.'],'generated','zero')
    assert generated['input_token_ids']==zero['input_token_ids']
    assert generated['current_feature_sha256']==zero['current_feature_sha256']
    assert zero['previous_feature_zero']
    gold=replay_condition(brain,ep,1,['Wrong prior.'],'gold','keep')
    empty=replay_condition(brain,ep,1,['Wrong prior.'],'none','keep')
    assert generated['input_token_ids']!=gold['input_token_ids']!=empty['input_token_ids']
    assert generated['previous_feature_sha256']==gold['previous_feature_sha256']==empty['previous_feature_sha256']
    assert empty['current_question']=='Hi!' and empty['feature_previous_question']=='Earlier question?'
    assert ep==before and brain.memory_bank=='bank_active'


def test_mask_preserves_input_and_rejects_invalid_modes():
    vector=torch.tensor([[1.,2.,3.,4.]])
    out=previous_features(vector,'zero')
    assert torch.equal(out,torch.tensor([[1.,2.,0.,0.]])) and vector[0,2]==3.
    with pytest.raises(ValueError): previous_features(vector,'other')
    with pytest.raises(ValueError): previous_features(torch.ones(1,3),'keep')


def test_replay_rejects_bad_prefix_before_intervening():
    brain=FeatureBrain()
    with pytest.raises(ValueError): replay_condition(brain,episode(),1,[],'gold','keep')
    with pytest.raises(ValueError): replay_condition(brain,episode(),1,['x'],'other','keep')


def test_tampered_input_hash_rejected(tmp_path):
    from pathlib import Path
    import mochi.experiments.terrarium_history_path as module
    from mochi.checkpoints import sha256_file
    fixture=tmp_path/'fixture.json';fixture.write_text('original')
    plan={'input_sha256':{str(fixture):sha256_file(fixture)},'source_sha256':sha256_file(Path(module.__file__))}
    module.checked_hashes(plan)
    fixture.write_text('tampered')
    with pytest.raises(AssertionError): module.checked_hashes(plan)
