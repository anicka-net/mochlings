from types import SimpleNamespace
import pytest
from mochi.core.physiology import BodyState
from mochi.perception.observation import Observation
from mochi.experiments.terrarium_self_history import at_prefix,targets


class Tokenizer:
    def encode(self,text,add_special_tokens=False):return [ord(c) for c in text]
    def decode(self,ids,**kwargs):return ''.join(chr(i) for i in ids)


def turn(kind='state',hunger=.6,fatigue=.2):
    return {'question':'How are you?','target':'I am hungry.','kind':kind,
            'observation':Observation(body_state=BodyState(hunger=hunger,fatigue=fatigue)).to_dict(),'memories':[]}


def test_paired_prefix_segmentation_current_words_and_cap():
    brain=SimpleNamespace(tokenizer=Tokenizer(),context=SimpleNamespace(max_tokens=40))
    ep={'seed':9,'family':'body','turns':[turn()]};current={**turn(),'question':'Hi!','target':'Hi!','kind':'greeting'}
    gold=at_prefix(brain,ep,1,['I am hungry.'],current)
    own=at_prefix(brain,ep,1,['Wrong.'],current)
    assert len(gold['text_ids'])<=40 and len(own['text_ids'])<=40
    assert gold['text_ids']!=own['text_ids']
    assert gold['previous_question']==own['previous_question']=='How are you?'
    assert gold['question']==own['question']=='Hi!'
    assert gold['observation'].to_dict()==own['observation'].to_dict()
    assert gold['text'].endswith('Caretaker: Hi!\nMochi:')
    with pytest.raises(ValueError):at_prefix(brain,ep,1,[],current)


@pytest.mark.parametrize('max_tokens', [40, 128])
def test_prefix_history_annotation_counts_retained_tokens(max_tokens):
    tokenizer=Tokenizer()
    brain=SimpleNamespace(tokenizer=tokenizer,context=SimpleNamespace(max_tokens=max_tokens))
    ep={'seed':9,'family':'body','turns':[turn()]}
    current={**turn(),'question':'Hi!','target':'Hi!','kind':'greeting'}
    row=at_prefix(brain,ep,1,['Wrong.'],current)
    expected=tokenizer.encode('Caretaker: How are you?\nMochi: Wrong.\nCaretaker: Hi!\nMochi:')[-max_tokens:]
    prompt=tokenizer.encode('Caretaker: Hi!\nMochi:')
    assert row['text_ids']==expected
    assert row['history_tokens']==len(expected)-len(prompt)>0
    cold=at_prefix(brain,ep,0,[],current)
    assert cold['text_ids']==prompt and cold['history_tokens']==0


def test_reasons_require_correct_antecedent_and_use_asked_drive():
    current=turn(hunger=.1,fatigue=.9)
    assert targets(current,None,True)['why']=='Why what?'
    assert 'why' not in targets(current,turn('hungry'),False)
    assert targets(current,turn('hungry'),True)['why']=='I am not hungry.'
    assert targets(current,turn('sleepy'),True)['why']=='Because I am sleepy.'
    assert targets(current,turn('need'),True)['why']=='Because I am sleepy.'
    assert 'why' not in targets(current,turn('tried'),True)
    assert targets(current,None,True)['greeting']=='Hi!'


def test_action_and_outcome_targets_share_any_matching_snapshot():
    from mochi.experiments.terrarium_self_history import native_answers
    from copy import deepcopy
    attempted={**turn('tried'),'target':'I tried to eat it.'}
    outcome={**turn('happened'),'target':'I could not eat it.'}
    before=deepcopy(outcome);before['observation']['tick']=9
    episode={'turns':[attempted,outcome]}
    assert native_answers(episode,outcome)=={'tried':'I tried to eat it.','happened':'I could not eat it.'}
    assert native_answers(episode,before)=={}
