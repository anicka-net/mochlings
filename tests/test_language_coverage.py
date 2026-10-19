from copy import deepcopy
from mochi.experiments.terrarium_language_coverage import rephrase


class Tokenizer:
    def encode(self,text,**kwargs):return list(text.encode('ascii'))
    def decode(self,ids,**kwargs):return bytes(ids).decode('ascii')


def row():
    text='Caretaker: Sleepy?\nMochi: No.\nCaretaker: Sleepy?\nMochi: No.\nCaretaker: Why?\nMochi:'
    return {'question':'Why?','previous_question':'Sleepy?','text':text,'text_ids':list(text.encode()),
            'target':'I am not sleepy.','observation':{'fatigue':.2},'memories':[]}


def test_previous_rephrase_changes_only_last_matching_question_and_preserves_truth():
    original=row();saved=deepcopy(original)
    result=rephrase(original,'Fatigued?',Tokenizer(),256,previous=True)
    assert result['text'].count('Caretaker: Sleepy?')==1
    assert 'Caretaker: Fatigued?\nMochi: No.\nCaretaker: Why?\nMochi:' in result['text']
    assert result['previous_question']=='Fatigued?' and result['question']=='Why?'
    assert all(result[k]==original[k] for k in ['target','observation','memories'])
    assert original==saved


def test_current_rephrase_preserves_previous_question_and_caps_visible_prefix():
    original=row();result=rephrase(original,'How come?',Tokenizer(),50)
    assert len(result['text_ids'])==50
    assert result['text'].endswith('Caretaker: How come?\nMochi:')
    assert result['question']=='How come?' and result['previous_question']=='Sleepy?'
    assert result['history_tokens']==50-len('Caretaker: How come?\nMochi:')
