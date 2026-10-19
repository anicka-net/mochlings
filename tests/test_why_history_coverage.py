from copy import deepcopy
import pytest
from mochi.experiments.terrarium_why_history_coverage import pair


class Tokenizer:
    def encode(self,text,**kwargs): return list(text.encode('ascii'))
    def decode(self,ids,**kwargs): return bytes(ids).decode('ascii')


def row():
    text='Caretaker: Sleepy?\nMochi: No.\nCaretaker: Why?\nMochi:'
    return {'question':'Why?','previous_question':'Sleepy?','text':text,'text_ids':list(text.encode()),
            'target':'I am not sleepy.','observation':{'fatigue':.2},'memories':[]}


def test_same_new_why_words_need_different_replies_only_when_history_available():
    source=row();saved=deepcopy(source)
    cold,warm=pair(source,'Explain that reply?',Tokenizer(),256)
    assert cold['question']==warm['question']=='Explain that reply?'
    assert cold['previous_question']=='' and warm['previous_question']=='Sleepy?'
    assert cold['history_tokens']==0 and warm['history_tokens']>0
    assert cold['target']=='Why what?' and warm['target']==source['target']
    assert cold['observation']==warm['observation']==source['observation']
    assert cold['memories']==warm['memories']==source['memories']
    assert cold['text']=='Caretaker: Explain that reply?\nMochi:'
    assert warm['text'].startswith(source['text'].split('Caretaker: Why?')[0])
    assert source==saved
    with pytest.raises(ValueError,match='preceding history'):
        pair(source,'Explain that reply?',Tokenizer(),50)
