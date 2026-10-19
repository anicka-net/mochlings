from copy import deepcopy
import pytest
from mochi.experiments.terrarium_action_history_coverage import pair


class Tokenizer:
    def encode(self,text,**kwargs):return list(text.encode('ascii'))
    def decode(self,ids,**kwargs):return bytes(ids).decode('ascii')


@pytest.mark.parametrize('kind,target',[('tried','Not yet.'),('happened','I do not know yet.'),('tried','I pushed it.'),('happened','It moved.')])
def test_removing_dialogue_preserves_experienced_action_evidence_and_answer(kind,target):
    prefix='Caretaker: What do you see?\nMochi: A triangle.\n'
    prompt='Caretaker: Have you tried it?\nMochi:'
    source={'kind':kind,'question':'Have you tried it?','previous_question':'What do you see?',
        'target':target,'text':prefix+prompt,'text_ids':list((prefix+prompt).encode()),'history_tokens':len(prefix),
        'observation':{'working_state':{'last_action':'push'}},'memories':[{'action':'push'}]}
    saved=deepcopy(source);cold,warm=pair(source,Tokenizer(),256)
    assert warm==source==saved
    assert cold['text']==prompt and cold['text_ids']==list(prompt.encode())
    assert cold['history_tokens']==0 and cold['previous_question']==''
    assert all(cold[k]==warm[k] for k in ['question','kind','target','observation','memories'])
    cold['memories'][0]['action']='eat'
    assert source==warm==saved
    source['history_tokens']+=1
    with pytest.raises(ValueError,match='intact warm history'):pair(source,Tokenizer(),256)
