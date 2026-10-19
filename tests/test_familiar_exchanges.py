from copy import deepcopy
from mochi.experiments.terrarium_familiar_exchanges import questions


def test_familiar_questions_preserve_evidence_answers_and_input_fixture():
    fixture = [{'turns':[{'kind':'see','question':'original','target':'A red circle.',
                          'observation':{'x':[1]},'memories':[]}]}]
    before = deepcopy(fixture)
    choices = {'see':[['first',22],['second',7]]}
    assert questions(fixture,choices,'original') == fixture
    changed = questions(fixture,choices,'familiar2')
    assert changed[0]['turns'][0] == {**fixture[0]['turns'][0],'question':'second'}
    changed[0]['turns'][0]['observation']['x'].append(2)
    assert fixture == before
