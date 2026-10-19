from copy import deepcopy

import pytest
from mochi.experiments.terrarium_cold_wording_replay import cold_turn, familiar_questions


def test_wording_selection_and_cold_targets():
    rows = [{'kind': 'why', 'question': q} for q in ['z', 'a', 'z', 'a', 'b']]
    original = deepcopy(rows)
    assert familiar_questions(rows) == {'why': [('a', 2), ('z', 2)]}
    assert rows == original
    with pytest.raises(ValueError):
        familiar_questions(rows[:1])
    turn = {'kind': 'why', 'target': 'Because I am hungry.',
            'observation': {'body': [0.5]}, 'memories': [{'content': [1]}]}
    original = deepcopy(turn)
    cold = cold_turn(turn)
    assert cold == {**turn, 'target': 'Why what?'}
    cold['observation']['body'].append(7)
    cold['memories'][0]['content'].append(2)
    assert turn == original
    turn['kind'] = 'tried'
    turn['target'] = 'I pushed it.'
    assert cold_turn(turn) == turn
