from copy import deepcopy
from unittest.mock import patch

from mochi.experiments.terrarium_word_coverage import broaden


def test_wording_coverage_preserves_grounding_and_gold_reply_history():
    body = {'energy': .7, 'hunger': .6, 'fatigue': .1, 'curiosity': .5}
    turn = {'kind': 'hungry', 'question': 'Are you hungry?', 'target': 'I am hungry.',
            'observation': {'body_state': body}, 'memories': []}
    episode = {'seed': 50000, 'turns': [deepcopy(turn) for _ in range(5)]}
    before = deepcopy(episode)
    transcript = {'seed': 50000, 'turns': [{'generated': 'I am hungry.'} for _ in range(5)]}
    phrases = {key: [f'Novel {key} question?'] for key in
               ['greeting', 'thanks', 'state', 'hungry', 'sleepy', 'need', 'why']}
    def capture(brain, source, index, replies, current):
        return {**current, 'prefix_questions': [t['question'] for t in source['turns'][:index]],
                'prefix_replies': replies, 'index': index}
    with patch('mochi.experiments.terrarium_word_coverage.history.at_prefix', capture):
        rows, _ = broaden(None, [episode], [transcript], phrases, 2)
    assert episode == before
    assert all(row['observation'] == turn['observation'] and row['memories'] == [] for row in rows)
    assert all(row['prefix_replies'] == ['I am hungry.']*row['index'] for row in rows)
    assert any(row['prefix_questions'] == ['Novel hungry question?']*row['index'] for row in rows if row['index'])
    assert any(row['prefix_questions'] == ['Are you hungry?']*row['index'] for row in rows if row['index'])
    assert any(row['question'] == 'Hi!' and row['index'] == 5 and row['target'] == 'Hi!' for row in rows)
    assert all(row['target'] == 'Why what?' for row in rows if row['kind'] == 'why' and row['index'] == 0)
