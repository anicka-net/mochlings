from mochi.experiments.terrarium_word_hygiene import usable


def test_excludes_bad_supervision_in_current_previous_and_retained_history():
    excluded = ['How hungry are you feeling today?']
    row = {'question': 'Hi!', 'previous_question': 'Hello!', 'text': 'Caretaker: Hello!\nMochi: Hi!'}
    assert usable(row, excluded)
    for key in row:
        assert not usable({**row, key: 'Prefix HOW HUNGRY ARE YOU FEELING TODAY? suffix'}, excluded)
    assert usable({**row, 'question': 'Are you hungry today?'}, excluded)
