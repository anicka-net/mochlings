from copy import deepcopy

import pytest
from mochi.experiments.terrarium_description_specificity import description_cases, specific_questions


def test_specific_selection_uses_source_counts_and_lexical_ties():
    rows = [{'kind': 'see', 'question': q} for q in [
        'What is here?', 'What is here?', 'What is here?',
        'shape and color z', 'colour and shape a', 'shape and color z',
        'colour and shape a', 'only color', 'shape only']]
    rows += [{'kind': 'state', 'question': 'shape and color z'}] * 10
    before = deepcopy(rows)
    assert specific_questions(rows) == [('colour and shape a', 2), ('shape and color z', 2)]
    assert rows == before
    with pytest.raises(ValueError):
        specific_questions(rows[:3])


def test_description_cohort_keeps_original_flat_indices_and_copies_inputs():
    fixture = [{'turns': [{'kind': k, 'observation': {'x': [1]}} for k in
                         ['greeting', 'state', 'see', 'why', 'thanks']]} for _ in range(2)]
    cases = description_cases(fixture)
    assert [i for i, _, _ in cases] == [2, 7]
    cases[0][2]['observation']['x'].append(7)
    assert fixture[0]['turns'][2]['observation'] == {'x': [1]}
