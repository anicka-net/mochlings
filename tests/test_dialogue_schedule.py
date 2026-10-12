import copy
import random
import pytest
from mochi.experiments.dialogue_schedule import balanced_schedule

def test_invalid_inputs():
    valid = {"a": [0, 1], "b": [2, 3]}
    with pytest.raises(ValueError):
        balanced_schedule({}, 2, 2, 42)
    with pytest.raises(ValueError):
        balanced_schedule({"a": []}, 2, 2, 42)
    with pytest.raises(ValueError):
        balanced_schedule(valid, 0, 2, 42)
    with pytest.raises(ValueError):
        balanced_schedule(valid, -1, 2, 42)
    with pytest.raises(ValueError):
        balanced_schedule(valid, 2, 0, 42)
    with pytest.raises(ValueError):
        balanced_schedule(valid, 2, -3, 42)
    with pytest.raises(ValueError):
        balanced_schedule({"a": [-1, 0]}, 2, 2, 42)
    with pytest.raises(ValueError):
        balanced_schedule({"a": [1.5, 2]}, 2, 2, 42)
    with pytest.raises(ValueError):
        balanced_schedule({"a": [True, 2]}, 2, 2, 42)
    with pytest.raises(ValueError):
        balanced_schedule({"a": [1, 1]}, 2, 2, 42)
    with pytest.raises(ValueError):
        balanced_schedule({"a": [1, 2], "b": [2, 3]}, 2, 2, 42)

def test_deterministic_and_no_global_random_side_effects():
    groups = {"x": [10, 11], "y": [20, 21, 22]}
    random.seed(12345)
    state_before = random.getstate()

    out1 = balanced_schedule(groups, steps=5, batch_size=4, seed=99)
    state_after_first = random.getstate()
    out2 = balanced_schedule(groups, steps=5, batch_size=4, seed=99)
    state_after_second = random.getstate()

    assert out1 == out2
    assert state_before == state_after_first == state_after_second

def test_group_balance():
    groups = {"g1": [1, 2], "g2": [3, 4], "g3": [5, 6]}
    idx_to_group = {idx: g for g, items in groups.items() for idx in items}
    steps, batch_size = 10, 7
    batches = balanced_schedule(groups, steps=steps, batch_size=batch_size, seed=7)

    assert len(batches) == steps
    for batch in batches:
        assert len(batch) == batch_size
        counts = {g: 0 for g in groups}
        for idx in batch:
            counts[idx_to_group[idx]] += 1
        diff = max(counts.values()) - min(counts.values())
        assert diff <= 1

def test_no_mutation():
    groups = {"a": [10, 20], "b": [30, 40]}
    backup = copy.deepcopy(groups)
    _ = balanced_schedule(groups, steps=3, batch_size=2, seed=123)
    assert groups == backup
