import copy
import pytest
from mochi.experiments.input_audit import audit_inputs


def test_empty_list():
    assert audit_inputs([]) == {
        "rows": 0,
        "unique_inputs": 0,
        "same_target_duplicates": 0,
    }


def test_duplicate_counts():
    data = [
        {"input": [1, 2], "target": "label_a"},
        {"input": [1, 2], "target": "label_a"},
        {"input": [3, 4], "target": "label_b"},
        {"input": [1, 2], "target": "label_a"},
    ]
    assert audit_inputs(data) == {
        "rows": 4,
        "unique_inputs": 2,
        "same_target_duplicates": 2,
    }


def test_mapping_order():
    data = [
        {"input": {"outer": {"b": 2, "a": 1}, "flag": True}, "target": "pos"},
        {"input": {"flag": True, "outer": {"a": 1, "b": 2}}, "target": "pos"},
    ]
    result = audit_inputs(data)
    assert result == {
        "rows": 2,
        "unique_inputs": 1,
        "same_target_duplicates": 1,
    }


def test_contradiction_rejection():
    data = [
        {"input": {"text": "sample"}, "target": "class_1"},
        {"input": {"text": "sample"}, "target": "class_2"},
    ]
    with pytest.raises(ValueError, match="Contradictory target"):
        audit_inputs(data)


@pytest.mark.parametrize(
    "bad_row",
    [
        "not-a-dict",
        {"input": 1},  # missing target
        {"target": "ok"},  # missing input
        {"input": 1, "target": 123},  # non-string target
        {"input": float("nan"), "target": "lbl"},  # NaN disallowed
        {"input": float("inf"), "target": "lbl"},  # Infinity disallowed
        {"input": {1}, "target": "lbl"},  # set is not JSON serializable
    ],
)
def test_malformed_rows_and_nan(bad_row):
    with pytest.raises(ValueError):
        audit_inputs([bad_row])


def test_no_mutation():
    data = [
        {"input": {"z": [1, 2], "a": {"nested": True}}, "target": "res_a"},
        {"input": {"a": {"nested": True}, "z": [1, 2]}, "target": "res_a"},
    ]
    snapshot = copy.deepcopy(data)
    audit_inputs(data)
    assert data == snapshot
