"""Tests for the newborn-first-meal research harness (pure analysis code only).

These pin the two properties that make the overnight research interpretable:

1. the counterfactual memory arms change *only* what they claim to change — same
   count, same order, same verb, same cue — so an arm's effect can be attributed;
2. the pilot's primary outcome counts only genuine controller-executed meals on
   edible food, so a caretaker path or a rejected action can never be counted as a
   first meal.

No model, no simulation, no GPU: these are analysis functions over plain dicts.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS = REPO_ROOT / "artifacts" / "newborn-first-meal-20261027" / "harness"


def _load(name: str):
    path = HARNESS / f"{name}.py"
    if not path.exists():
        pytest.skip(f"{name}.py not present")
    sys.path.insert(0, str(HARNESS))
    sys.path.insert(0, str(REPO_ROOT / "artifacts" / "hungry-mochling-20261027" / "harness"))
    spec = importlib.util.spec_from_file_location(f"nbf_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _engram(verb: str = "eat", reward: float = 1.7, status: str = "success",
            cue: float = 0.1, target: str = "red_berry_1") -> dict:
    return {
        "id": f"eng_{verb}_{reward}",
        "key": [cue, 0.0, 0.0],
        "content": {
            "action_verb": verb,
            "outcome_delta": {"reward": reward, "nutrition_gained": 0.35, "status": status,
                              "delta_energy": 0.35, "delta_hunger": -0.5},
            "perceptual_features": [cue, 0.0, 0.0],
            "target_id": target,
        },
        "metadata": {"timestamp": 1},
    }


def test_every_counterfactual_arm_preserves_count_and_order():
    mm = _load("memory_mechanism")
    memories = [_engram(cue=0.1), _engram(verb="look", reward=0.05, cue=0.2),
                _engram(reward=0.0, status="rejected_not_edible", cue=0.3)]
    arms = mm.build_arms(memories, donor=_engram(cue=0.9, target="green_herb"))
    for name in ("own", "reward_flip", "status_flip", "reward_only_flip", "cue_swap",
                 "order_reverse", "non_eat_twin"):
        assert len(arms[name]) == len(memories), name
        # verb sequence is preserved in every arm except the deliberate non_eat_twin
        if name != "non_eat_twin":
            assert [m["content"]["action_verb"] for m in arms[name]] == \
                   [m["content"]["action_verb"] for m in memories], name
    assert arms["none"] == []
    assert [m["content"]["action_verb"] for m in arms["non_eat_twin"]] == ["look", "look", "look"]


def test_status_flip_changes_only_the_status_field():
    mm = _load("memory_mechanism")
    original = _engram(reward=1.7, status="success")
    flipped = mm.flip_field(original, "status")
    assert flipped["content"]["outcome_delta"]["status"] == "rejected_not_edible"
    for field in ("reward", "nutrition_gained", "delta_energy", "delta_hunger"):
        assert flipped["content"]["outcome_delta"][field] == \
               original["content"]["outcome_delta"][field], field
    assert flipped["key"] == original["key"]
    assert flipped["content"]["perceptual_features"] == original["content"]["perceptual_features"]


def test_reward_only_flip_changes_only_the_reward_field():
    mm = _load("memory_mechanism")
    for reward, expected in ((1.7, 0.0), (0.0, 1.7)):
        original = _engram(reward=reward, status="success" if reward else "rejected_not_edible")
        flipped = mm.flip_field(original, "reward")
        assert flipped["content"]["outcome_delta"]["reward"] == expected
        assert flipped["content"]["outcome_delta"]["status"] == \
               original["content"]["outcome_delta"]["status"]
        assert flipped["key"] == original["key"]


def test_cue_swap_keeps_verb_and_outcome_and_changes_the_cue():
    mm = _load("memory_mechanism")
    original = _engram(cue=0.1, target="red_berry_1")
    donor = _engram(cue=0.9, target="green_herb")
    swapped = mm.swap_cue(original, donor)
    assert swapped["content"]["action_verb"] == "eat"
    assert swapped["content"]["outcome_delta"]["reward"] == original["content"]["outcome_delta"]["reward"]
    assert swapped["key"] == donor["key"]
    assert swapped["content"]["target_id"] == "green_herb"


def _payload(rows, arm="food_at_child", interventions=None):
    return {
        "seed": 111,
        "arm": arm,
        "decisions": len(rows),
        "child_ids": ["mochi-3"],
        "founder_ids": ["mochi-1", "mochi-2"],
        "streams": {"mochi-3": rows},
        "interventions": interventions or [{"applied": False} for _ in rows],
    }


def _row(**overrides):
    row = {
        "t": 25, "ev": "wait", "st": "success", "src": "controller", "pt_edible": False,
        "nutrition": 0.0, "pv": "wait", "pt": None, "contact_is_food": False, "gate": None,
        "post_mask_verb_probs": {"eat": 0.0}, "mask": {"eat": True},
        "mem_eat_pos": 0, "energy": 0.5, "d_food": None,
    }
    row.update(overrides)
    return row


def test_pilot_counts_only_controller_meals_on_edible_food():
    ap = _load("analyze_pilot")
    rows = [
        _row(t=25, ev="eat", st="success", pt_edible=True, nutrition=0.35, src="controller"),
        _row(t=26, ev="eat", st="success", pt_edible=False, nutrition=0.0),   # not edible
        _row(t=27, ev="eat", st="success", pt_edible=True, nutrition=0.0),    # no nutrition
        _row(t=28, ev="eat", st="rejected_not_edible", pt_edible=True, nutrition=0.35),
        _row(t=29, ev="eat", st="success", pt_edible=True, nutrition=0.35, src="caretaker"),
    ]
    summary = ap.summarize(_payload(rows))
    assert summary["meals"] == 1
    assert summary["meals_non_controller_source"] == 1
    assert summary["first_meal_tick"] == 25


def test_pilot_separates_carried_food_from_regrowth():
    ap = _load("analyze_pilot")
    rows = [
        _row(t=25, ev="eat", st="success", pt_edible=True, nutrition=0.35, et="green_herb"),
        _row(t=26, ev="eat", st="success", pt_edible=True, nutrition=0.35, et="red_berry_9"),
    ]
    interventions = [{"applied": True, "entity": "green_herb"}, {"applied": True, "entity": "green_herb"}]
    summary = ap.summarize(_payload(rows, interventions=interventions))
    assert summary["meals"] == 2
    assert summary["meals_on_carried_entity"] == 1
    assert summary["meals_on_regrowth"] == 1


def test_continuation_rank_uses_the_unmasked_distribution():
    ac = _load("analyze_continuation")
    row = {
        "post_mask_verb_probs": {"approach": 0.0, "eat": 0.9, "retreat": 0.05,
                                 "look": 0.05, "push": 0.0, "wait": 0.0},
        "mask": {"approach": False, "eat": True, "retreat": True, "look": True,
                 "push": True, "wait": True},
    }
    assert ac.post_mask_rank(row) == 1
    assert ac.winning_verb(row) == "eat"
    masked_eat = {"post_mask_verb_probs": {"approach": 0.99, "eat": 0.01},
                  "mask": {"approach": True, "eat": False}}
    assert ac.post_mask_rank(masked_eat) is None
    assert ac.winning_verb(masked_eat) == "approach"


def _load_starter():
    path = REPO_ROOT / "artifacts" / "newborn-starter-food-20261028" / "harness" / "analyze_starter.py"
    if not path.exists():
        pytest.skip("analyze_starter.py not present")
    sys.path.insert(0, str(REPO_ROOT / "artifacts" / "hungry-mochling-20261027" / "harness"))
    spec = importlib.util.spec_from_file_location("nbf_analyze_starter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(**overrides) -> dict:
    row = {"t": 100, "a": "mochi-3", "src": "controller", "pv": "eat", "pt": "green_herb",
           "ev": "eat", "st": "success", "et": "green_herb", "nutrition": 0.35,
           "post_mask_verb_probs": {"eat": 0.9}, "mem_count": 1, "mem_eat_pos": 0,
           "gate": None, "energy": 0.5, "hunger": 0.5, "d_food": 0.1,
           "x": 3.5, "y": 12.2, "deltas": {"delta_energy": 0.35}}
    row.update(overrides)
    return row


def test_starter_analysis_counts_only_genuine_controller_meals():
    """A caretaker feed, a rejected eat and a zero-nutrition eat are not meals."""
    analyze = _load_starter()
    rows = [
        _row(t=10),                                            # genuine meal
        _row(t=12, src="caretaker", nutrition=0.35),            # hand-feed path
        _row(t=14, st="rejected_not_edible", nutrition=0.0),     # refused action
        _row(t=16, nutrition=0.0),                             # executed but no nutrition
        _row(t=18, ev="push"),                                 # not an eat at all
    ]
    meals = analyze.controller_meals(rows)
    assert [m["t"] for m in meals] == [10]


def test_starter_analysis_separates_starter_from_unassisted_meals():
    """The authored berry is never counted as an unassisted meal, and a founder's
    consumption of it starts the unassisted window."""
    analyze = _load_starter()
    child_rows = [
        _row(t=25, et="starter_berry_1", nutrition=0.40),   # the authored meal
        _row(t=30, et="green_herb", nutrition=0.35),        # unassisted, after consumption
        _row(t=40, et="red_berry_9", nutrition=0.40),
    ]
    payload = {
        "child_ids": ["mochi-3"],
        "starter_food": True,
        "birth_tick": 23,
        "streams": {"mochi-3": child_rows, "mochi-2": []},
    }
    summary = analyze.summarize_seed(82, payload)
    assert summary["first_meal_is_starter"] is True
    assert summary["meals_total"] == 3
    assert len(summary["starter_meals"]) == 1
    assert [m["t"] for m in summary["unassisted_meal_rows"]] == [30, 40]
    assert summary["unassisted_from_birth"] == 2


def test_starter_analysis_marks_a_founder_contest_and_counts_from_that_tick():
    analyze = _load_starter()
    child_rows = [_row(t=40, et="green_herb", nutrition=0.35)]
    founder_rows = [{"t": 25, "a": "mochi-2", "ev": "eat", "st": "success",
                     "et": "starter_berry_1", "nutrition": 0.40, "src": "controller"}]
    payload = {"child_ids": ["mochi-3"], "starter_food": True, "birth_tick": 23,
               "streams": {"mochi-3": child_rows, "mochi-2": founder_rows}}
    summary = analyze.summarize_seed(81, payload)
    assert summary["starter_contested_by_founder"] is True
    assert summary["starter_consumed_by_child"] is False
    assert summary["starter_consumed"]["t"] == 25
    # The child's own meal is outside the authored berry, after the contest tick.
    assert summary["unassisted_meals"] == 1
