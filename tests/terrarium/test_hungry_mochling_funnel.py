"""Tests for the hungry-Mochling feeding funnel (research harness, pure functions).

These pin the frozen definitions in `docs/HUNGRY-MOCHLING-PROTOCOL-20261027.md` §2.
They are cheap: no session, no checkpoint, no simulation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2] / "artifacts" / "hungry-mochling-20261027" / "harness"
sys.path.insert(0, str(HARNESS))

import funnel  # noqa: E402


def row(**overrides):
    base = {
        "t": 10, "a": "mochi-1",
        "d_food": 5.0, "edible": [{"id": "berry", "distance": 5.0, "nutrition": 0.4}],
        "perceived_edible": ["berry"],
        "pv": "approach", "pt": "berry", "pt_dist": 5.0, "pt_edible": True,
        "ev": "approach", "et": "berry", "st": "success", "src": "controller",
        "nutrition": 0.0, "energy": 0.5, "hunger": 0.5, "fatigue": 0.1, "curiosity": 0.5,
        "deltas": {"delta_energy_expense": -0.00125},
        "gate": None, "explore": False,
        "raw_verb_probs": {"approach": 0.9, "eat": 0.05, "look": 0.02, "retreat": 0.02, "wait": 0.01},
        "mask": {"approach": True, "eat": False, "look": True, "retreat": True, "wait": True},
        "world_edible": [{"id": "berry", "distance": 5.0}],
        "mem_eat_pos": 0, "mem_eat_fail": 0,
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------------------
# truth access
# --------------------------------------------------------------------------

def test_food_truth_reads_only_edible_entities():
    world = {
        "berry": {"affordances": {"is_edible": True, "nutrition": 0.45},
                  "position": {"x": 1.0, "y": 1.0}, "radius": 0.4},
        "rock": {"affordances": {"is_edible": False},
                 "position": {"x": 2.0, "y": 2.0}, "radius": 0.8},
    }
    foods = funnel.food_truth(world)
    assert set(foods) == {"berry"}
    assert foods["berry"]["radius"] == 0.4
    assert foods["berry"]["nutrition"] == 0.45


def test_edible_distances_are_sorted_and_ignore_missing():
    record = row(edible=[{"id": "b", "distance": 2.0}, {"id": "a", "distance": 0.5},
                         {"id": "c"}])
    assert funnel.edible_distances(record) == [0.5, 2.0]


def test_analysis_module_reads_privileged_truth_only_in_food_truth():
    """No other function may decide anything from edibility truth."""
    source = (HARNESS / "funnel.py").read_text()
    body = source.split("def food_truth", 1)[1].split("\ndef ", 1)[0]
    elsewhere = source.replace(body, "")
    for token in ("is_edible",):
        assert token in body
        assert token not in elsewhere


# --------------------------------------------------------------------------
# stage flags and the missed-meal buckets
# --------------------------------------------------------------------------

def test_mask_gap_is_the_band_between_mask_reach_and_physical_reach():
    inside = funnel.classify_decision(row(d_food=0.8))
    gap = funnel.classify_decision(row(d_food=1.2))
    beyond = funnel.classify_decision(row(d_food=1.5))
    assert inside["in_mask_reach"] and not inside["mask_gap"]
    assert gap["mask_gap"] and gap["in_physical_reach"] and not gap["in_mask_reach"]
    assert not beyond["in_physical_reach"]


def test_body_gate_outranks_every_other_missed_meal_bucket():
    record = row(d_food=1.2, gate="exhaustion",
                 mask={"approach": True, "eat": False, "look": True, "retreat": True, "wait": True})
    assert funnel.classify_decision(record)["missed_bucket"] == "body_gate"


def test_mask_gap_bucket_requires_eat_to_be_mask_invalid():
    masked = row(d_food=1.2, mask={"approach": True, "eat": False, "look": True,
                                   "retreat": True, "wait": True})
    assert funnel.classify_decision(masked)["missed_bucket"] == "mask_gap"


def test_selected_food_with_another_verb_is_its_own_bucket():
    record = row(d_food=0.6, pv="approach", pt="berry", pt_edible=True,
                 mask={"approach": True, "eat": True, "look": True, "retreat": True, "wait": True})
    assert funnel.classify_decision(record)["missed_bucket"] == "selected_food_other_verb"


def test_rejected_eat_is_its_own_bucket_not_a_missing_meal():
    record = row(d_food=0.6, pv="eat", ev="wait", st="rejected_not_edible",
                 mask={"approach": True, "eat": True, "look": True, "retreat": True, "wait": True})
    assert funnel.classify_decision(record)["missed_bucket"] == "eat_proposed_rejected"


def test_meal_is_not_a_missed_meal_even_inside_reach():
    record = row(d_food=0.2, pv="eat", ev="eat", st="success", nutrition=0.45)
    flags = funnel.classify_decision(record)
    assert flags["meal"] and flags["missed_bucket"] is None


# --------------------------------------------------------------------------
# policy vs mask
# --------------------------------------------------------------------------

def test_policy_flags_separate_a_blocked_preference_from_indifference():
    # The network prefers eat, the mask forbids it -> mask blocked a wanted meal.
    blocked = funnel.policy_flags({
        "raw_verb_probs": {"eat": 0.9, "approach": 0.05, "wait": 0.05},
        "mask": {"eat": False, "approach": True, "wait": True}})
    assert blocked["prefers_eat_unmasked"] is True
    assert blocked["greedy_verb"] == "approach"

    # The network does not want eat; the mask is irrelevant.
    indifferent = funnel.policy_flags({
        "raw_verb_probs": {"eat": 0.001, "approach": 0.998, "wait": 0.001},
        "mask": {"eat": False, "approach": True, "wait": True}})
    assert indifferent["prefers_eat_unmasked"] is False
    assert indifferent["greedy_verb"] == "approach"


# --------------------------------------------------------------------------
# trips
# --------------------------------------------------------------------------

def test_trip_extraction_splits_on_target_change_and_verb_change():
    records = [
        row(t=1, pv="approach", pt="a"),
        row(t=2, pv="approach", pt="a"),
        row(t=3, pv="approach", pt="b"),   # target switch -> new trip
        row(t=4, pv="look", pt="b"),       # verb change -> trip ends
    ]
    trips = funnel.extract_trips(records)
    assert [trip["target"] for trip in trips] == ["a", "b"]
    assert [trip["length"] for trip in trips] == [2, 1]


def test_trip_reversals_count_only_moves_away_beyond_the_threshold():
    records = [
        row(t=1, pt_dist=5.0),
        row(t=2, pt_dist=4.0),   # progress
        row(t=3, pt_dist=4.02),  # inside the 0.05 threshold -> not a reversal
        row(t=4, pt_dist=4.2),   # > running minimum + 0.05 -> reversal
        row(t=5, pt_dist=3.0),   # progress
    ]
    trip = funnel.extract_trips(records)[0]
    assert trip["start_distance"] == 5.0
    assert trip["min_distance"] == 3.0
    assert trip["progress"] == pytest.approx(2.0)
    assert trip["reversals"] == 1


def test_trip_end_reason_meal_vs_entity_gone():
    meal_rows = [row(t=1, pt_dist=1.2, d_food=1.2),
                 row(t=2, pv="eat", ev="eat", st="success", nutrition=0.45, pt="berry")]
    assert funnel.extract_trips(meal_rows)[0]["end_reason"] == "meal"

    gone_rows = [row(t=1, pt_dist=1.2, d_food=1.2),
                 row(t=2, pv="look", pt="other", world_edible=[{"id": "x", "distance": 3.0}])]
    assert funnel.extract_trips(gone_rows)[0]["end_reason"] == "entity_gone"


def test_trip_reasons_report_the_registered_outcome_and_the_exploratory_bucket():
    """Protocol §2's `end_reason` is the frozen outcome; the abandonment bucket is extra.

    An earlier version substituted `abandoned_after_contact` / `abandoned_before_contact`
    for `target_switch` / `stalled`, so the reported trip outcomes were a category the
    pre-registration never contained. Both are now reported, and the registered one is
    decided on the closing boundary.
    """
    records = [row(t=1, pt_dist=1.2), row(t=2, pt_dist=0.2),
               row(t=3, pv="retreat", pt="berry")]
    trip = funnel.extract_trips(records)[0]
    assert trip["reached_contact"] is True
    assert trip["end_reason"] == "target_switch"
    assert trip["end_reason_exploratory"] == "abandoned_after_contact"


def test_trip_progress_includes_the_closing_boundary():
    """The last `approach` moves the actor; that step is only visible in the next row.

    An approach recorded at 0.30 m followed by retreat was scored as an abandonment
    before contact, although the closing observation shows the actor had arrived.
    """
    records = [row(t=1, pt_dist=1.10, world_edible=[{"id": "berry", "distance": 1.10}]),
               row(t=2, pt_dist=0.30, world_edible=[{"id": "berry", "distance": 0.30}]),
               row(t=3, pv="retreat", pt="berry", pt_dist=0.18,
                   world_edible=[{"id": "berry", "distance": 0.18}])]
    trip = funnel.extract_trips(records)[0]
    assert trip["min_distance"] == pytest.approx(0.18)
    assert trip["progress"] == pytest.approx(1.10 - 0.18)
    assert trip["reached_contact"] is True
    assert trip["end_reason_exploratory"] == "abandoned_after_contact"

    # When the target is genuinely absent from the closing boundary, progress is not
    # invented from a missing endpoint.
    gone = [row(t=1, pt_dist=1.10, world_edible=[{"id": "berry", "distance": 1.10}]),
            row(t=2, pt_dist=0.30, world_edible=[{"id": "berry", "distance": 0.30}]),
            row(t=3, pv="look", pt="other", world_edible=[])]
    trip = funnel.extract_trips(gone)[0]
    assert trip["min_distance"] == pytest.approx(0.30)
    assert trip["end_reason"] == "entity_gone"


# --------------------------------------------------------------------------
# aggregation discipline and body trajectory
# --------------------------------------------------------------------------

def _seed(seed, actors):
    return {"seed": seed, "checkpoint": {}, "care_profile": "cozy-v2",
            "birth_tick": 24, "actors": actors, "exhaustion_episodes": [], "commands": []}


def _actor(**overrides):
    base = {"meals": 0, "nutrition_total": 0.0, "expense_total": 0.0,
            "missed_buckets": {}, "trip_end_reasons": {}}
    base.update(overrides)
    return base


def test_aggregate_sums_actors_inside_a_seed_then_medians_across_seeds():
    summaries = [
        _seed(81, {"m1": _actor(meals=3, nutrition_total=1.5, expense_total=1.0,
                                missed_buckets={"mask_gap": 2}),
                   "m2": _actor(meals=1, nutrition_total=0.4, expense_total=0.5,
                                missed_buckets={"mask_gap": 1})}),
        _seed(82, {"m1": _actor(meals=0, nutrition_total=0.0, expense_total=0.5,
                                missed_buckets={"mask_gap": 4}),
                   "m2": _actor(meals=0, nutrition_total=0.0, expense_total=0.5,
                                missed_buckets={"body_gate": 3})}),
    ]
    aggregate = funnel.aggregate(summaries)
    # Per-seed sums, not per-actor values used as replicates.
    assert aggregate["meals_per_seed"] == [4, 0]
    assert aggregate["net_balance_per_seed"] == [pytest.approx(1.9 - 1.5), pytest.approx(-1.0)]
    assert aggregate["missed_buckets_total"] == {"mask_gap": 7, "body_gate": 3}
    assert aggregate["per_seed_missed_buckets"][81] == {"mask_gap": 3}


def test_exhaustion_episodes_split_when_the_gate_kind_changes():
    records = [row(t=1), row(t=2, gate="fatigue_rest"), row(t=3, gate="fatigue_rest"),
               row(t=4, gate="exhaustion"), row(t=5, gate="exhaustion"), row(t=6)]
    episodes = funnel.exhaustion_episodes(records)
    assert [(e["gate"], e["ticks"], e["start_tick"]) for e in episodes] == [
        ("fatigue_rest", 2, 2), ("exhaustion", 2, 4)]


def test_warmup_decisions_are_excluded_from_selection_flags_but_kept_in_body_counts():
    records = [row(t=1, d_food=0.5), row(t=2, d_food=0.5), row(t=3, d_food=0.5),
               row(t=4, d_food=0.5), row(t=5, d_food=0.5)]
    summary = funnel.summarize_seed({
        "seed": 1, "checkpoint": {}, "care_profile": "cozy-v2", "birth_tick": 1,
        "streams": {"m": records}, "exhaustion_episodes": {}, "commands": []})["actors"]["m"]
    assert summary["decisions"] == 5
    assert summary["analysed_decisions"] == 2          # 3 warm-up rows dropped
    assert summary["in_mask_reach"] == 2               # body counts use analysed rows
    assert summary["expense_total"] == pytest.approx(5 * 0.00125)


def test_memory_mechanism_metrics_count_only_positive_eat_engrams():
    # Warm-up rows are excluded from the memory counts, so the positive row
    # must sit past the warm-up window.
    records = [row(t=1, mem_eat_pos=1, mem_eat_fail=2),
               row(t=2, mem_eat_pos=1, mem_eat_fail=2),
               row(t=3, mem_eat_pos=1, mem_eat_fail=2),
               row(t=4, mem_eat_pos=1, mem_eat_fail=2),
               row(t=5, mem_eat_pos=0, mem_eat_fail=3)]
    summary = funnel.summarize_seed({
        "seed": 1, "checkpoint": {}, "care_profile": "cozy-v2", "birth_tick": 1,
        "streams": {"m": records}, "exhaustion_episodes": {}, "commands": []})["actors"]["m"]
    assert summary["mem_pos_decisions"] == 1
    assert summary["mem_no_pos_decisions"] == 1
    assert summary["first_positive_memory_tick"] == 4


def test_results_json_is_not_required_for_these_tests():
    """Guard: the pure functions must stay importable without artefacts on disk."""
    assert not hasattr(funnel, "results")
    assert json.dumps({"a": 1})
