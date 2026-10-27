"""Unit tests for the controlled-failure feasibility pilot's analysis functions.

These pin the pre-registered decision rule
(`docs/CETANA-FEASIBILITY-PILOT-PROTOCOL-20261027.md` §7) and the separation of
neural-visible cues from simulator ground truth (§8 N4). They are pure: no model, no
session, no seed.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

HARNESS = (Path(__file__).resolve().parents[2] / "artifacts"
           / "cetana-feasibility-20261027" / "harness")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"feas_{name}", HARNESS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


analysis = _load("feas_analysis")


def trial(*, arm="fail", verb="eat", status="success", target="red_berry_1",
          distance=1.42, seed=74, index=0, actor="mochi-1", error=0.0,
          body=None, slots=None, ack="ok", sim_truth=None, delivered=None,
          trigger=None, tick=None):
    return {
        "seed": seed,
        "trial_index": index,
        "actor": actor,
        "arm": arm,
        "requested_distance": distance,
        "eligibility": {"entity_id": delivered or target,
                        "trigger_verb": trigger if trigger is not None else verb},
        "delivery": {"ack_status": ack, "error": error,
                     "realised_distance": distance + error if error is not None else None},
        "observed_decision": {
            "proposed_verb": verb, "proposed_target": target,
            "proposed_status": status,
            "entity_distance_m": distance,
            "tick": tick,
            "neural_visible": {"slots": slots or [], "body": body or {}},
        },
        "next_decision": {"proposed_verb": "approach", "proposed_target": "red_berry_2"},
        "neural_visible": {"slots": slots or [], "body": body or {}},
        "sim_truth": sim_truth or {"present": True, "is_edible": True},
    }


def test_delivery_stats_flags_a_placement_outside_tolerance():
    trials = [trial(arm="fail", error=0.0), trial(arm="fail", error=0.02),
              trial(arm="sham", error=0.001)]
    stats = analysis.delivery_stats(trials)
    assert stats["fail"]["within_tolerance"] is False
    assert stats["fail"]["max_error"] == pytest.approx(0.02)
    assert stats["sham"]["within_tolerance"] is True
    # One of three non-NOOP deliveries failed the tolerance, so condition 1 fails.
    assert stats["overall"]["condition_1_pass"] is False


def test_verb_availability_fails_when_the_out_of_reach_arm_only_approaches():
    """The decisive feasibility question: a failure needs the verb to survive placement."""
    trials = ([trial(arm="fail", verb="approach", status="success", index=i)
               for i in range(6)]
              + [trial(arm="sham", verb="eat", status="success", index=10 + i)
                 for i in range(6)])
    availability = analysis.verb_availability(trials)
    assert availability["fail"]["reach_requiring_proposals"] == 0
    assert availability["sham"]["reach_requiring_proposals"] == 6
    assert availability["condition_2_pass"] is False
    assert "cannot create a matched failure" in availability["interpretation"]


def test_verb_availability_passes_only_with_enough_out_of_reach_proposals():
    trials = [trial(arm="fail", verb="eat", status="rejected_out_of_range", index=i)
              for i in range(5)]
    assert analysis.verb_availability(trials)["condition_2_pass"] is True
    trials = trials[:4]
    assert analysis.verb_availability(trials)["condition_2_pass"] is False


def test_matched_pairs_require_the_same_verb_and_target_in_both_arms():
    trials = [
        trial(arm="fail", verb="eat", status="rejected_out_of_range", index=0),
        trial(arm="sham", verb="eat", status="success", index=1),
        trial(arm="fail", verb="eat", status="rejected_out_of_range", index=2,
              target="red_berry_2"),
        trial(arm="sham", verb="approach", status="success", index=3,
              target="red_berry_2", trigger="eat"),
    ]
    pairs = analysis.matched_pairs(trials)
    # The second pair is eligible (both triggers were `eat`) but the SHAM arm switched
    # away, so it is a failed match and stays in the denominator.
    assert pairs["eligible_pairs"] == 2
    assert pairs["matched_pairs"] == 1
    assert pairs["match_rate"] == pytest.approx(0.5)
    assert pairs["condition_3_pass"] is False


def test_outcome_support_counts_strata_with_both_outcomes():
    trials = [
        trial(arm="fail", verb="eat", status="rejected_out_of_range", index=0,
              target="berry_a"),
        trial(arm="sham", verb="eat", status="success", index=1, target="berry_a"),
        trial(arm="fail", verb="eat", status="rejected_out_of_range", index=2,
              target="berry_b"),
        trial(arm="sham", verb="eat", status="success", index=3, target="berry_b"),
        trial(arm="fail", verb="eat", status="rejected_out_of_range", index=4,
              target="berry_c"),
        trial(arm="sham", verb="eat", status="success", index=5, target="berry_c"),
    ]
    support = analysis.outcome_support(trials)
    assert support["strata_with_both_outcomes"] == 3
    assert support["fail_arm"]["rejected_out_of_range"] == 3
    assert support["sham_arm"]["success"] == 3
    assert len(support["strata"]) == 3
    # Condition 4 additionally needs >= 5 in each arm.
    assert support["condition_4_pass"] is False


def test_outcome_support_excludes_body_overrides_from_the_comparison():
    trials = [trial(arm="fail", verb="eat", status="physiological_rest", index=0)]
    support = analysis.outcome_support(trials)
    assert support["strata"] == {}


def test_input_delta_reports_distance_and_body_deltas_separately():
    fail_slots = [{"id": "b1", "shape": "circle", "color": "red", "distance": 1.42 / 15},
                  {"id": "b2", "shape": "star", "color": "blue", "distance": 3 / 15}]
    sham_slots = [{"id": "b1", "shape": "circle", "color": "red", "distance": 1.38 / 15},
                  {"id": "b2", "shape": "star", "color": "blue", "distance": 3 / 15}]
    trials = [
        trial(arm="fail", index=0, slots=fail_slots, delivered="b1",
              body={"energy": 0.5, "hunger": 0.4, "fatigue": 0.1, "curiosity": 0.5}),
        trial(arm="sham", index=1, slots=sham_slots, delivered="b1",
              body={"energy": 0.49, "hunger": 0.4, "fatigue": 0.1, "curiosity": 0.5}),
    ]
    pairs = analysis.matched_pairs(trials)["detail"]
    delta = analysis.input_delta(pairs, trials)
    assert delta["pairs_compared"] == 1
    assert delta["max_delivered_distance_delta"] == pytest.approx(0.04 / 15, rel=1e-3)
    assert delta["max_body_delta"] == pytest.approx(0.01)
    assert delta["pairs_with_forbidden_difference"] == 0


def test_input_delta_flags_a_slot_that_only_exists_in_one_arm():
    fail_slots = [{"id": "b1", "shape": "circle", "color": "red", "distance": 1.42 / 15},
                  {"id": "b2", "shape": "star", "color": "blue", "distance": 2 / 15}]
    sham_slots = [{"id": "b1", "shape": "circle", "color": "red", "distance": 1.38 / 15}]
    trials = [trial(arm="fail", index=0, slots=fail_slots, delivered="b1"),
              trial(arm="sham", index=1, slots=sham_slots, delivered="b1")]
    delta = analysis.input_delta(analysis.matched_pairs(trials)["detail"], trials)
    assert delta["pairs_with_forbidden_difference"] == 1
    assert "slot_order_or_identity" in delta["detail"][0]["forbidden_differences"]


def test_decision_rule_needs_all_five_conditions():
    delivery = {"overall": {"condition_1_pass": True}}
    availability = {"condition_2_pass": True}
    matching = {"condition_3_pass": True}
    support = {"condition_4_pass": True}
    delta = {"pairs_compared": 4, "max_delivered_distance_delta": 0.002,
             "pairs_with_forbidden_difference": 0}
    rule = analysis.decision_rule(delivery, availability, matching, support, delta)
    assert rule["confirmatory_justified"] is True
    availability = {"condition_2_pass": False}
    rule = analysis.decision_rule(delivery, availability, matching, support, delta)
    assert rule["confirmatory_justified"] is False
    assert rule["failed"] == ["2_verb_availability"]
    # A single forbidden (non-distance) difference anywhere now fails the bound: the
    # old 25 % tolerance let an unrelated entity move and still "pass".
    delta = {"pairs_compared": 4, "max_delivered_distance_delta": 0.002,
             "pairs_with_forbidden_difference": 1}
    rule = analysis.decision_rule(delivery, {"condition_2_pass": True}, matching, support, delta)
    assert rule["failed"] == ["5_confound_bound"]


def test_sweep_summary_separates_action_region_from_outcome_boundary():
    trials = [
        trial(arm="sweep-0.90", verb="eat", status="success", distance=0.90, index=0),
        trial(arm="sweep-0.90", verb="eat", status="success", distance=0.90, index=1),
        trial(arm="sweep-1.42", verb="approach", status="success", distance=1.42, index=2),
        trial(arm="sweep-1.42", verb="approach", status="success", distance=1.42, index=3),
        trial(arm="sweep-1.42", verb="eat", status="rejected_out_of_range",
              distance=1.42, index=4),
    ]
    sweep = analysis.sweep_summary(trials)
    assert sweep["table"]["0.9"]["reach_requiring_rate"] == pytest.approx(1.0)
    assert sweep["table"]["1.42"]["reach_requiring_rate"] == pytest.approx(1 / 3)
    assert sweep["max_distance_with_reach_requiring_proposal"] == pytest.approx(1.42)


def test_noop_comparison_is_exploratory_and_makes_no_equivalence_claim():
    """NOOP is paired on (seed, actor, tick); that is still not equivalence."""
    natural = {(74, "mochi-1"): [{"proposed_verb": "approach", "proposed_status": "success",
                                  "tick": 50 + i} for i in range(10)]}
    noop = [trial(arm="noop", verb="approach", status="success", index=i,
                  seed=74, actor="mochi-1", tick=50 + i) for i in range(10)]
    result = analysis.noop_comparison(noop, natural)
    assert result["equivalence_claim"] is None
    assert result["matched_exploratory"]["exploratory"] is True
    assert result["matched_exploratory"]["conclusive"] is False
    assert result["matched_exploratory"]["pairs"] == 10
    assert result["matched_exploratory"]["total_variation_distance"] == pytest.approx(0.0)
    different = [trial(arm="noop", verb="eat", status="success", index=i,
                       seed=74, actor="mochi-1", tick=50 + i) for i in range(10)]
    assert analysis.noop_comparison(different, natural)[
        "matched_exploratory"]["total_variation_distance"] == pytest.approx(1.0)


def test_noop_pairs_only_within_the_same_seed_and_tick():
    """Actor ids restart per seed, so a seed-blind lookup compares across seeds."""
    natural = {(77, "mochi-1"): [{"proposed_verb": "eat", "proposed_status": "success",
                                  "tick": 50}]}
    noop = [trial(arm="noop", verb="approach", status="success", seed=74,
                  actor="mochi-1", tick=50)]
    matched = analysis.noop_comparison(noop, natural)["matched_exploratory"]
    assert matched["pairs"] == 0
    assert matched["unmatched_noop"] == 1
    assert matched["total_variation_distance"] is None
    assert "matched counterpart" in matched["reason"]


def test_analysis_module_never_references_simulator_truth():
    """Protocol §8 N4: affordance truth is provenance and must not reach a metric."""
    source = (HARNESS / "feas_analysis.py").read_text()
    assert "sim_truth" not in source
    assert "is_edible" not in source
    assert "entity_type" not in source


def test_delivered_entity_cells_separates_identity_bound_from_geometric_outcomes():
    """Proposals about other entities must never be counted as outcome contrast."""
    trials = [
        # in reach, same entity, reach-requiring -> usable
        trial(arm="sweep-0.90", verb="eat", status="success", distance=0.90, index=0),
        # out of reach, same entity, verb becomes approach -> not usable
        trial(arm="sweep-1.42", verb="approach", status="success", distance=1.42, index=1),
        # out of reach, OTHER entity, reach-requiring -> identity-bound, not usable
        trial(arm="sweep-1.42", verb="eat", status="rejected_not_edible",
              target="mochi-2", delivered="red_berry_1", distance=1.42, index=2),
    ]
    cells = analysis.delivered_entity_cells(trials)
    assert cells["table"]["0.7-1.0"]["same_entity_reach_requiring"] == 1
    assert cells["table"]["1.4-2.0"]["same_entity_other_verb"] == 1
    assert cells["table"]["1.4-2.0"]["other_entity_reach_requiring"] == 1
    assert cells["same_entity_reach_requiring_out_of_reach"] == 0
    assert cells["same_entity_reach_requiring_in_reach"] == 1
    assert "no matched contrast exists" in cells["interpretation"]
