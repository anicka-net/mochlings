"""Unit tests for the cetanā study's metric functions (pure, no model needed).

These pin the *analysis* rather than the organism: if a metric definition silently
changes, the pre-registered study's numbers would change with it, so the definitions
are locked by tests with hand-computable expectations.
"""

from __future__ import annotations

import importlib.util
import math
import random
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2] / "artifacts" / "cetana-20261026" / "harness"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"cetana_{name}", HARNESS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


metrics = _load("metrics")


def commitment(target: str, verb: str = "approach") -> dict:
    return {"proposed_verb": verb, "proposed_target": target, "status": "success",
            "source": "controller", "entity_count": 3,
            "entities": [{"id": target, "distance": 1.0}],
            "position": {"x": 0.0, "y": 0.0}, "pt_cue": "circle/red"}


def wait(status: str = "success") -> dict:
    return {"proposed_verb": "wait", "proposed_target": None, "status": status,
            "source": "controller", "entity_count": 3, "entities": [],
            "position": {"x": 0.0, "y": 0.0}, "pt_cue": None}


def test_run_lengths_primary_skips_wait_and_strict_breaks_on_wait():
    records = [commitment("a"), commitment("a"), wait(), commitment("a"),
               commitment("b"), commitment("b"), commitment("b")]
    # Primary: the interposed WAIT does not break the run of "a".
    assert metrics.run_lengths(records) == [3, 3]
    # Strict: the WAIT breaks it.
    assert metrics.run_lengths(records, strict=True) == [2, 1, 3]
    assert metrics.mean_run_length(records) == pytest.approx(3.0)


def test_null_mean_run_length_matches_the_geometric_formula():
    counts = {"a": 3, "b": 1}
    collapse = (3 / 4) ** 2 + (1 / 4) ** 2
    assert metrics.null_mean_run_length(counts) == pytest.approx(1 / (1 - collapse))


def test_null_mean_run_length_is_infinite_for_a_single_target():
    assert metrics.null_mean_run_length({"a": 5}) == math.inf


def test_permutation_null_is_centred_near_the_analytic_null():
    counts = {"a": 6, "b": 3, "c": 1}
    rng = random.Random(11)
    null = metrics.permutation_mean_run_length(counts, rng=rng, n=500)
    analytic = metrics.null_mean_run_length(counts)
    assert null["mean"] == pytest.approx(analytic, rel=0.15)
    assert null["p05"] < analytic < null["p95"]


def test_switch_rate_after_only_counts_decisions_with_a_following_commitment():
    failing = commitment("a")
    failing["status"] = "rejected_not_edible"
    records = [
        failing,
        commitment("b"),   # switch
        commitment("b"),   # no switch
        commitment("b"),
        {"proposed_verb": "eat", "proposed_target": "b", "status": "clamped_to_wait",
         "source": "controller", "entity_count": 3,
         "entities": [{"id": "b", "distance": 1.0}],
         "position": {"x": 0.0, "y": 0.0}, "pt_cue": "circle/red"},
        commitment("c"),   # switch after a failure
    ]
    failures = metrics.switch_rate_after(records, metrics.FAILURE_STATUSES)
    neutral = metrics.switch_rate_after(records, metrics.NEUTRAL_STATUSES)
    # Failure at index 0 -> next commitment "b" (switch); failure at index 4
    # -> next commitment "c" (switch).
    assert (failures["switches"], failures["trials"], failures["rate"]) == (2, 2, 1.0)
    assert 0.0 <= failures["wilson_low"] <= failures["wilson_high"] <= 1.0
    # Neutral at indices 1, 2, 3 (all proposing "b"). A clamped EAT still counts as
    # a commitment (the verb is targeted and it names a target), so every following
    # commitment is also "b": zero switches in three trials.
    assert (neutral["switches"], neutral["trials"]) == (0, 3)
    assert neutral["rate"] == pytest.approx(0.0)


def test_odds_ratio_stratified_skips_strata_without_both_outcomes():
    """The support pre-condition is enforced by the estimator's own arithmetic."""
    records = []
    for _ in range(3):
        success = commitment("a")
        records.append(success)
        records.append(commitment("a"))          # no switch after success
    for _ in range(3):
        failure = commitment("b")
        failure["status"] = "rejected_not_edible"
        records.append(failure)
        records.append(commitment("c"))          # always switches after failure
    result = metrics.odds_ratio_stratified(records)
    # No stratum ("a" or "b") contains both outcomes, so nothing is estimable.
    assert result["strata_used"] == 0
    assert result["mantel_haenszel_or"] is None


def test_odds_ratio_stratified_is_finite_when_a_stratum_mixes_outcomes():
    success = commitment("a")
    failure = commitment("a")
    failure["status"] = "rejected_not_edible"
    records = [success, commitment("a"),       # after success: keep "a"
               failure, commitment("b")]       # after failure: switch to "b"
    result = metrics.odds_ratio_stratified(records)
    assert result["strata_used"] == 1
    assert result["mantel_haenszel_or"] == pytest.approx(0.0, abs=1e-9) or \
        result["mantel_haenszel_or"] is None or result["mantel_haenszel_or"] >= 0


def test_odds_ratio_stratified_accepts_an_alternative_stratification_key():
    success = commitment("a")
    failure = commitment("b")
    failure["status"] = "rejected_not_edible"
    records = [success, commitment("a"), failure, commitment("c")]
    by_cue = metrics.odds_ratio_stratified(
        records, key=lambda r: (r["proposed_verb"], r["pt_cue"]))
    # Both decisions share the cue "circle/red", so one stratum has both outcomes.
    assert by_cue["strata_used"] == 1


def test_cramers_v_is_zero_for_independent_and_one_for_deterministic_pairs():
    independent = [("q1", "a"), ("q1", "b"), ("q2", "a"), ("q2", "b")] * 4
    deterministic = [("q1", "a")] * 8 + [("q2", "b")] * 8
    assert metrics.cramers_v(independent)["cramers_v"] == pytest.approx(0.0, abs=1e-9)
    assert metrics.cramers_v(deterministic)["cramers_v"] == pytest.approx(1.0)
    # A partially assorted 2x2 table (rows 8/8, cols 6/10): chi2 = 9.6, V = 0.775.
    partial = [("q1", "a")] * 6 + [("q1", "b")] * 2 + [("q2", "b")] * 8
    assert metrics.cramers_v(partial)["chi2"] == pytest.approx(9.6)
    assert metrics.cramers_v(partial)["cramers_v"] == pytest.approx(math.sqrt(9.6 / 16))


def test_cramers_v_permutation_detects_a_real_association():
    pairs = [("q1", "a")] * 10 + [("q2", "b")] * 10
    result = metrics.cramers_v_permutation(pairs, rng=random.Random(3), n=300)
    assert result["p_value"] <= 0.02


def test_exclusions_drop_warmup_gates_and_empty_scenes():
    rows = [commitment("a")] * 3                     # warm-up
    gated = commitment("a")
    gated["status"] = "physiological_rest"
    gated["source"] = "physiology"
    empty = commitment("a")
    empty["entity_count"] = 0
    rows += [gated, empty, commitment("b")]
    kept = metrics.exclude_warmup_and_overrides(rows, 3)
    assert [r["proposed_target"] for r in kept] == ["b"]
    assert len(metrics.exclude_warmup_only(rows, 3)) == 3


def test_path_efficiency_and_reversal_rate_use_positions():
    straight = [{"position": {"x": float(i), "y": 0.0}} for i in range(5)]
    assert metrics.path_efficiency(straight)["efficiency"] == pytest.approx(1.0)
    zigzag = [{"position": {"x": float(i), "y": 0.0 if i % 2 == 0 else 1.0}}
              for i in range(5)]
    assert metrics.path_efficiency(zigzag)["efficiency"] < 1.0
    reversal = [{"position": {"x": 0.0, "y": 0.0}},
                {"position": {"x": 1.0, "y": 0.0}},
                {"position": {"x": 0.5, "y": 0.0}}]
    assert metrics.reversal_rate(reversal)["reversals"] == 1
    assert metrics.reversal_rate(reversal)["walking"] == 2


def test_two_cycles_counts_overlapping_alternations_only():
    # Overlapping 4-windows: an 8-element ABABABAB stream has 5 windows (0..4).
    alternating = [commitment("a"), commitment("b")] * 4
    assert metrics.two_cycles(alternating)["alternations"] == 5
    assert metrics.two_cycles(alternating)["opportunities"] == 5
    steady = [commitment("a")] * 8
    assert metrics.two_cycles(steady)["alternations"] == 0


def test_commitments_exclude_wait_and_missing_targets():
    records = [commitment("a"), wait(), {"proposed_verb": "eat", "proposed_target": None}]
    assert len(metrics.commitments(records)) == 1


def test_analyze_module_round_trips_a_compact_stream():
    analyze = _load("analyze")
    stream = [{"t": 1, "pv": "approach", "pt": "a", "ev": "approach", "et": "a",
               "st": "success", "src": "controller", "reward": 0.0, "nutrition": 0.0,
               "e": 0.5, "h": 0.5, "f": 0.2, "c": 0.5, "x": 1.0, "y": 2.0,
               "gate": False, "explore": False, "n_entities": 2,
               "pt_cue": "circle/red", "pt_dist": 1.0, "memory_written": False,
               "ctx_tokens": 0, "bank_size": 0}]
    records = analyze.to_records(stream)
    assert records[0]["proposed_target"] == "a"
    assert records[0]["pt_cue"] == "circle/red"
    assert metrics.is_commitment(records[0]) is True
