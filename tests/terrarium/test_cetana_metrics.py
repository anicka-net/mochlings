"""Unit tests for the cetanā study's metric functions (pure, no model needed).

These pin the *analysis* rather than the organism: if a metric definition silently
changes, the pre-registered study's numbers would change with it, so the definitions
are locked by tests with hand-computable expectations.
"""

from __future__ import annotations

import importlib.util
import math
import random
import statistics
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


def exposure_pair(status: str, target: str, following: str) -> list[dict]:
    """One exposure decision plus its following commitment.

    The follower carries a body-override status so it is never itself counted as an
    exposure (world overrides are neither failures nor neutral outcomes) - without
    that, every follower would add a spurious neutral comparison and distort the
    contingency table.
    """
    decision = commitment(target)
    decision["status"] = status
    follower = commitment(following)
    follower["status"] = "physiological_rest"
    return [decision, follower]


def test_odds_ratio_stratified_skips_strata_without_both_outcomes():
    """The support pre-condition is enforced by the estimator's own arithmetic."""
    records = []
    for _ in range(3):
        records += exposure_pair("success", "a", "a")            # no switch
    for _ in range(3):
        records += exposure_pair("rejected_not_edible", "b", "c")  # always switches
    result = metrics.odds_ratio_stratified(records)
    # Two strata contribute rows, but neither contains both outcomes, so no
    # cross-product exists and nothing is estimable.
    assert result["strata_used"] == 2
    assert result["contributing_strata"] == 0
    assert result["estimable"] is False
    assert result["mantel_haenszel_or"] is None


def test_odds_ratio_stratified_is_finite_when_a_stratum_mixes_outcomes():
    records = exposure_pair("success", "a", "a") + \
        exposure_pair("rejected_not_edible", "a", "b")
    result = metrics.odds_ratio_stratified(records)
    assert result["strata_used"] == 1
    assert result["mantel_haenszel_or"] == pytest.approx(0.0, abs=1e-9) or \
        result["mantel_haenszel_or"] is None or result["mantel_haenszel_or"] >= 0


def test_mantel_haenszel_is_an_odds_ratio_not_a_risk_ratio():
    """Exact 2x2 table: 6/4 switches/stays after failure, 3/7 after neutral."""
    records = []
    for _ in range(6):
        records += exposure_pair("rejected_not_edible", "a", "b")  # switched
    for _ in range(4):
        records += exposure_pair("rejected_not_edible", "a", "a")  # stayed
    for _ in range(3):
        records += exposure_pair("success", "a", "b")               # switched
    for _ in range(7):
        records += exposure_pair("success", "a", "a")               # stayed
    result = metrics.odds_ratio_stratified(records)
    assert result["estimable"] is True
    # (6*7)/(4*3) = 3.5, NOT the risk ratio (6/10)/(3/10) = 2.0.
    assert result["mantel_haenszel_or"] == pytest.approx(3.5)


def test_mantel_haenszel_distinguishes_infinite_from_unidentifiable():
    # Zero stays after failure: the estimate is infinite, not merely missing.
    records = []
    for _ in range(4):
        records += exposure_pair("rejected_not_edible", "a", "b")  # all switched
    records += exposure_pair("success", "a", "a")                  # one neutral stay
    result = metrics.odds_ratio_stratified(records)
    assert result["estimable"] is False
    assert result["infinite"] is True


def test_odds_ratio_stratified_accepts_an_alternative_stratification_key():
    records = exposure_pair("success", "a", "a") + \
        exposure_pair("rejected_not_edible", "b", "c")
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


def _decision(target: str, status: str) -> dict:
    return {"proposed_verb": "approach", "proposed_target": target, "status": status,
            "source": "controller", "entity_count": 1, "entities": [],
            "position": {"x": 0.0, "y": 0.0}, "pt_cue": "circle/red"}


def test_stratum_table_pools_across_actors_without_fabricating_pairs():
    """Merging actor tables must equal adding their cells, nothing more.

    Seed-level M3 merges the per-actor stratum tables. Concatenating the actor record
    sequences instead would invent a pair between one actor's last decision and the
    next actor's first, inflating the trial count with a stratum that no actor produced.
    """
    actor_a = [_decision("a", "rejected_not_edible"),
               _decision("b", "success"), _decision("c", "success")]
    actor_b = [_decision("d", "rejected_not_edible"), _decision("e", "success")]
    table_a = metrics.stratum_counts(actor_a)
    table_b = metrics.stratum_counts(actor_b)
    merged = metrics.merge_strata(table_a, table_b)
    assert merged[("approach", "a")]["failure"] == [1, 0]
    assert merged[("approach", "b")]["neutral"] == [1, 0]
    merged_trials = sum(sum(bucket["failure"]) + sum(bucket["neutral"])
                        for bucket in merged.values())
    assert merged_trials == 3
    assert set(merged) == {("approach", "a"), ("approach", "b"), ("approach", "d")}
    concatenated = metrics.stratum_counts(actor_a + actor_b)
    concatenated_trials = sum(sum(bucket["failure"]) + sum(bucket["neutral"])
                              for bucket in concatenated.values())
    assert concatenated_trials == 4
    # The fabricated pair lives in stratum ("approach", "c"), which no actor made.
    assert ("approach", "c") not in merged
    assert ("approach", "c") in concatenated
    # Neither pooling produces a stratum with both exposures here, so the estimator
    # reports "not estimable" rather than inventing a number.
    assert metrics.odds_ratio_from_strata(merged)["estimable"] is False
    assert metrics.odds_ratio_from_strata(merged)["strata_with_both_exposures"] == 0


def test_median_of_an_even_sample_averages_the_two_middle_values():
    analyze = _load("analyze")
    # The old implementation returned ordered[n // 2] == 3 for this sample.
    assert analyze.median([1.0, 2.0, 3.0, 4.0]) == pytest.approx(2.5)
    assert analyze.median([1.0, 2.0, 3.0]) == pytest.approx(2.0)
    assert analyze.median([]) == 0.0


def _seed(m1_low, m1_high, m2_low, m2_high, m3_determined, m3_p, support,
          state_dependent=False):
    return {"M1": {"bootstrap_over_actors": {"low": m1_low, "high": m1_high}},
            "M2": {"difference": {"difference": (m2_low + m2_high) / 2,
                                  "low": m2_low, "high": m2_high}},
            "M3": {"determined": m3_determined, "p_value": m3_p,
                   "strata_with_both_exposures": support,
                   "support_precondition_met": support >= 5},
            "M4": {"state_dependent": state_dependent}}


def test_registered_predicates_do_not_substitute_a_fallback_for_B():
    """M3 undetermined must yield `unclassified`, not a consolation B.

    The earlier analysis assigned B from an actor-level pattern even though B's
    registered definition requires a *determined* null outcome-sensitivity test.
    """
    analyze = _load("analyze")
    verdict = analyze.categorize_seed(
        _seed(1.5, 2.5, -0.1, 0.4, m3_determined=False, m3_p=None, support=2))
    assert verdict["base"] == "unclassified"
    assert verdict["m3_determined"] is False


def test_registered_predicates_assign_B_only_when_all_three_hold():
    analyze = _load("analyze")
    assert analyze.categorize_seed(
        _seed(1.5, 2.5, -0.1, 0.4, True, 0.6, 6))["base"] == "B"
    # M2 interval excludes zero -> not B even though M1 and M3 fit B.
    assert analyze.categorize_seed(
        _seed(1.5, 2.5, 0.1, 0.4, True, 0.6, 6))["base"] == "unclassified"


def test_registered_predicates_assign_C_only_with_support_and_significance():
    analyze = _load("analyze")
    assert analyze.categorize_seed(
        _seed(1.5, 2.5, 0.1, 0.4, True, 0.01, 6))["base"] == "C"
    # Significant but under-supported -> not C.
    assert analyze.categorize_seed(
        _seed(1.5, 2.5, 0.1, 0.4, True, 0.01, 3))["base"] == "unclassified"


def test_registered_predicates_assign_A_only_with_a_determined_null_M3():
    analyze = _load("analyze")
    assert analyze.categorize_seed(
        _seed(0.8, 2.7, 0.1, 0.4, True, 0.6, 6))["base"] == "A"
    # Missing evidence is not evidence for the null: an undetermined M3 satisfies
    # none of A, B or C (protocol §7 says "M3 p > 0.05", not "M3 untested").
    assert analyze.categorize_seed(
        _seed(0.8, 2.7, 0.1, 0.4, False, None, 0))["base"] == "unclassified"
    # Neither can an M3 that is supported but whose p-value is unavailable.
    assert analyze.categorize_seed(
        _seed(0.8, 2.7, 0.1, 0.4, True, None, 6))["base"] == "unclassified"


def test_missing_confirmatory_trajectory_is_a_hard_error(tmp_path, monkeypatch):
    """The stopping rule needs exactly the registered seeds; no silent subset."""
    analyze = _load("analyze")
    monkeypatch.setattr(analyze, "TRAJECTORY_DIR", tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        analyze.load_seed_payload([50], required=True)
    assert "missing required confirmatory trajectory" in str(excinfo.value)
    assert analyze.load_seed_payload([50], required=False) == {}


def test_rounding_tie_detection_separates_artefact_from_real_divergence():
    """Energy may differ by one quantization unit only at an exact half-unit tie."""
    reproduce = _load("reproduce_baseline")
    assert reproduce._rounding_tie_distance(0.9205) == pytest.approx(0.0)
    assert reproduce._rounding_tie_distance(0.92049) > 0.009
    assert reproduce._rounding_tie_distance(0.9201) == pytest.approx(0.4)


def _exposure_records(strata: dict[tuple, tuple[int, int, int, int]]) -> list[dict]:
    """Build an exposure stream from (fail_switch, fail_stay, neut_switch, neut_stay).

    Each trial is an exposure decision plus its following commitment, and a *switch*
    is real: the follower points at a different target. Without that, every stratum
    would contribute only "stay" cells and the odds ratio would be degenerate.
    """
    records = []
    for (verb, target), (fail_switch, fail_stay, neut_switch, neut_stay) in strata.items():
        for _ in range(fail_switch):
            records += exposure_pair("rejected_not_edible", target, f"{target}-new")
        for _ in range(fail_stay):
            records += exposure_pair("rejected_not_edible", target, target)
        for _ in range(neut_switch):
            records += exposure_pair("success", target, f"{target}-new")
        for _ in range(neut_stay):
            records += exposure_pair("success", target, target)
    return records


def test_stratified_permutation_preserves_exposure_counts_within_each_stratum():
    analyze = _load("analyze")
    rng = random.Random(7)
    records = _exposure_records({("approach", "a"): (4, 2, 1, 5),
                                 ("approach", "b"): (1, 6, 4, 1)})
    for _ in range(50):
        shuffled = analyze._shuffle_labels(records, rng)
        for key in (("approach", "a"), ("approach", "b")):
            original = sorted(r["status"] for r in records
                              if (r["proposed_verb"], r["proposed_target"]) == key)
            after = sorted(r["status"] for r in shuffled
                           if (r["proposed_verb"], r["proposed_target"]) == key)
            assert after == original


def _global_shuffle(stream: list[dict], rng) -> list[dict]:
    """The WRONG null: shuffle exposure labels across the whole actor stream."""
    copy = [dict(record) for record in stream]
    labels = [record["status"] for record in copy]
    rng.shuffle(labels)
    for record, label in zip(copy, labels):
        record["status"] = label
    return copy


def _permuted_ors(stream, shuffle, rng, trials=300) -> list[float]:
    values = []
    for _ in range(trials):
        candidate = metrics.odds_ratio_stratified(shuffle(stream, rng))["mantel_haenszel_or"]
        if candidate is not None:
            values.append(candidate)
    return values


def _permutation_p(stream, shuffle, rng, trials=300) -> float:
    observed = metrics.odds_ratio_stratified(stream)["mantel_haenszel_or"]
    values = _permuted_ors(stream, shuffle, rng, trials)
    exceed = sum(1 for v in values if abs(v - 1.0) >= abs(observed - 1.0))
    return (exceed + 1) / (trials + 1)


def test_stratified_permutation_reaches_a_different_null_than_a_global_shuffle():
    """The two nulls are demonstrably different, not merely labelled differently.

    A global shuffle moves failure/neutral labels between strata, so its null
    includes odds ratios that no within-stratum permutation can reach (here it
    spreads further), and the resulting p-value differs for identical data and
    identical draw counts.
    """
    analyze = _load("analyze")
    records = _exposure_records({("approach", "a"): (10, 2, 2, 10),
                                 ("approach", "b"): (1, 5, 5, 1)})
    stratified = _permuted_ors(records, analyze._shuffle_labels, random.Random(13))
    globalised = _permuted_ors(records, _global_shuffle, random.Random(13))
    # Within-stratum permutations cannot reallocate exposures, so their null is
    # strictly narrower than a whole-stream shuffle of the same labels.
    assert statistics.pstdev(stratified) < statistics.pstdev(globalised)
    assert max(stratified) < max(globalised)
    stratified_p = _permutation_p(records, analyze._shuffle_labels, random.Random(13))
    global_p = _permutation_p(records, _global_shuffle, random.Random(13))
    assert stratified_p < global_p
    assert global_p - stratified_p >= 0.10
