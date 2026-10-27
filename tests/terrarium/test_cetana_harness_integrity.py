"""Regression tests for the PR #21 review-spillover fixes.

Four defects were found by an independent review while PR #22 was stacked on this
branch. Each one is reproduced here as a failing-before test:

1. the reproduction gate skipped each actor's final position/status row;
2. the feasibility sweep classified a trial by a distance that was not the one the
   controller saw at its decision — first the pre-integration delivery distance, then
   (after a partial fix) the entity's position *after* the decision had moved it;
3. `_place_to_distance` reported the best attempt's coordinates while leaving the
   entity somewhere else;
4. the NOOP control compared an intervened session against a fresh one without
   matching actor or time.

Nothing here runs a simulation except the placement test, which drives the real
habitat through the real player-command path on CPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CETANA_HARNESS = REPO_ROOT / "artifacts" / "cetana-20261026" / "harness"
PILOT_HARNESS = REPO_ROOT / "artifacts" / "cetana-feasibility-20261027" / "harness"

for path in (CETANA_HARNESS, PILOT_HARNESS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import feas_analysis  # noqa: E402
import reproduce_baseline  # noqa: E402


def _stored(rows: int = 4) -> list[dict]:
    return [{"rows": [{"id": "mochi-3", "x": 1.0 + index, "y": 2.0,
                       "status": "success", "energy": 0.5 + index * 0.1}
                      for index in range(rows)]}]


def _records(rows: int = 4) -> dict[str, list[dict]]:
    """This run's rows, aligned exactly as `compare_with_stored_trace` assumes.

    Positions and statuses align index-to-index; the audit's energy is the PRE-action
    body state, so `records[i].energy` must equal `stored[i-1].energy`. The first row
    has no predecessor and its energy is never compared.
    """
    stored = _stored(rows)[0]["rows"]
    energies = [0.999] + [row["energy"] for row in stored[:-1]]
    return {"mochi-3": [
        {"position": {"x": row["x"], "y": row["y"]}, "status": row["status"],
         "energy": energies[index]}
        for index, row in enumerate(stored)]}


def test_reproduction_gate_compares_the_final_position_and_status_row():
    """The gate must inspect every stored row, not stop one row short."""
    comparison = reproduce_baseline.compare_with_stored_trace(_records(), _stored())
    assert comparison["bit_identical"] is True
    counts = comparison["field_counts"]
    assert counts["x"]["compared"] == 4
    assert counts["status"]["compared"] == 4
    # Energy is the only shifted field: stored[i] matches this_run[i+1].
    assert counts["energy"]["compared"] == 3


def test_reproduction_gate_fails_when_the_final_row_is_corrupted():
    """Negative control: corrupting the last decision must fail the gate."""
    records = _records()
    records["mochi-3"][-1]["position"]["x"] += 5.0
    comparison = reproduce_baseline.compare_with_stored_trace(records, _stored())
    assert comparison["bit_identical"] is False
    assert comparison["non_tie_mismatches"] > 0
    assert any(detail["index"] == 3
               for detail in comparison["per_actor"]["mochi-3"]["differences"])


def test_reproduction_gate_fails_when_the_final_status_is_corrupted():
    records = _records()
    records["mochi-3"][-1]["status"] = "rejected_out_of_range"
    comparison = reproduce_baseline.compare_with_stored_trace(records, _stored())
    assert comparison["bit_identical"] is False
    assert any(detail["field"] == "status"
               for detail in comparison["per_actor"]["mochi-3"]["differences"])


def _trial(observed=1.42, delivery=1.38, verb="eat", target="berry",
           status="rejected_out_of_range", recorded=None, slots=True, metres=True):
    """A trial as the harness records it.

    `observed` is the distance in the decision's own observation slot: that is the
    only distance the classification may use. `recorded` is the legacy stored
    `classification_distance` field, kept to prove it cannot override the observation.
    """
    observation = {"proposed_verb": verb, "proposed_target": target,
                   "proposed_status": status}
    if metres:
        observation["entity_distance_m"] = observed
    if slots and observed is not None:
        # the recorded slot table mirrors the encoder input: distance / max_distance
        observation["neural_visible"] = {
            "slots": [{"id": "berry", "distance": observed / 15.0}]}
    return {
        "arm": "fail",
        "requested_distance": 1.42,
        "classification_distance": observed if recorded is None else recorded,
        "delivery": {"ack_status": "ok", "error": 0.001, "realised_distance": delivery},
        "eligibility": {"entity_id": "berry"},
        "observed_decision": observation,
    }


def test_classification_uses_the_observed_slot_distance_not_the_delivery_distance():
    """A trial whose delivery distance says "in reach" but whose observed distance
    says "beyond reach" must be classified by the observed distance."""
    trial = _trial(observed=1.42, delivery=1.38)
    cells = feas_analysis.delivered_entity_cells([trial])
    assert cells["same_entity_reach_requiring_out_of_reach"] == 1
    assert cells["same_entity_reach_requiring_in_reach"] == 0


def test_a_stale_recorded_classification_distance_cannot_override_the_observation():
    """The stored field was once computed after the decision moved the entity.

    Seed 74 trial 55 stored 2.1 m because a successful `push` displaced the berry; the
    observation slot said 0.06 m. The slot must win, or the trial lands on the wrong
    side of the reach boundary."""
    trial = _trial(observed=0.06, recorded=2.1)
    assert feas_analysis.classification_distance(trial) == pytest.approx(0.06)
    cells = feas_analysis.delivered_entity_cells([trial])
    assert cells["same_entity_reach_requiring_in_reach"] == 1
    assert cells["same_entity_reach_requiring_out_of_reach"] == 0


def test_a_normalised_observation_slot_is_scaled_back_into_metres():
    """The slot table is encoder input (distance / max_distance), not metres.

    Reading it as metres puts a 1.38 m trial at 0.09 m — inside reach — which is the
    opposite of what the observation says."""
    trial = _trial(observed=1.5, metres=False)
    assert feas_analysis.classification_distance(trial) == pytest.approx(1.5, abs=1e-6)
    cells = feas_analysis.delivered_entity_cells([trial])
    assert cells["same_entity_reach_requiring_out_of_reach"] == 1


def test_trials_without_an_observation_slot_are_excluded_not_fallback():
    """Fail closed: no silent fallback to the delivery or recorded distance."""
    trial = _trial(observed=None, delivery=1.38, metres=False, slots=False)
    assert feas_analysis.classification_distance(trial) is None
    cells = feas_analysis.delivered_entity_cells([trial])
    assert cells["table"] == {}
    assert cells["same_entity_reach_requiring_in_reach"] == 0


def test_sweep_keeps_the_requested_distance_as_the_factor():
    trial = _trial(observed=1.42, delivery=1.38)
    sweep = feas_analysis.sweep_summary([trial])
    assert "1.42" in sweep["table"]
    bucket = sweep["table"]["1.42"]
    assert bucket["requested_distance_mean"] == pytest.approx(1.42)
    assert bucket["classification_distance_mean"] == pytest.approx(1.42)
    assert bucket["delivery_distance_mean"] == pytest.approx(1.38)


def test_one_sided_cells_do_not_claim_a_matched_contrast():
    """In reach only, or beyond reach only, is not a contrast: say so."""
    only_beyond = feas_analysis.delivered_entity_cells([_trial(observed=1.5)])
    assert only_beyond["same_entity_reach_requiring_out_of_reach"] == 1
    assert only_beyond["same_entity_reach_requiring_in_reach"] == 0
    assert "no matched contrast" in only_beyond["interpretation"]
    both = feas_analysis.delivered_entity_cells(
        [_trial(observed=1.5), _trial(observed=0.4)])
    assert "matched contrast exists" in both["interpretation"]


def test_post_hoc_distance_table_reports_where_the_entity_was():
    """The published table needs the observed distance per arm, and nothing semantic."""
    trials = [_trial(observed=1.82), _trial(observed=1.42)]
    table = feas_analysis.observed_distance_by_arm(trials)
    assert table["fail"]["n"] == 2
    assert table["fail"]["median"] == pytest.approx(1.62)
    assert table["fail"]["min"] == pytest.approx(1.42)
    assert "sim_truth" not in table["fail"]


def test_noop_comparison_pairs_by_actor_and_decision_index():
    natural_by_actor = {
        "mochi-1": [
            {"proposed_verb": "approach", "proposed_status": "success", "tick": 100},
            {"proposed_verb": "eat", "proposed_status": "success", "tick": 110},
        ],
        "mochi-2": [
            {"proposed_verb": "push", "proposed_status": "success", "tick": 100},
        ],
    }
    noop_trials = [
        {"arm": "noop", "actor": "mochi-1", "noop_index": 1,
         "observed_decision": {"proposed_verb": "eat", "proposed_status": "success"}},
        {"arm": "noop", "actor": "mochi-2", "noop_index": 0,
         "observed_decision": {"proposed_verb": "push", "proposed_status": "success"}},
        # No counterpart available: must be counted, not silently dropped.
        {"arm": "noop", "actor": "mochi-2", "noop_index": 9,
         "observed_decision": {"proposed_verb": "look", "proposed_status": "success"}},
    ]
    comparison = feas_analysis.noop_comparison(noop_trials, natural_by_actor)
    matched = comparison["matched_exploratory"]
    assert matched["pairs"] == 2
    assert matched["unmatched_noop"] == 1
    assert matched["total_variation_distance"] == pytest.approx(0.0)
    assert matched["exploratory"] is True
    assert comparison["equivalence_claim"] is None
    # The unmatched diagnostic is retained but explicitly inconclusive.
    assert comparison["unmatched_inconclusive"]["conclusive"] is False


def test_noop_comparison_detects_a_matched_mismatch():
    natural_by_actor = {"mochi-1": [{"proposed_verb": "approach",
                                     "proposed_status": "success", "tick": 1}]}
    noop_trials = [{"arm": "noop", "actor": "mochi-1", "noop_index": 0,
                    "observed_decision": {"proposed_verb": "eat",
                                          "proposed_status": "rejected_not_edible"}}]
    matched = feas_analysis.noop_comparison(noop_trials, natural_by_actor)["matched_exploratory"]
    assert matched["total_variation_distance"] == pytest.approx(1.0)


def test_placement_records_the_position_left_in_the_world():
    """Real habitat, real player command: the reported position must be in the world."""
    import feasibility  # noqa: E402  (pilot harness)

    session = feasibility.common.make_session(74, care_profile=feasibility.common.BASELINE_PROFILE)
    feasibility.common.prepare_family(session)
    habitat = session.habitat
    entity_id = next(iter(habitat.entities))
    entity = habitat.entities[entity_id]
    actor = session.actors[0]
    creature_pos = actor.state.position
    entity_pos = entity.position
    requested = float(habitat.reach_distance) + float(entity.radius) + 0.02
    result = feasibility._place_to_distance(session, session.last_applied_player_seq,
                                            entity_id, creature_pos, entity_pos,
                                            requested)
    entity_now = habitat.entities[entity_id]
    assert result["entity_position_after"] == [entity_now.position.x, entity_now.position.y]
    assert result["realised_distance"] == pytest.approx(
        creature_pos.distance_to(entity_now.position), abs=1e-12)
    # Provenance: the best-attempt fields are diagnostic only and may differ.
    assert "best_attempt_position" in result
