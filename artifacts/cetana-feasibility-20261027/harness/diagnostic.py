"""Post-hoc diagnostic: where does the policy still act, versus where does the outcome flip?

This script is **not** part of the frozen protocol
(`docs/CETANA-FEASIBILITY-PILOT-PROTOCOL-20261027.md`). It was written after the
frozen-protocol run had already been executed and its verdict formed, and it exists
only to explain that verdict: the frozen rule requires the creature to propose a
reach-requiring verb while the target is just beyond reach. This script measures how
often it does so across a sweep of placement distances, so the *gap* between the
policy's action region and the physical outcome boundary is quantified rather than
asserted.

Every number it produces is labelled exploratory in the report and never enters the
frozen protocol's decision rule.

Usage:
    python diagnostic.py 74 75 76 77
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "cetana-20261026" / "harness"))

import feas_analysis  # noqa: E402
import feasibility  # noqa: E402
import common  # noqa: E402

TRIALS_PER_SEED = 60
MAX_STEPS = 900
SWEEP = feas_analysis.SWEEP_DISTANCES


def _delivered_composition(trials: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Post-hoc provenance: what kind of entity each arm actually delivered.

    Kept in the runner, not in `feas_analysis`, because it reads `sim_truth`. It answers
    a design question ("did the intervention move a food item at all?") and never enters
    a metric.
    """
    out: dict[str, dict[str, int]] = {}
    for trial in trials:
        arm = str(trial.get("arm") or "unknown")
        truth = trial.get("sim_truth") or {}
        comp = out.setdefault(arm, {})
        for key in ("name", "entity_type", "is_edible", "is_movable"):
            value = truth.get(key)
            label = f"{key}_{value}"
            comp[label] = comp.get(label, 0) + 1
    return out


def run_seed(seed: int) -> dict[str, Any]:
    session = common.make_session(seed, care_profile=common.BASELINE_PROFILE)
    birth = common.prepare_family(session)
    habitat = session.habitat
    reach_base = float(habitat.reach_distance)
    seq = session.last_applied_player_seq
    trials: list[dict[str, Any]] = []
    steps = 0
    trial_index = 0

    while len(trials) < TRIALS_PER_SEED and steps < MAX_STEPS:
        steps += 1
        audits = session.runtime.last_step_audits
        candidate = None
        for actor_id, audit in audits.items():
            proposal = audit["proposed_action"]
            target = proposal.get("target_id")
            if target is None or target not in habitat.entities:
                continue
            # Selection uses affordance truth (an *edible* target is what the
            # eat-success/eat-failure contrast requires); it is provenance only and no
            # metric in feas_analysis reads it. Without this restriction the trigger
            # picks up the nest and rocks, whose `eat` outcome is `rejected_not_edible`
            # at every distance and therefore carries no geometric contrast at all.
            if not habitat.entities[target].affordances.is_edible:
                continue
            if feasibility.executed_status_is_body_gate(audit):
                continue
            perceived = {e.get("id") for e in audit["observation"].get("perceived_entities", [])}
            if target not in perceived:
                continue
            candidate = (actor_id, audit, target)
            break
        if candidate is None:
            session.step(force_step=True)
            continue

        actor_id, audit, target = candidate
        entity = habitat.entities[target]
        creature_state = (audit.get("world_state", {}).get("actors") or {}).get(actor_id) or {}
        creature_pos = feasibility._vec(creature_state.get("position") or {})
        entity_pos = entity.position
        reach = reach_base + float(entity.radius)
        distance_before = creature_pos.distance_to(entity_pos)

        requested = SWEEP[trial_index % len(SWEEP)]
        new_x, new_y = feasibility._bearing_placement(creature_pos, entity_pos, requested)
        if not (0.5 <= new_x <= habitat.width - 0.5 and 0.5 <= new_y <= habitat.height - 0.5):
            session.step(force_step=True)
            continue

        delivery = feasibility._place_to_distance(session, seq, target, creature_pos,
                                                  entity_pos, requested)
        seq = delivery.pop("seq")
        trial = {
            "seed": seed,
            "trial_index": trial_index,
            "actor": actor_id,
            "arm": f"sweep-{requested:.2f}",
            "requested_distance": requested,
            "reach": reach,
            "eligibility": {"entity_id": target,
                            "trigger_verb": audit["proposed_action"].get("verb"),
                            "trigger_tick": audit["tick"]},
            "before": {"distance": round(distance_before, 6),
                       "creature_position": [round(creature_pos.x, 6),
                                             round(creature_pos.y, 6)],
                       "entity_position": [round(entity_pos.x, 6), round(entity_pos.y, 6)]},
            # Two distances with distinct names. `delivery.realised_distance` is
            # measured immediately after the placement command, before this decision's
            # motor integration. `classification_distance` is measured at the OBSERVED
            # decision, from the world state the controller actually saw, and it is the
            # only one used to decide which side of the reach boundary a trial is on.
            "delivery": {**delivery, "ack_status": delivery.get("ack_status", "ok")},
            "pre_decision": feasibility._decision(audit),
            "neural_visible": {"slots": feasibility._slots(audit),
                               "body": feasibility._body(audit),
                               "working": feasibility._working(audit)},
            "sim_truth": feasibility._sim_truth(habitat, target),
        }
        session.step(force_step=True)
        audit_t = session.runtime.last_step_audits.get(actor_id)
        trial["observed_decision"] = (feasibility._decision(audit_t) if audit_t
                                      else {"missing": True})
        # Classification distance = the distance the CONTROLLER saw for the delivered
        # entity in this decision's observation. Taking the entity's current position
        # instead is wrong: the decision may have pushed or eaten it, which changes the
        # position after the fact (seed 74 trial 55 was classified at 2.1 m while the
        # observation slot showed 0.06 m).
        raw_obs = {e.get("id"): float(e.get("distance", 0.0))
                   for e in ((audit_t or {}).get("observation", {}).get("perceived_entities") or [])}
        trial["observed_decision"]["entity_distance_m"] = (
            round(raw_obs[target], 6) if target in raw_obs else None)
        from_slot = feas_analysis.classification_distance(trial)
        pre_action = None
        if audit_t is not None:
            state = (audit_t.get("world_state", {}).get("actors") or {}).get(actor_id) or {}
            observed_pos = feasibility._vec(state.get("position") or {})
            entities = (audit_t.get("world_state", {}).get("entities") or {})
            entity_before = entities.get(target) if isinstance(entities, dict) else None
            position = (entity_before or {}).get("position") if entity_before else None
            if position:
                pre_action = observed_pos.distance_to(feasibility._vec(position))
                trial["observed_decision"]["target_position"] = [
                    round(float(position.get("x", 0.0)), 6),
                    round(float(position.get("y", 0.0)), 6)]
                trial["observed_decision"]["actor_position"] = [
                    round(observed_pos.x, 6), round(observed_pos.y, 6)]
        trial["classification_distance"] = (round(from_slot, 6)
                                            if from_slot is not None else None)
        trial["pre_action_world_distance"] = (round(pre_action, 6)
                                              if pre_action is not None else None)
        trial["delivery_distance_at_command"] = delivery.get("realised_distance")
        if audit_t is not None:
            trial["observed_decision"]["neural_visible"] = {
                "slots": feasibility._slots(audit_t),
                "body": feasibility._body(audit_t),
                "working": feasibility._working(audit_t)}
        session.step(force_step=True)
        audit_next = session.runtime.last_step_audits.get(actor_id)
        trial["next_decision"] = (feasibility._decision(audit_next) if audit_next
                                  else {"missing": True})
        trials.append(trial)
        trial_index += 1

    return {"seed": seed, "birth": birth,
            "care_profile": common.BASELINE_PROFILE,
            "habitat_profile": common.HABITAT_PROFILE,
            "checkpoint_sha256": feasibility._checkpoint_hash(),
            "sweep": list(SWEEP),
            "trials": trials, "steps": steps,
            "trial_cap_binding": len(trials) < TRIALS_PER_SEED}


def analyze(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    trials = [t for payload in payloads for t in payload["trials"]]
    sweep = feas_analysis.sweep_summary(trials)
    # Matched placement pairs on the same entity: 1.38 (success side) vs 1.42 (failure
    # side). This is the diagnostic version of the protocol's matched-pair question.
    pairs = []
    by_entity: dict[tuple, dict[str, list[dict]]] = {}
    for trial in trials:
        key = (trial["seed"], trial["eligibility"]["entity_id"])
        arm = f"{float(trial['requested_distance']):.2f}"
        by_entity.setdefault(key, {}).setdefault(arm, []).append(trial)
    for key, arms in by_entity.items():
        for in_reach, out_of_reach in zip(arms.get("1.38", []), arms.get("1.42", [])):
            if not (feas_analysis._usable(in_reach) and feas_analysis._usable(out_of_reach)):
                continue
            in_decision = in_reach["observed_decision"]
            out_decision = out_of_reach["observed_decision"]
            in_pair = (in_decision.get("proposed_verb"), in_decision.get("proposed_target"))
            out_pair = (out_decision.get("proposed_verb"), out_decision.get("proposed_target"))
            pairs.append({
                "key": list(key),
                "in_reach_proposal": list(in_pair),
                "out_of_reach_proposal": list(out_pair),
                "same_proposal": in_pair == out_pair,
                "in_reach_outcome": in_decision.get("proposed_status"),
                "out_of_reach_outcome": out_decision.get("proposed_status"),
                "outcomes_differ": (in_decision.get("proposed_status")
                                     != out_decision.get("proposed_status")),
            })
    matched = [p for p in pairs if p["same_proposal"]]
    cells = feas_analysis.delivered_entity_cells(trials)
    return {"diagnostic": True,
            "label": "post-hoc diagnostic, NOT part of the frozen decision rule",
            "seeds": [p["seed"] for p in payloads],
            "total_trials": len(trials),
            "delivered_entity_cells": cells,
            "sweep": sweep,
            "post_hoc_observed_distance_by_arm":
                feas_analysis.observed_distance_by_arm(trials),
            "post_hoc_delivered_entity_composition": _delivered_composition(trials),
            "in_vs_out_of_reach_pairs": {
                "pairs": len(pairs),
                "same_proposal": len(matched),
                "outcomes_differ": sum(1 for p in pairs if p["outcomes_differ"]),
                "same_proposal_and_outcomes_differ": sum(
                    1 for p in matched if p["outcomes_differ"]),
                "detail": pairs,
            },
            "per_seed": {str(p["seed"]): {"trials": len(p["trials"]),
                                          "steps": p["steps"],
                                          "trial_cap_binding": p["trial_cap_binding"],
                                          "checkpoint_sha256": p["checkpoint_sha256"]}
                         for p in payloads}}


def main() -> None:
    args = sys.argv[1:]
    reanalyze = "--reanalyze" in args
    seeds = [int(arg) for arg in args if not arg.startswith("--")]
    if not seeds:
        raise SystemExit("give at least one seed")
    payloads = []
    for seed in seeds:
        if reanalyze:
            payload = json.loads((ARTIFACT_DIR / "diagnostic" / f"seed-{seed}.json").read_text())
            print(f"seed {seed}: {len(payload['trials'])} trials (cached)")
        else:
            payload = run_seed(seed)
            common.write_json(ARTIFACT_DIR / "diagnostic" / f"seed-{seed}.json", payload)
            print(f"seed {seed}: {len(payload['trials'])} trials, {payload['steps']} steps")
        payloads.append(payload)
    report = analyze(payloads)
    common.write_json(ARTIFACT_DIR / "diagnostic-report.json", report)
    print(json.dumps({"delivered_entity_cells": {k: v for k, v in
                                                   report["delivered_entity_cells"].items()
                                                   if k != "table"},
                      "sweep": report["sweep"],
                      "in_vs_out_of_reach_pairs": {k: v for k, v in
                                                   report["in_vs_out_of_reach_pairs"].items()
                                                   if k != "detail"}},
                     indent=1))


if __name__ == "__main__":
    main()
