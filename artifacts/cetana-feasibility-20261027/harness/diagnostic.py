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
    return {"diagnostic": True,
            "label": "post-hoc diagnostic, NOT part of the frozen decision rule",
            "seeds": [p["seed"] for p in payloads],
            "total_trials": len(trials),
            "sweep": sweep,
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
    seeds = [int(arg) for arg in sys.argv[1:]]
    if not seeds:
        raise SystemExit("give at least one seed")
    payloads = []
    for seed in seeds:
        payload = run_seed(seed)
        payloads.append(payload)
        common.write_json(ARTIFACT_DIR / "diagnostic" / f"seed-{seed}.json", payload)
        print(f"seed {seed}: {len(payload['trials'])} trials, {payload['steps']} steps")
    report = analyze(payloads)
    common.write_json(ARTIFACT_DIR / "diagnostic-report.json", report)
    print(json.dumps({"sweep": report["sweep"],
                      "in_vs_out_of_reach_pairs": {k: v for k, v in
                                                   report["in_vs_out_of_reach_pairs"].items()
                                                   if k != "detail"}},
                     indent=1))


if __name__ == "__main__":
    main()
