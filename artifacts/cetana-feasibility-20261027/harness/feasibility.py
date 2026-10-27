"""Controlled-failure feasibility pilot — runner.

Implements `docs/CETANA-FEASIBILITY-PILOT-PROTOCOL-20261027.md`: a reactive
`move_object` placement of the entity the creature itself just chose, at
`reach ± delta`, with alternating FAIL/SHAM arms and a NOOP control.

The organism is untouched: the frozen `mvp-0.11` checkpoint, its encoder, selector and
action vocabulary are used exactly as shipped. The harness only sends the same player
commands a human could send (`pause`, `step`, `move_object`, `pair_mochlings`), and it
records what the creature proposed and what the world executed.

Usage:
    python feasibility.py 74 75 76 77
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "cetana-20261026" / "harness"))

import feas_analysis  # noqa: E402

import common  # noqa: E402  (the cetanā harness: same session preparation)

DELTA = 0.02
MAX_TRIALS = 120
# Operational guard, not a scientific parameter: if the creature so rarely proposes a
# reach-requiring verb that the opportunity budget cannot be filled, that is itself a
# reportable finding, and the cap keeps one seed's runtime bounded.
MAX_STEPS = 2000
NOOP_TRIALS = 12
REACH_REQUIRING_VERBS = set(feas_analysis.REACH_REQUIRING_VERBS)
MAX_DISTANCE_NORMALISER = 15.0
CHECKPOINT = Path("checkpoints/grounding/childes_mvp011_bridge.pt")


def _checkpoint_hash() -> str | None:
    path = Path(__file__).resolve().parents[3] / CHECKPOINT
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _slots(audit: dict[str, Any]) -> list[dict[str, Any]]:
    """Observable slot table in encoder order (nearest first), nothing semantic."""
    observation = audit["observation"]
    entities = sorted(observation.get("perceived_entities", []),
                      key=lambda e: float(e.get("distance", 0.0)))
    return [{"id": e.get("id"),
             "shape": e.get("shape"),
             "color": e.get("color"),
             "distance": round(float(e.get("distance", 0.0)) / MAX_DISTANCE_NORMALISER, 6),
             "rel_x": round(float(e.get("rel_x", 0.0)) / MAX_DISTANCE_NORMALISER, 6),
             "rel_y": round(float(e.get("rel_y", 0.0)) / MAX_DISTANCE_NORMALISER, 6)}
            for e in entities]


def _body(audit: dict[str, Any]) -> dict[str, float]:
    body = audit["body_state"]
    return {k: round(float(body.get(k, 0.0)), 6)
            for k in ("energy", "hunger", "fatigue", "curiosity")}


def _working(audit: dict[str, Any]) -> dict[str, Any]:
    working = (audit["observation"].get("working_state") or {})
    return {"last_action": working.get("last_action"),
            "last_outcome_status": working.get("last_outcome_status"),
            "ticks_since_action": working.get("ticks_since_action")}


def _decision(audit: dict[str, Any]) -> dict[str, Any]:
    proposal = audit["proposed_action"]
    executed = audit["executed_action"]
    outcome = audit["outcome"]
    return {
        "tick": audit["tick"],
        "proposed_verb": proposal.get("verb"),
        "proposed_target": proposal.get("target_id"),
        "proposed_status": executed.get("status"),
        "executed_verb": executed.get("verb"),
        "executed_target": executed.get("target_id"),
        "execution_source": executed.get("source"),
        "reward": round(float(outcome.get("reward", 0.0)), 6),
        "nutrition": round(float(outcome.get("nutrition_gained", 0.0)), 6),
        "displacement": round(float(outcome.get("displacement", 0.0)), 6),
        "body_gate": bool(
            (audit.get("body_gates") or {}).get("exhaustion", {}).get("active", False)
            or (audit.get("body_gates") or {}).get("fatigue_rest", {}).get("active", False)),
    }


def _sim_truth(habitat, entity_id: str | None) -> dict[str, Any]:
    """Simulator answers, kept as provenance and never read by the analysis."""
    entity = habitat.entities.get(entity_id) if entity_id else None
    if entity is None:
        return {"present": False}
    return {"present": True,
            "entity_type": getattr(getattr(entity, "entity_type", None), "value", None),
            "is_edible": bool(entity.affordances.is_edible),
            "is_movable": bool(entity.affordances.is_movable),
            "radius": float(entity.radius),
            "name": entity.name}


def _bearing_placement(creature_pos, entity_pos, distance: float):
    """Place the entity at `distance` from the creature, on the existing bearing."""
    dx = entity_pos.x - creature_pos.x
    dy = entity_pos.y - creature_pos.y
    norm = (dx * dx + dy * dy) ** 0.5
    if norm < 1e-9:
        dx, dy, norm = 1.0, 0.0, 1.0
    return creature_pos.x + dx / norm * distance, creature_pos.y + dy / norm * distance


def _deliver(session, seq: int, entity_id: str, x: float, y: float) -> dict[str, Any]:
    ack = session.dispatch_command(dict(command="move_object", player_seq=seq,
                                        entity_id=entity_id, x=x, y=y))
    return {"ack_status": ack.get("status"),
            "last_applied_player_seq": ack.get("last_applied_player_seq")}


def _place_to_distance(session, seq: int, entity_id: str, creature_pos, entity_pos,
                       requested: float, *, tolerance: float = 0.01,
                       max_attempts: int = 14) -> dict[str, Any]:
    """Deliver the placement and search for one that lands within `tolerance`.

    The layered habitat settles an entity onto a platform surface, which snaps its y
    coordinate, so requesting a position is not the same as achieving the distance.
    Each attempt is a real player command; the search is bounded and every attempt is
    recorded, and a placement that cannot land within tolerance is reported as a
    delivery failure rather than silently accepted (protocol §5 X4).
    """
    attempts = []
    best = None
    offsets = [0.0]
    for k in range(1, max_attempts // 2 + 1):
        offsets += [0.03 * k, -0.03 * k]
    for offset in offsets:
        distance = requested + offset
        if distance <= 0.05:
            continue
        x, y = _bearing_placement(creature_pos, entity_pos, distance)
        seq += 1
        ack = _deliver(session, seq, entity_id, x, y)
        entity = session.habitat.entities.get(entity_id)
        if entity is None:
            attempts.append({"requested": round(distance, 6), "ack": ack.get("status"),
                             "error": None, "missing_entity": True})
            return {"ack_status": "entity_missing", "error": None,
                    "attempts": attempts, "seq": seq}
        realised = creature_pos.distance_to(entity.position)
        error = abs(realised - requested)
        attempts.append({"requested": round(distance, 6),
                         "ack": ack.get("status"),
                         "realised": round(realised, 6),
                         "error": round(error, 6)})
        if best is None or error < best["error"]:
            best = {"error": error, "realised": realised,
                    "position": [entity.position.x, entity.position.y]}
        if error <= tolerance:
            break
    return {"ack_status": "ok",
            "error": best["error"] if best else None,
            "realised_distance": best["realised"] if best else None,
            "entity_position_after": best["position"] if best else None,
            "attempts": attempts,
            "attempt_count": len(attempts),
            "seq": seq}


def run_seed(seed: int) -> dict[str, Any]:
    session = common.make_session(seed, care_profile=common.BASELINE_PROFILE)
    birth = common.prepare_family(session)
    habitat = session.habitat
    reach_base = float(habitat.reach_distance)
    seq = session.last_applied_player_seq
    checkpoint_hash = _checkpoint_hash()

    trials: list[dict[str, Any]] = []
    noop_trials = 0
    trial_index = 0
    steps = 0

    # A short natural pass in a fresh session of the same seed is the NOOP control's
    # reference distribution (N2): same organism, same seed, no intervention at all.
    natural_session = common.make_session(seed, care_profile=common.BASELINE_PROFILE)
    common.prepare_family(natural_session)
    natural_stream = common.collect(natural_session, 60, None)
    natural_trials = []
    for actor, rows in natural_stream.items():
        for row in rows:
            natural_trials.append({
                "arm": "natural",
                "observed_decision": {"proposed_verb": row["proposed_verb"],
                                      "proposed_status": row["status"]}})

    while len(trials) < MAX_TRIALS and steps < MAX_STEPS:
        steps += 1
        audits = session.runtime.last_step_audits
        candidate = None
        for actor_id, audit in audits.items():
            proposal = audit["proposed_action"]
            verb, target = proposal.get("verb"), proposal.get("target_id")
            if verb not in REACH_REQUIRING_VERBS or target is None:
                continue
            if executed_status_is_body_gate(audit):
                continue   # E1
            if target not in habitat.entities:
                continue   # E2 (entity must exist)
            if abs(float(audit["observation"].get("body_state", {}).get("energy", 1.0))) < 0:
                continue
            candidate = (actor_id, audit, verb, target)
            break
        if candidate is None:
            session.step(force_step=True)
            continue

        actor_id, audit, verb, target = candidate
        entity = habitat.entities[target]
        creature_state = (audit.get("world_state", {}).get("actors") or {}).get(actor_id) or {}
        position = creature_state.get("position") or {}
        creature_pos = _vec(position)
        entity_pos = entity.position
        reach = reach_base + float(entity.radius)
        distance_before = creature_pos.distance_to(entity_pos)

        arm = "fail" if trial_index % 2 == 0 else "sham"
        requested = reach + DELTA if arm == "fail" else reach - DELTA
        new_x, new_y = _bearing_placement(creature_pos, entity_pos, requested)
        if not (0.5 <= new_x <= habitat.width - 0.5 and 0.5 <= new_y <= habitat.height - 0.5):
            # E5: the placement would be clamped, so this trial is not delivered.
            session.step(force_step=True)
            continue

        delivery_result = _place_to_distance(session, seq, target, creature_pos,
                                             entity_pos, requested)
        seq = delivery_result.pop("seq")
        realised = delivery_result.get("realised_distance")
        delivery_ack = {"ack_status": delivery_result["ack_status"]}
        trial = {
            "seed": seed,
            "trial_index": trial_index,
            "actor": actor_id,
            "arm": arm,
            "delta": DELTA,
            "reach": reach,
            "eligibility": {"entity_id": target, "trigger_verb": verb,
                            "trigger_tick": audit["tick"], "body_gate": False},
            "before": {"entity_position": [round(entity_pos.x, 6), round(entity_pos.y, 6)],
                       "creature_position": [round(creature_pos.x, 6), round(creature_pos.y, 6)],
                       "distance": round(distance_before, 6)},
            "requested_distance": round(requested, 6),
            "delivery": {**delivery_ack,
                         **{k: v for k, v in delivery_result.items()
                            if k != "ack_status"},
                         "realised_distance": (round(realised, 6)
                                               if realised is not None else None)},
            "pre_decision": _decision(audit),
            "neural_visible": {"slots": _slots(audit), "body": _body(audit),
                              "working": _working(audit)},
            "sim_truth": _sim_truth(habitat, target),
        }

        session.step(force_step=True)
        audit_t = session.runtime.last_step_audits.get(actor_id)
        if audit_t is None:
            trial["observed_decision"] = {"missing": True}
            trial["next_decision"] = {"missing": True}
        else:
            trial["observed_decision"] = _decision(audit_t)
            trial["observed_decision"]["body_gate"] = executed_status_is_body_gate(audit_t)
            trial["observed_decision"]["neural_visible"] = {
                "slots": _slots(audit_t), "body": _body(audit_t), "working": _working(audit_t)}
            trial["outcome_changed_world"] = (
                trial["observed_decision"].get("proposed_status") == "success"
                and trial["observed_decision"].get("proposed_verb") in REACH_REQUIRING_VERBS)
            session.step(force_step=True)
            audit_next = session.runtime.last_step_audits.get(actor_id)
            trial["next_decision"] = (_decision(audit_next) if audit_next
                                      else {"missing": True})
        trials.append(trial)
        trial_index += 1

    # NOOP arm: same cadence, same bookkeeping, no world edit (N2).
    for _ in range(NOOP_TRIALS):
        audits = session.runtime.last_step_audits
        if not audits:
            session.step(force_step=True)
            continue
        actor_id, audit = next(iter(audits.items()))
        trial = {
            "seed": seed,
            "trial_index": trial_index,
            "actor": actor_id,
            "arm": "noop",
            "delta": DELTA,
            "reach": None,
            "eligibility": {"entity_id": audit["proposed_action"].get("target_id"),
                            "trigger_verb": audit["proposed_action"].get("verb"),
                            "trigger_tick": audit["tick"], "body_gate": False},
            "before": {},
            "requested_distance": None,
            "delivery": {"ack_status": "noop", "error": 0.0},
            "pre_decision": _decision(audit),
            "neural_visible": {"slots": _slots(audit), "body": _body(audit),
                               "working": _working(audit)},
            "sim_truth": _sim_truth(habitat, audit["proposed_action"].get("target_id")),
        }
        session.step(force_step=True)
        audit_t = session.runtime.last_step_audits.get(actor_id)
        trial["observed_decision"] = (_decision(audit_t) if audit_t else {"missing": True})
        trial["observed_decision"]["neural_visible"] = (
            {"slots": _slots(audit_t), "body": _body(audit_t), "working": _working(audit_t)}
            if audit_t else {})
        session.step(force_step=True)
        audit_next = session.runtime.last_step_audits.get(actor_id)
        trial["next_decision"] = (_decision(audit_next) if audit_next
                                  else {"missing": True})
        trials.append(trial)
        trial_index += 1
        noop_trials += 1

    return {"seed": seed,
            "birth": birth,
            "care_profile": common.BASELINE_PROFILE,
            "habitat_profile": common.HABITAT_PROFILE,
            "checkpoint_sha256": checkpoint_hash,
            "delta": DELTA,
            "reach_base": reach_base,
            "trials": trials,
            "natural_trials": natural_trials,
            "noop_trials": noop_trials,
            "steps": steps,
            "step_cap_binding": steps >= MAX_STEPS and len(trials) < MAX_TRIALS}


def executed_status_is_body_gate(audit: dict[str, Any]) -> bool:
    status = (audit.get("executed_action") or {}).get("status")
    return status in feas_analysis.BODY_OVERRIDE_STATUSES


class _Vec:
    def __init__(self, x: float, y: float) -> None:
        self.x = float(x)
        self.y = float(y)

    def distance_to(self, other) -> float:
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5


def _vec(position: dict[str, Any]) -> _Vec:
    return _Vec(position.get("x", 0.0), position.get("y", 0.0))


def analyze(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    trials = [trial for payload in payloads for trial in payload["trials"]]
    natural = [trial for payload in payloads for trial in payload["natural_trials"]]
    delivery = feas_analysis.delivery_stats(trials)
    availability = feas_analysis.verb_availability(trials)
    matching = feas_analysis.matched_pairs(trials)
    support = feas_analysis.outcome_support(trials)
    delta = feas_analysis.input_delta(matching["detail"], trials)
    noop = feas_analysis.noop_comparison(trials, natural)
    rule = feas_analysis.decision_rule(delivery, availability, matching, support, delta)
    per_seed = {}
    for payload in payloads:
        seed_trials = payload["trials"]
        per_seed[str(payload["seed"])] = {
            "trials": len(seed_trials),
            "arms": {arm: sum(1 for t in seed_trials if t["arm"] == arm)
                     for arm in ("fail", "sham", "noop")},
            "reach_requiring_proposals": {
                arm: sum(1 for t in seed_trials
                         if t["arm"] == arm
                         and t["observed_decision"].get("proposed_verb") in REACH_REQUIRING_VERBS)
                for arm in ("fail", "sham")},
            "checkpoint_sha256": payload["checkpoint_sha256"],
            "birth_tick": payload["birth"]["birth_tick"],
        }
    return {"protocol": "docs/CETANA-FEASIBILITY-PILOT-PROTOCOL-20261027.md",
            "seeds": [p["seed"] for p in payloads],
            "total_trials": len(trials),
            "delivery": delivery,
            "verb_availability": availability,
            "matching": {k: v for k, v in matching.items() if k != "detail"},
            "outcome_support": support,
            "input_delta": {k: v for k, v in delta.items() if k != "detail"},
            "noop_control": noop,
            "per_seed": per_seed,
            "decision_rule": rule}


def load_payloads(seeds: list[int]) -> list[dict[str, Any]]:
    """Re-analyse already-generated seed runs without re-simulating them."""
    return [json.loads((ARTIFACT_DIR / "trials" / f"seed-{seed}.json").read_text())
            for seed in seeds]


def main() -> None:
    args = sys.argv[1:]
    reanalyze = "--reanalyze" in args
    seeds = [int(arg) for arg in args if not arg.startswith("--")]
    if not seeds:
        raise SystemExit("give at least one seed")
    if reanalyze:
        payloads = load_payloads(seeds)
        for payload in payloads:
            print(f"seed {payload['seed']}: {len(payload['trials'])} trials (cached)")
    else:
        payloads = []
        for seed in seeds:
            payload = run_seed(seed)
            payloads.append(payload)
            common.write_json(ARTIFACT_DIR / "trials" / f"seed-{seed}.json", payload)
            print(f"seed {seed}: {len(payload['trials'])} trials")
    report = analyze(payloads)
    common.write_json(ARTIFACT_DIR / "feasibility-report.json", report)
    print(json.dumps({k: report[k] for k in
                      ("delivery", "verb_availability", "matching", "outcome_support",
                       "input_delta", "noop_control", "decision_rule")},
                     indent=1))


if __name__ == "__main__":
    main()
