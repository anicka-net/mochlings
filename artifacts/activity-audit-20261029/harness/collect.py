"""Unattended activity-audit collection run (2026-10-29).

Copied unchanged from artifacts/hungry-mochling-20261027/harness/collect.py so this
artifact is self-contained; the only edits are DECISIONS and the docstring.

Original docstring: unattended hungry-Mochling collection run (research-only).

Drives the existing frozen runtime exactly as a player would: the fixed family
preparation sequence, then **no caretaker commands at all**. Records the audit
the runtime already produces and adds no instrumentation to the organism.

Usage:
    python collect.py 81 82 ...            # run the pre-declared seeds
    python collect.py 81 --decisions 500   # single seed, explicit length
    python collect.py 86 --decisions 1500 --out ../other-artifact-dir
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "cetana-20261026" / "harness"))

import funnel  # noqa: E402

from mochi.terrarium.day_cycle import CARE_PROFILE_COZY_V2  # noqa: E402
from mochi.terrarium.population_session import PopulationSession  # noqa: E402

HABITAT_PROFILE = "layered_habitat"
STUDY_PROFILE = CARE_PROFILE_COZY_V2
DECISIONS = 1200
WARMUP_STEPS_AFTER_PAIRING = 22
CONTACT_THRESHOLD = 0.25
EXPECTED_CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def _distance(a: Dict[str, float], b: Dict[str, float]) -> float | None:
    if not a or not b:
        return None
    return ((float(a["x"]) - float(b["x"])) ** 2 + (float(a["y"]) - float(b["y"])) ** 2) ** 0.5


def make_session(seed: int, starter_food: bool = False) -> PopulationSession:
    session = PopulationSession(seed=seed, count=2, habitat_profile=HABITAT_PROFILE,
                                family_demo=True, starter_food=starter_food)
    session.runtime.family.care_profile = STUDY_PROFILE
    assert session.runtime.family.care_profile == STUDY_PROFILE
    return session


def prepare_family(session: PopulationSession) -> Dict[str, Any]:
    """The authored family preparation: pause, settle, pair, wait for the child."""
    seq = session.last_applied_player_seq
    commands: List[Dict[str, Any]] = []

    def cmd(name: str, **fields: Any) -> None:
        nonlocal seq
        seq += 1
        payload = dict(command=name, player_seq=seq, **fields)
        ack = session.dispatch_command(payload)
        commands.append({"command": name, "fields": fields, "status": ack.get("status")})
        assert ack.get("status") == "ok", (name, ack)

    cmd("pause")
    for _ in range(2):
        cmd("step")
    cmd("pair_mochlings", parent_a="mochi-1", parent_b="mochi-2")

    # The child is created a few steps AFTER the pair command, not at the end of the
    # warm-up. Record the tick it actually appears and keep every preparation decision
    # from that tick on, so a claim about "the newborn's first decision" is supported by
    # the recorded stream rather than by the first decision that happens to be collected.
    founder_ids = set(session.runtime.family.founder_ids)
    preparation_streams: Dict[str, List[Dict[str, Any]]] = {}
    birth_tick = None
    for _ in range(WARMUP_STEPS_AFTER_PAIRING):
        cmd("step")
        # The audit's `tick` is the decision's own tick (the pre-action world tick), so
        # the first child audit is the child's first decision. The child can appear in
        # `session.actors` one step before it has an audit of its own.
        child_ticks = [audit["tick"]
                       for actor_id, audit in session.runtime.last_step_audits.items()
                       if actor_id not in founder_ids]
        if child_ticks and birth_tick is None:
            birth_tick = min(child_ticks)
        if birth_tick is not None:
            for actor_id, audit in session.runtime.last_step_audits.items():
                preparation_streams.setdefault(actor_id, []).append(decision_row(audit))
    cmd("resume")
    child_ids = [a.id for a in session.actors if a.id not in founder_ids]
    assert child_ids, "the paired founders produced no child"
    assert birth_tick is not None, "the child never appeared during preparation"
    return {"birth_tick": birth_tick, "child_ids": child_ids,
            "founder_ids": sorted(founder_ids),
            "commands": commands,
            "preparation_streams": preparation_streams}


def decision_row(audit: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten one audited decision. Simulator truth stays in dedicated fields."""
    actor_id = audit["mochling_id"]
    world = audit["world_state"]
    entities = world.get("entities") or {}
    actor_world = (world.get("actors") or {}).get(actor_id) or {}
    position = actor_world.get("position") or {}
    foods = funnel.food_truth(entities)

    edible = []
    for eid, food in foods.items():
        distance = _distance(position, food["position"])
        if distance is not None:
            edible.append({"id": eid, "distance": round(distance, 4),
                           "nutrition": food["nutrition"]})
    edible.sort(key=lambda item: item["distance"])
    d_food = edible[0]["distance"] if edible else None

    observation = audit.get("observation") or {}
    perceived = observation.get("perceived_entities") or []
    perceived_edible = [e["id"] for e in perceived if e.get("id") in foods]
    perceived_distance = {e["id"]: float(e.get("distance") or 0.0) for e in perceived}

    nearest_id, nearest_dist = None, None
    for entity in perceived:
        distance = float(entity.get("distance") or 0.0)
        if nearest_dist is None or distance < nearest_dist:
            nearest_id, nearest_dist = entity.get("id"), distance
    contact_id = nearest_id if (nearest_dist is not None and nearest_dist <= 0.25) else None
    # Food contact must be derived from the food distance itself: a peer standing at
    # 0.10 m hides a berry at 0.20 m from `nearest_id`, and the two conditions are
    # different questions (`contact_id` stays as the nearest-entity diagnostic).
    contact_is_food = d_food is not None and float(d_food) <= CONTACT_THRESHOLD

    proposed = audit.get("proposed_action") or {}
    executed = audit.get("executed_action") or {}
    outcome = audit.get("outcome") or {}
    deltas = outcome.get("deltas") or {}
    body = audit.get("body_state") or {}
    telemetry = (audit.get("model_inputs") or {}).get("selection_telemetry") or {}
    gates = audit.get("body_gates") or {}

    gate = None
    if (gates.get("exhaustion") or {}).get("active"):
        gate = "exhaustion"
    elif (gates.get("fatigue_rest") or {}).get("active"):
        gate = "fatigue_rest"
    elif executed.get("source") == "family":
        gate = "ceremony"

    # Memory valence: what the retrieved engrams say about this verb.
    retrieved = (audit.get("model_inputs") or {}).get("memories_retrieved") or []
    mem_eat_pos = mem_eat_fail = 0
    for entry in retrieved:
        content = entry.get("content") or {}
        if str(content.get("action_verb") or "").lower() != "eat":
            continue
        reward = float((content.get("outcome_delta") or {}).get("reward") or 0.0)
        if reward > 0.0:
            mem_eat_pos += 1
        else:
            mem_eat_fail += 1

    working = (observation.get("working_state") or {})
    food_slot = None
    for entity in perceived:
        if entity.get("id") in foods:
            food_slot = {"shape": entity.get("shape"), "color": entity.get("color"),
                         "distance": round(float(entity.get("distance") or 0.0), 4),
                         "rel_x": round(float(entity.get("rel_x") or 0.0), 4),
                         "rel_y": round(float(entity.get("rel_y") or 0.0), 4)}
            break

    proposed_target = proposed.get("target_id")
    return {
        "t": audit["tick"],
        "a": actor_id,
        "edible": edible,
        "perceived_edible": perceived_edible,
        "nearest_id": nearest_id,
        "nearest_dist": round(nearest_dist, 4) if nearest_dist is not None else None,
        "contact_id": contact_id,
        "contact_dist": round(nearest_dist, 4) if nearest_dist is not None else None,
        "d_food": round(d_food, 4) if d_food is not None else None,
        "contact_is_food": contact_is_food,
        "pv": proposed.get("verb"),
        "pt": proposed_target,
        "pt_dist": round(perceived_distance[proposed_target], 4)
        if proposed_target in perceived_distance else None,
        "pt_edible": proposed_target in foods,
        "ev": executed.get("verb"),
        "et": executed.get("target_id"),
        "st": executed.get("status"),
        "src": executed.get("source"),
        "nutrition": round(float(outcome.get("nutrition_gained") or 0.0), 6),
        "reward": round(float(outcome.get("reward") or 0.0), 6),
        "energy": round(float(body.get("energy") or 0.0), 6),
        "hunger": round(float(body.get("hunger") or 0.0), 6),
        "fatigue": round(float(body.get("fatigue") or 0.0), 6),
        "curiosity": round(float(body.get("curiosity") or 0.0), 6),
        "deltas": {"delta_energy_expense": round(float(deltas.get("delta_energy_expense") or 0.0), 6),
                   "delta_energy": round(float(deltas.get("delta_energy") or 0.0), 6),
                   "delta_energy_recovery": round(float(deltas.get("delta_energy_recovery") or 0.0), 6)},
        "gate": gate,
        "x": round(float(position.get("x") or 0.0), 4),
        "y": round(float(position.get("y") or 0.0), 4),
        "motor": actor_world.get("motor_mode"),
        "mtarget": actor_world.get("motor_target_id"),
        "raw_verb_probs": telemetry.get("raw_verb_probs") or {},
        "post_mask_verb_probs": telemetry.get("post_mask_verb_probs") or {},
        "mask": telemetry.get("valid_verb_mask") or {},
        "explore": bool(telemetry.get("exploration_fired", False)),
        "world_edible": [{k: item[k] for k in ("id", "distance")} for item in edible],
        "mem_count": len(retrieved),
        "mem_eat_pos": mem_eat_pos,
        "mem_eat_fail": mem_eat_fail,
        "working": {key: working.get(key) for key in
                    ("last_action", "last_target_shape", "last_target_color",
                     "last_outcome_status", "ticks_since_action",
                     "recently_inspected", "contact_state")},
        "food_slot": food_slot,
        "n_entities": len(entities),
        "caretaker_seq": ((world.get("caretaker") or {}).get("last_applied_player_seq")),
    }


def run_seed(seed: int, decisions: int = DECISIONS,
             starter_food: bool = False) -> Dict[str, Any]:
    session = make_session(seed, starter_food=starter_food)
    preparation = prepare_family(session)

    audits_first = session.runtime.last_step_audits
    identity = {}
    for audit in audits_first.values():
        identity = (audit.get("model_inputs") or {}).get("checkpoint_identity") or {}
    assert identity.get("sha256") == EXPECTED_CHECKPOINT, identity

    streams: Dict[str, List[Dict[str, Any]]] = {}
    for _ in range(decisions):
        session.step(force_step=True)
        for actor_id, audit in session.runtime.last_step_audits.items():
            streams.setdefault(actor_id, []).append(decision_row(audit))

    identity_end = {}
    for audit in session.runtime.last_step_audits.values():
        identity_end = (audit.get("model_inputs") or {}).get("checkpoint_identity") or {}
    assert identity_end.get("sha256") == EXPECTED_CHECKPOINT, identity_end

    episodes = {}
    for actor_id, records in streams.items():
        episodes[actor_id] = funnel.exhaustion_episodes(records)

    payload = {
        "seed": seed,
        "checkpoint": identity,
        "care_profile": STUDY_PROFILE,
        "habitat_profile": HABITAT_PROFILE,
        "starter_food": bool(starter_food),
        "decisions": decisions,
        "birth_tick": preparation["birth_tick"],
        "preparation_streams": preparation["preparation_streams"],
        "child_ids": preparation["child_ids"],
        "founder_ids": preparation["founder_ids"],
        "commands": preparation["commands"],
        "streams": streams,
        "exhaustion_episodes": episodes,
        "final_player_seq": session.last_applied_player_seq,
    }
    return payload


def main() -> None:
    args = sys.argv[1:]
    decisions = DECISIONS
    out_dir = ARTIFACT_DIR
    starter_food = "--starter-food" in args
    if starter_food:
        args.remove("--starter-food")
    for flag, cast in (("--decisions", int), ("--out", str)):
        if flag in args:
            index = args.index(flag)
            value = cast(args[index + 1])
            del args[index:index + 2]
            if flag == "--decisions":
                decisions = value
            else:
                out_dir = Path(value).resolve()
    seeds = [int(arg) for arg in args if not arg.startswith("--")]
    if not seeds:
        raise SystemExit("give at least one seed")
    for seed in seeds:
        payload = run_seed(seed, decisions, starter_food=starter_food)
        write_json(out_dir / "traces" / f"seed-{seed}.json", payload)
        print(f"seed {seed}: {sum(len(v) for v in payload['streams'].values())} decision rows, "
              f"{len(payload['child_ids'])} child, starter_food={starter_food}")


if __name__ == "__main__":
    main()
