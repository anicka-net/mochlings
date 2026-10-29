"""X': will a newborn approach food that began beyond eating reach? Collection harness.

Preregistered in `docs/ARM-X-PRIME-PROTOCOL-20261028.md`. Self-contained: it copies the
pure analysis helpers it needs and drives the frozen runtime exactly as a player would,
then sends nothing at all.

Two arms, one geometry:

    N  none    no authored food (matched control)
    X  once    one ordinary, edible, non-regrowing, rooted food entity 1.6 m from the
               child's birth point -- 0.2 m beyond the 1.4 m eat reach

No caretaker commands, no forced movement, no memory or reward injection, frozen
checkpoint, `cozy-v2` care profile.

Usage:
    python collect.py --preflight 141 142 143 144 145 146 147 148
    python collect.py --arm X --decisions 600 141 142 143 144 145 146 147 148
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))

import funnel  # noqa: E402

from mochi.core.geometry import Vec2D  # noqa: E402
from mochi.terrarium.day_cycle import CARE_PROFILE_COZY_V2  # noqa: E402
from mochi.terrarium.population import BirthScenario  # noqa: E402
from mochi.terrarium.population_session import PopulationSession  # noqa: E402

HABITAT_PROFILE = "layered_habitat"
STUDY_PROFILE = CARE_PROFILE_COZY_V2
DECISIONS = 600
WARMUP_STEPS_AFTER_PAIRING = 22
CONTACT_THRESHOLD = 0.25
EAT_REACH = 1.4
AUTHORED_ID = "arm_x_prime_food_1"
EXPECTED_CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"

BIRTH_OFFSET = (3.5, 0.0)
FOOD_OFFSET = (1.6, 0.0)

ARMS = {
    "N": BirthScenario(name="arm-x-prime-20261028/N", offset=BIRTH_OFFSET, food="none"),
    "X": BirthScenario(name="arm-x-prime-20261028/X", offset=BIRTH_OFFSET, food="once",
                       food_offset=FOOD_OFFSET, rooted=True,
                       entity_prefix="arm_x_prime_food_"),
}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def _distance(a: Dict[str, float], b: Dict[str, float]) -> Optional[float]:
    if not a or not b:
        return None
    return math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))


def _segment_distance(point: Tuple[float, float], a: Tuple[float, float],
                      b: Tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    px, py = point
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


# ---------------------------------------------------------------------------
# one decision row (kept identical in spirit to the E1b harness, plus the
# authored-target distance and the perception slot rank X' needs)
# ---------------------------------------------------------------------------

def decision_row(audit: Dict[str, Any]) -> Dict[str, Any]:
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
    perceived_ids = [e.get("id") for e in perceived]
    perceived_distance = {e.get("id"): float(e.get("distance") or 0.0) for e in perceived}
    slot_rank = perceived_ids.index(AUTHORED_ID) if AUTHORED_ID in perceived_ids else None

    authored = entities.get(AUTHORED_ID) or {}
    d_authored = _distance(position, authored.get("position") or {}) if authored else None

    proposed = audit.get("proposed_action") or {}
    executed = audit.get("executed_action") or {}
    outcome = audit.get("outcome") or {}
    deltas = outcome.get("deltas") or {}
    body = audit.get("body_state") or {}
    telemetry = (audit.get("model_inputs") or {}).get("selection_telemetry") or {}
    gates = audit.get("body_gates") or {}
    retrieved = (audit.get("model_inputs") or {}).get("memories_retrieved") or []

    gate = None
    if (gates.get("exhaustion") or {}).get("active"):
        gate = "exhaustion"
    elif (gates.get("fatigue_rest") or {}).get("active"):
        gate = "fatigue_rest"
    elif executed.get("source") == "family":
        gate = "ceremony"

    mem_eat_pos = mem_eat_fail = 0
    retrieved_eat_positive = []
    for entry in retrieved:
        content = entry.get("content") or {}
        if str(content.get("action_verb") or "").lower() != "eat":
            continue
        reward = float((content.get("outcome_delta") or {}).get("reward") or 0.0)
        if reward > 0.0:
            mem_eat_pos += 1
            retrieved_eat_positive.append({"reward": reward,
                                           "target": content.get("target_id")})
        else:
            mem_eat_fail += 1

    mask = telemetry.get("valid_verb_mask") or {}
    post = telemetry.get("post_mask_verb_probs") or {}
    raw = telemetry.get("raw_verb_probs") or {}

    return {
        "t": audit["tick"],
        "a": actor_id,
        "d_authored": round(d_authored, 4) if d_authored is not None else None,
        "d_food": round(d_food, 4) if d_food is not None else None,
        "perceived_authored": AUTHORED_ID in perceived_ids,
        "slot_rank": slot_rank,
        "slot_distance": round(perceived_distance[AUTHORED_ID], 4)
        if AUTHORED_ID in perceived_distance else None,
        "pv": proposed.get("verb"),
        "pt": proposed.get("target_id"),
        "pv_prob": round(float((raw.get(proposed.get("verb")) or 0.0)), 6),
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
        "raw_verb_probs": raw,
        "post_mask_verb_probs": post,
        "approach_masked": bool(mask.get("approach") is False),
        "explore": bool(telemetry.get("exploration_fired", False)),
        "mem_count": len(retrieved),
        "mem_eat_pos": mem_eat_pos,
        "mem_eat_fail": mem_eat_fail,
        "retrieved_eat_positive": retrieved_eat_positive,
        "n_entities": len(entities),
        "caretaker_seq": ((world.get("caretaker") or {}).get("last_applied_player_seq")),
    }


# ---------------------------------------------------------------------------
# preparation and world construction
# ---------------------------------------------------------------------------

def make_session(seed: int, arm: str) -> PopulationSession:
    session = PopulationSession(seed=seed, count=2, habitat_profile=HABITAT_PROFILE,
                                family_demo=True, birth_scenario=ARMS[arm])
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
        ack = session.dispatch_command(dict(command=name, player_seq=seq, **fields))
        commands.append({"command": name, "fields": fields, "status": ack.get("status")})
        assert ack.get("status") == "ok", (name, ack)

    cmd("pause")
    cmd("step")
    cmd("step")
    cmd("pair_mochlings", parent_a="mochi-1", parent_b="mochi-2")
    founder_ids = set(session.runtime.family.founder_ids)
    birth_tick = None
    preparation_streams: Dict[str, List[Dict[str, Any]]] = {}
    for _ in range(WARMUP_STEPS_AFTER_PAIRING):
        cmd("step")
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
    assert child_ids and birth_tick is not None
    return {"birth_tick": birth_tick, "child_ids": child_ids,
            "founder_ids": sorted(founder_ids), "commands": commands,
            "preparation_streams": preparation_streams}


def geometry(session: PopulationSession) -> Dict[str, Any]:
    """Record the settled birth geometry: child, founders, nest and authored food."""
    nest = session.runtime.habitat.nest_pos
    actors = {a.id: {"x": round(a.state.position.x, 4), "y": round(a.state.position.y, 4)}
              for a in session.runtime.actors}
    entities = {}
    for entity_id, entity in session.runtime.habitat.entities.items():
        entities[entity_id] = {
            "x": round(entity.position.x, 4), "y": round(entity.position.y, 4),
            "type": entity.entity_type.value,
            "shape": entity.shape.value, "color": entity.color.value,
            "nutrition": float(entity.affordances.nutrition),
            "edible": bool(entity.affordances.is_edible),
            "movable": bool(entity.affordances.is_movable),
            "regrows": bool(entity.regrows)}
    return {"nest": {"x": round(nest.x, 4), "y": round(nest.y, 4)},
            "actors": actors, "entities": entities}


# ---------------------------------------------------------------------------
# preflight: geometry and instrumentation audit (no outcomes examined)
# ---------------------------------------------------------------------------

def preflight(seed: int) -> Dict[str, Any]:
    """Check the declared geometry on the child's first decision only.

    Protocol §4. This inspects distance, perception, reachability and the absence of
    an obstacle on the segment; it does not look at meals, later behaviour or any
    outcome measure, so it cannot be used to pick a better seed.
    """
    session = make_session(seed, "X")
    preparation = prepare_family(session)
    child = preparation["child_ids"][0]
    first = preparation["preparation_streams"][child][0]
    found_first = {fid: preparation["preparation_streams"][fid][0]
                   for fid in preparation["founder_ids"]
                   if fid in preparation["preparation_streams"]}
    geo = geometry(session)
    world = session.runtime.habitat

    authored = geo["entities"].get(AUTHORED_ID)
    failures: List[str] = []
    if authored is None:
        failures.append("authored entity missing")
    else:
        if authored["type"] != "food":
            failures.append(f"authored entity type {authored['type']}")
        if not authored["edible"]:
            failures.append("authored entity not edible")
        if abs(authored["nutrition"] - 0.40) > 1e-6:
            failures.append(f"nutrition {authored['nutrition']}")
        if authored["regrows"]:
            failures.append("authored entity regrows")
        if authored["movable"]:
            failures.append("authored entity movable")
    if first["d_authored"] is None or float(first["d_authored"]) <= EAT_REACH:
        failures.append(f"distance {first['d_authored']} not beyond eat reach")
    if not first["perceived_authored"]:
        failures.append("authored food not perceived at the first decision")

    child_pos = (geo["actors"][child]["x"], geo["actors"][child]["y"])
    food_pos = (authored["x"], authored["y"]) if authored else None
    path = []
    if food_pos is not None and world.topology is not None:
        path = world.topology.find_path(Vec2D(*child_pos), Vec2D(*food_pos))
        if not path:
            failures.append("no topology path from child to food")

    blockers = []
    if food_pos is not None:
        for entity_id, entity in geo["entities"].items():
            if entity["type"] not in ("obstacle", "toy"):
                continue
            gap = _segment_distance((entity["x"], entity["y"]), child_pos, food_pos)
            if gap < 0.2:
                blockers.append({"id": entity_id, "gap_m": round(gap, 4)})
    if blockers:
        failures.append("obstacle within 0.2 m of the child->food segment")

    founders_to_food = {}
    for fid, row in found_first.items():
        distance = _distance({"x": row["x"], "y": row["y"]},
                             {"x": food_pos[0], "y": food_pos[1]}) if food_pos else None
        founders_to_food[fid] = round(distance, 4) if distance is not None else None
    founders_in_reach = [fid for fid, d in founders_to_food.items()
                         if d is not None and d <= EAT_REACH]

    # Did any founder eat the authored berry before the child's first decision?
    founder_ate_authored = [
        {"founder": fid, "t": row["t"]}
        for fid, rows in preparation["preparation_streams"].items()
        if fid in preparation["founder_ids"]
        for row in rows
        if row["ev"] == "eat" and row["et"] == AUTHORED_ID and row["st"] == "success"]

    return {
        "seed": seed,
        "child": child,
        "birth_tick": preparation["birth_tick"],
        "first_child_tick": first["t"],
        "child_to_authored_m": first["d_authored"],
        "perceived_authored": first["perceived_authored"],
        "slot_rank": first["slot_rank"],
        "slot_distance_m": first["slot_distance"],
        "child_raw_verb_probs": first["raw_verb_probs"],
        "child_post_mask_verb_probs": first["post_mask_verb_probs"],
        "child_approach_masked": first["approach_masked"],
        "child_proposed": {"verb": first["pv"], "target": first["pt"]},
        "path_waypoints": len(path),
        "blocking_entities": blockers,
        "founders_to_food_m": founders_to_food,
        "founders_in_eat_reach": founders_in_reach,
        "founder_ate_authored_before_child": founder_ate_authored,
        "authored_entity": authored,
        "child_position": list(child_pos),
        "failures": failures,
        "passed": not failures,
    }


# ---------------------------------------------------------------------------
# outcome run
# ---------------------------------------------------------------------------

def run_seed(seed: int, arm: str, decisions: int = DECISIONS) -> Dict[str, Any]:
    session = make_session(seed, arm)
    preparation = prepare_family(session)
    identity = {}
    for audit in session.runtime.last_step_audits.values():
        identity = (audit.get("model_inputs") or {}).get("checkpoint_identity") or {}
    assert identity.get("sha256") == EXPECTED_CHECKPOINT, identity
    birth_geometry = geometry(session)
    child_ids = preparation["child_ids"]

    streams: Dict[str, List[Dict[str, Any]]] = {}
    captures: List[Dict[str, Any]] = []
    for _ in range(decisions):
        session.step(force_step=True)
        for actor_id, audit in session.runtime.last_step_audits.items():
            streams.setdefault(actor_id, []).append(decision_row(audit))
            inputs = audit.get("model_inputs") or {}
            retrieved = inputs.get("memories_retrieved") or []
            proposed_verb = str((audit.get("proposed_action") or {}).get("verb") or "").lower()
            if actor_id not in child_ids or proposed_verb != "eat":
                continue
            if not any(str((m.get("content") or {}).get("action_verb") or "").lower() == "eat"
                       and float((m.get("content") or {}).get("outcome_delta", {}).get("reward") or 0.0) > 0.0
                       for m in retrieved):
                continue
            captures.append({"t": audit["tick"], "a": actor_id,
                             "batch": inputs.get("encoded_sensory_batch"),
                             "memories": retrieved,
                             "recorded_raw": (inputs.get("selection_telemetry") or {}).get("raw_verb_probs") or {}})

    episodes = {actor_id: funnel.exhaustion_episodes(records)
                for actor_id, records in streams.items()}
    return {
        "seed": seed,
        "arm": arm,
        "scenario": ARMS[arm].name,
        "checkpoint": identity,
        "care_profile": STUDY_PROFILE,
        "habitat_profile": HABITAT_PROFILE,
        "decisions": decisions,
        "birth_tick": preparation["birth_tick"],
        "preparation_streams": preparation["preparation_streams"],
        "child_ids": child_ids,
        "founder_ids": preparation["founder_ids"],
        "commands": preparation["commands"],
        "birth_geometry": birth_geometry,
        "streams": streams,
        "exhaustion_episodes": episodes,
        "captures": captures,
        "final_player_seq": session.last_applied_player_seq,
    }


def main() -> None:
    args = sys.argv[1:]
    decisions = DECISIONS
    out_dir = ARTIFACT_DIR
    arm = "X"
    preflight_only = False
    for flag, cast in (("--decisions", int), ("--out", str), ("--arm", str)):
        if flag in args:
            index = args.index(flag)
            value = cast(args[index + 1])
            del args[index:index + 2]
            if flag == "--decisions":
                decisions = value
            elif flag == "--out":
                out_dir = Path(value).resolve()
            else:
                arm = value
    if "--preflight" in args:
        args.remove("--preflight")
        preflight_only = True
    seeds = [int(arg) for arg in args if not arg.startswith("--")]
    if not seeds:
        raise SystemExit("give at least one seed")

    if preflight_only:
        rows = [preflight(seed) for seed in seeds]
        write_json(out_dir / "preflight.json", {"rows": rows})
        for row in rows:
            print(f"seed {row['seed']}: passed={row['passed']} d={row['child_to_authored_m']} "
                  f"perceived={row['perceived_authored']} rank={row['slot_rank']} "
                  f"failures={row['failures']}")
        return

    if arm not in ARMS:
        raise SystemExit(f"arm must be one of {sorted(ARMS)}")
    for seed in seeds:
        payload = run_seed(seed, arm, decisions)
        write_json(out_dir / "traces" / f"arm-{arm}" / f"seed-{seed}.json", payload)
        child = payload["child_ids"][0]
        rows = payload["streams"][child]
        meals = sum(1 for r in rows
                    if r.get("src") == "controller" and r.get("ev") == "eat"
                    and r.get("st") == "success" and float(r.get("nutrition") or 0) > 0)
        authored_meals = sum(1 for r in rows
                             if r.get("src") == "controller" and r.get("ev") == "eat"
                             and r.get("et") == AUTHORED_ID
                             and r.get("st") == "success" and float(r.get("nutrition") or 0) > 0)
        print(f"seed {seed} arm {arm}: {len(rows)} rows, {meals} child meals, "
              f"{authored_meals} on the authored food")


if __name__ == "__main__":
    main()
