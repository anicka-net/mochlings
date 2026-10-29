"""First-meal feasibility pilot driver (predeclared in docs/FIRST-MEAL-PILOT-PROTOCOL-20261027.md).

Drives the frozen family runtime exactly as a player would, with one caretaker action:
a grab-path carry of the nearest food entity, released either at the child's position
(arm A) or at a fixed far point (arm B). Everything the creature does stays its own.

Usage:
    python pilot.py --arm food_at_child --seeds 111 112 ... --decisions 600 --out DIR
    python pilot.py --arm food_elsewhere --seeds 111 ... --decisions 600 --out DIR
    python pilot.py --arm none --seeds 99 --decisions 60 --out /tmp/plumbing   # plumbing only

The `none` arm issues no grab commands at all and exists only for plumbing tests on a seed
outside the pilot set; it is not part of the predeclared design.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "hungry-mochling-20261027" / "harness"))

import collect  # noqa: E402
from collect import decision_row  # noqa: E402

GRID = 5
PILOT_SEEDS = (111, 112, 113, 114, 115, 116, 117, 118)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def far_point(habitat) -> Dict[str, float]:
    """Predeclared rule: the grid point farthest from the nest."""
    nest = habitat.nest_pos
    best = None
    for i in range(GRID):
        for j in range(GRID):
            x = 1.0 + (habitat.width - 2.0) * i / (GRID - 1)
            y = 1.0 + (habitat.height - 2.0) * j / (GRID - 1)
            d = ((x - nest.x) ** 2 + (y - nest.y) ** 2) ** 0.5
            if best is None or d > best[0]:
                best = (d, x, y)
    return {"x": round(best[1], 4), "y": round(best[2], 4), "nest_distance": round(best[0], 4)}


def food_entities(habitat, child) -> List[Tuple[str, float]]:
    """Food entities with their distance to the child, nearest first (ties by id)."""
    out = []
    for eid, ent in habitat.entities.items():
        if getattr(ent, "entity_type", None) is None or ent.entity_type.value != "food":
            continue
        if float(getattr(ent.affordances, "nutrition", 0.0) or 0.0) <= 0.0:
            continue
        d = ent.position.distance_to(child.state.position)
        out.append((eid, float(d)))
    out.sort(key=lambda item: (item[1], item[0]))
    return out


def run_seed(seed: int, arm: str, decisions: int) -> Dict[str, Any]:
    session = collect.make_session(seed)
    preparation = collect.prepare_family(session)
    child_ids = preparation["child_ids"]
    assert len(child_ids) == 1, child_ids
    child_id = child_ids[0]
    runtime = session.runtime
    habitat = runtime.habitat
    child_actor = next(a for a in runtime.actors if a.id == child_id)

    audits_first = session.runtime.last_step_audits
    identity = {}
    for audit in audits_first.values():
        identity = (audit.get("model_inputs") or {}).get("checkpoint_identity") or {}
    assert identity.get("sha256") == collect.EXPECTED_CHECKPOINT, identity

    far = far_point(habitat)
    seq = session.last_applied_player_seq
    interventions: List[Dict[str, Any]] = []

    def cmd(name: str, **fields: Any) -> Dict[str, Any]:
        nonlocal seq
        seq += 1
        ack = session.dispatch_command(dict(command=name, player_seq=seq, **fields))
        return ack

    streams: Dict[str, List[Dict[str, Any]]] = {}
    for step in range(decisions):
        record = {"step": step, "applied": False}
        if arm in ("food_at_child", "food_elsewhere", "move_object_at_child", "food_at_offset"):
            foods = food_entities(habitat, child_actor)
            if foods:
                eid = foods[0][0]
                child_pos = child_actor.state.position
                if arm == "food_at_child":
                    tx, ty = round(child_pos.x, 4), round(child_pos.y, 4)
                elif arm == "food_at_offset":
                    # Same grab path, same seeds, only the release distance differs:
                    # 0.2 m away from the child (still inside the 0.25 m contact band).
                    tx, ty = round(child_pos.x + 0.2, 4), round(child_pos.y, 4)
                elif arm == "move_object_at_child":
                    # Diagnostic (not player-reachable): the entity is moved without the
                    # caretaker's hand ever being at the creature, so food-at-feet and
                    # caretaker-at-feet can be separated.
                    tx, ty = round(child_pos.x, 4), round(child_pos.y, 4)
                else:
                    tx, ty = far["x"], far["y"]
                before = habitat.entities[eid].position
                if arm == "move_object_at_child":
                    acks = [cmd("move_object", entity_id=eid, x=tx, y=ty)]
                else:
                    acks = [cmd("begin_grab", entity_id=eid, x=tx, y=ty),
                            cmd("move_grabbed", entity_id=eid, x=tx, y=ty),
                            cmd("end_grab", entity_id=eid, x=tx, y=ty)]
                record = {"step": step, "applied": True, "entity": eid,
                          "from": {"x": round(before.x, 4), "y": round(before.y, 4)},
                          "to": {"x": tx, "y": ty},
                          "child_at": {"x": round(child_pos.x, 4), "y": round(child_pos.y, 4)},
                          "ack": [a.get("status") for a in acks]}
        session.step(force_step=True)
        for actor_id, audit in session.runtime.last_step_audits.items():
            streams.setdefault(actor_id, []).append(decision_row(audit))
        interventions.append(record)

    identity_end = {}
    for audit in session.runtime.last_step_audits.values():
        identity_end = (audit.get("model_inputs") or {}).get("checkpoint_identity") or {}
    assert identity_end.get("sha256") == collect.EXPECTED_CHECKPOINT, identity_end

    return {
        "seed": seed,
        "arm": arm,
        "checkpoint": identity,
        "care_profile": collect.STUDY_PROFILE,
        "habitat_profile": collect.HABITAT_PROFILE,
        "decisions": decisions,
        "birth_tick": preparation["birth_tick"],
        "preparation_streams": preparation["preparation_streams"],
        "child_ids": child_ids,
        "founder_ids": preparation["founder_ids"],
        "preparation_commands": preparation["commands"],
        "far_point": far,
        "interventions": interventions,
        "streams": streams,
        "final_player_seq": session.last_applied_player_seq,
    }


def main() -> None:
    args = sys.argv[1:]
    arm = "food_at_child"
    decisions = 600
    out_dir = ARTIFACT_DIR
    seeds: List[int] = []
    for flag in ("--arm", "--decisions", "--out"):
        if flag in args:
            index = args.index(flag)
            value = args[index + 1]
            del args[index:index + 2]
            if flag == "--arm":
                arm = value
            elif flag == "--decisions":
                decisions = int(value)
            else:
                out_dir = Path(value).resolve()
    seeds = [int(a) for a in args if not a.startswith("--")]
    if not seeds:
        raise SystemExit("give at least one seed")
    for seed in seeds:
        payload = run_seed(seed, arm, decisions)
        write_json(out_dir / f"{arm}" / f"seed-{seed}.json", payload)
        child = payload["streams"][payload["child_ids"][0]]
        meals = sum(1 for r in child if r["ev"] == "eat" and r["st"] == "success")
        contacts = sum(1 for r in child if r["contact_is_food"] and not r["gate"])
        print(f"{arm} seed {seed}: {meals} meals, {contacts} food-contact opportunities, "
              f"{sum(1 for i in payload['interventions'] if i['applied'])}/{decisions} carry steps applied")


if __name__ == "__main__":
    main()
