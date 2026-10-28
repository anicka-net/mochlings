"""Observational ecology run: where do feeding places actually form?

Unattended, passive. Drives the existing frozen family scenario exactly like the
hungry-Mochling studies (fixed preparation, no caretaker commands) with the
passive spatial-history recorder switched on, then writes the history sidecar.

The recorder reads audits the runtime already produced. It cannot change a
decision; `tests/terrarium/test_spatial_history.py` asserts decision-equivalence
with recording on and off.

Usage:
    python ecology.py 81 82 83 --decisions 600
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO / "artifacts" / "hungry-mochling-20261027" / "harness"))

from mochi.terrarium.day_cycle import CARE_PROFILE_COZY_V2  # noqa: E402
from mochi.terrarium.population_session import PopulationSession  # noqa: E402

HABITAT_PROFILE = "layered_habitat"
STUDY_PROFILE = CARE_PROFILE_COZY_V2
DECISIONS = 600
WARMUP_STEPS_AFTER_PAIRING = 22
EXPECTED_CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def make_session(seed: int) -> PopulationSession:
    session = PopulationSession(seed=seed, count=2, habitat_profile=HABITAT_PROFILE,
                                family_demo=True, record_history=True)
    session.runtime.family.care_profile = STUDY_PROFILE
    return session


def prepare_family(session: PopulationSession) -> Dict[str, Any]:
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
    for _ in range(WARMUP_STEPS_AFTER_PAIRING):
        cmd("step")
        child_ticks = [audit["tick"]
                       for actor_id, audit in session.runtime.last_step_audits.items()
                       if actor_id not in founder_ids]
        if child_ticks and birth_tick is None:
            birth_tick = min(child_ticks)
    cmd("resume")
    child_ids = [a.id for a in session.actors if a.id not in founder_ids]
    assert child_ids and birth_tick is not None
    return {"birth_tick": birth_tick, "child_ids": child_ids,
            "founder_ids": sorted(founder_ids), "commands": commands}


def initial_food(session: PopulationSession) -> Dict[str, Dict[str, Any]]:
    """Food that existed before the first recorded decision (authored/spawned)."""
    audits = session.runtime.last_step_audits
    if not audits:
        return {}
    world = (audits[next(iter(audits))].get("world_state") or {})
    entities = world.get("entities") or {}
    nest = world.get("nest_pos") or {}
    out = {}
    for entity_id, entity in entities.items():
        if entity.get("entity_type") != "food":
            continue
        position = entity.get("position") or {}
        out[entity_id] = {
            "x": round(float(position.get("x") or 0.0), 4),
            "y": round(float(position.get("y") or 0.0), 4),
            "nutrition": float((entity.get("affordances") or {}).get("nutrition") or 0.0),
        }
    return {"nest": {"x": round(float(nest.get("x") or 0.0), 4),
                     "y": round(float(nest.get("y") or 0.0), 4)},
            "food": out}


def run_seed(seed: int, decisions: int = DECISIONS) -> Dict[str, Any]:
    session = make_session(seed)
    preparation = prepare_family(session)
    initial = initial_food(session)
    identity = {}
    for audit in session.runtime.last_step_audits.values():
        identity = (audit.get("model_inputs") or {}).get("checkpoint_identity") or {}
    assert identity.get("sha256") == EXPECTED_CHECKPOINT, identity
    for _ in range(decisions):
        session.step(force_step=True)
    snapshot = session.history_snapshot()
    return {
        "seed": seed,
        "checkpoint": identity,
        "care_profile": STUDY_PROFILE,
        "habitat_profile": HABITAT_PROFILE,
        "decisions": decisions,
        "birth_tick": preparation["birth_tick"],
        "child_ids": preparation["child_ids"],
        "founder_ids": preparation["founder_ids"],
        "commands": preparation["commands"],
        "initial": initial,
        "snapshot": snapshot,
        "history": session.history.to_dict(),
        "final_player_seq": session.last_applied_player_seq,
    }


def main() -> None:
    args = sys.argv[1:]
    decisions = DECISIONS
    out_dir = ARTIFACT_DIR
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
        payload = run_seed(seed, decisions)
        write_json(out_dir / "runs" / f"seed-{seed}.json", payload)
        window = payload["snapshot"]["window"]
        print(f"seed {seed}: {window['events_recorded']} events "
              f"(dropped {window['events_dropped']}), ticks "
              f"{window['first_tick']}-{window['last_tick']}")


if __name__ == "__main__":
    main()
