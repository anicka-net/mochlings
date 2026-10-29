"""E1b: first-meal contrast harness (one-time meal vs patch vs none).

Preregistered in `docs/FIRST-MEAL-CONTRAST-PROTOCOL-20261028.md`. Unattended:
fixed family preparation, **no caretaker commands**, frozen checkpoint, passive
recorder off (positions and outcomes come from the runtime's own audits).

The three arms share one geometry and differ only in the world's food:

    N  none    no authored food
    O  once    one rooted food entity at the child's feet that never regrows
    R  patch   the same entity, but consumption queues replenishment at its origin

All arms are born at the same offset from the nest, so founders are outside eat
reach of the child's birth spot. The authored food is rooted in both food arms so
a push cannot displace it (and cannot hand it to a founder).

Usage:
    python contrast.py 81 82 --arm O --decisions 1200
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

import funnel  # noqa: E402
from collect import decision_row  # noqa: E402

from mochi.terrarium.day_cycle import CARE_PROFILE_COZY_V2  # noqa: E402
from mochi.terrarium.population import BirthScenario  # noqa: E402
from mochi.terrarium.population_session import PopulationSession  # noqa: E402

HABITAT_PROFILE = "layered_habitat"
STUDY_PROFILE = CARE_PROFILE_COZY_V2
DECISIONS = 1200
WARMUP_STEPS_AFTER_PAIRING = 22
EXPECTED_CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"

#: One geometry for all three arms. The child is born 3.5 m from the nest, so the
#: nearest founders are ~2.2 m away and outside the 1.4 m eat/push reach.
BIRTH_OFFSET = (3.5, 0.0)

ARMS = {
    "N": BirthScenario(name="first-meal-contrast-20261028/N", offset=BIRTH_OFFSET,
                       food="none"),
    "O": BirthScenario(name="first-meal-contrast-20261028/O", offset=BIRTH_OFFSET,
                       food="once", food_offset=(0.0, 0.0), rooted=True),
    "R": BirthScenario(name="first-meal-contrast-20261028/R", offset=BIRTH_OFFSET,
                       food="patch", food_offset=(0.0, 0.0), rooted=True),
}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def make_session(seed: int, arm: str) -> PopulationSession:
    session = PopulationSession(seed=seed, count=2, habitat_profile=HABITAT_PROFILE,
                                family_demo=True, birth_scenario=ARMS[arm])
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
    foods = {}
    for entity_id, entity in session.runtime.habitat.entities.items():
        if entity.entity_type.value != "food":
            continue
        foods[entity_id] = {"x": round(entity.position.x, 4),
                            "y": round(entity.position.y, 4),
                            "nutrition": float(entity.affordances.nutrition),
                            "regrows": bool(entity.regrows),
                            "movable": bool(entity.affordances.is_movable)}
    return {"nest": {"x": round(nest.x, 4), "y": round(nest.y, 4)},
            "actors": actors, "food": foods}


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
    # Minimal read-only capture for the memory counterfactual: only the rows whose
    # retrieved engrams include an eat verb, so the batch/memory payload stays small.
    captures: List[Dict[str, Any]] = []
    for _ in range(decisions):
        session.step(force_step=True)
        for actor_id, audit in session.runtime.last_step_audits.items():
            streams.setdefault(actor_id, []).append(decision_row(audit))
            inputs = audit.get("model_inputs") or {}
            retrieved = inputs.get("memories_retrieved") or []
            proposed_verb = str((audit.get("proposed_action") or {}).get("verb") or "").lower()
            # Protocol §5: "every later eat decision that retrieved at least one eat
            # engram". The child only — that is the subject of the study — and only
            # eat decisions, which keeps the payload small.
            if actor_id not in child_ids or proposed_verb != "eat":
                continue
            if not any(str((m.get("content") or {}).get("action_verb") or "").lower() == "eat"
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
        "child_ids": preparation["child_ids"],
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
    arm = "O"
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
    if arm not in ARMS:
        raise SystemExit(f"arm must be one of {sorted(ARMS)}")
    seeds = [int(arg) for arg in args if not arg.startswith("--")]
    if not seeds:
        raise SystemExit("give at least one seed")
    for seed in seeds:
        payload = run_seed(seed, arm, decisions)
        write_json(out_dir / "traces" / f"arm-{arm}" / f"seed-{seed}.json", payload)
        child = payload["child_ids"][0]
        rows = payload["streams"][child]
        meals = sum(1 for r in rows
                    if r.get("src") == "controller" and r.get("ev") == "eat"
                    and r.get("st") == "success" and float(r.get("nutrition") or 0) > 0)
        print(f"seed {seed} arm {arm}: {len(rows)} rows, {meals} child meals")


if __name__ == "__main__":
    main()
