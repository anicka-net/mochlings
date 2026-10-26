"""Collect the decision streams for the cetanā study.

Writes one compact JSON artefact per seed under `trajectories/`, then a combined
`trajectories.json` index. Records are the fields the pre-registered metrics need
(`docs/CETANA-PROTOCOL-20261026.md` §3); simulator-semantic affordance fields are
never copied.

Usage:
    python collect_trajectories.py 42 43          # pilot
    python collect_trajectories.py 50 51 ... 59   # confirmatory
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

TRAJECTORY_DIR = common.ARTIFACT_DIR / "trajectories"
DECISIONS = 200


def compact(record: dict) -> dict:
    """Keep the fields the protocol names, drop the rest of the audit."""
    entities = record["entities"]
    proposed = next((e for e in entities if e["id"] == record["proposed_target"]), None)
    return {
        "t": record["tick"],
        "pv": record["proposed_verb"],
        "pt": record["proposed_target"],
        "ev": record["executed_verb"],
        "et": record["executed_target"],
        "st": record["status"],
        "src": record["source"],
        "reward": record["reward"],
        "nutrition": record["nutrition"],
        "e": record["energy"],
        "h": record["hunger"],
        "f": record["fatigue"],
        "c": record["curiosity"],
        "x": round(float(record["position"].get("x", 0.0)), 3),
        "y": round(float(record["position"].get("y", 0.0)), 3),
        "gate": record["body_gate"],
        "explore": record["exploration_fired"],
        "n_entities": record["entity_count"],
        "pt_cue": None if proposed is None else f"{proposed['shape']}/{proposed['color']}",
        "pt_dist": None if proposed is None else round(float(proposed["distance"]), 3),
        "memory_written": record["memory_written"] is not None,
        "ctx_tokens": record["context_tokens"],
        "bank_size": record["memory_bank_size"],
    }


def collect_seed(seed: int) -> dict:
    session = common.make_session(seed, care_profile=common.BASELINE_PROFILE)
    try:
        birth = common.prepare_family(session)
    except common.ScenarioUnavailable as error:
        return {"seed": seed, "scenario_unavailable": str(error)}
    actors = [a.id for a in session.actors]
    records = common.collect(session, DECISIONS, actors)
    streams = {actor: [compact(r) for r in rows] for actor, rows in records.items()}
    payload = {
        "seed": seed,
        "care_profile": common.BASELINE_PROFILE,
        "decisions": DECISIONS,
        "birth": birth,
        "checkpoint": session.actors[0].cognition.brain.checkpoint_identity,
        "actors": actors,
        "founders": sorted(session.runtime.family.founder_ids),
        "birth_ticks": {a: session.actors[0].cognition.decision_history[0]["tick"]
                        for a in actors[:1]},
        "streams": streams,
    }
    TRAJECTORY_DIR.mkdir(parents=True, exist_ok=True)
    common.write_json(TRAJECTORY_DIR / f"seed-{seed}.json", payload)
    return payload


def main() -> None:
    seeds = [int(arg) for arg in sys.argv[1:]]
    if not seeds:
        raise SystemExit("give at least one seed")
    index = json.loads((TRAJECTORY_DIR / "index.json").read_text()) \
        if (TRAJECTORY_DIR / "index.json").exists() else {}
    for seed in seeds:
        payload = collect_seed(seed)
        if payload.get("scenario_unavailable"):
            index[str(seed)] = {"scenario_unavailable": payload["scenario_unavailable"]}
            print(json.dumps({str(seed): index[str(seed)]}, indent=1))
            continue
        index[str(seed)] = {
            "actors": payload["actors"],
            "decisions": payload["decisions"],
            "birth_tick": payload["birth"]["birth_tick"],
            "gate_active": sum(1 for rows in payload["streams"].values()
                               for r in rows if r["gate"]),
            "exploration_fired": sum(1 for rows in payload["streams"].values()
                                     for r in rows if r["explore"]),
            "total_decisions": sum(len(rows) for rows in payload["streams"].values()),
            "checkpoint": payload["checkpoint"],
        }
        print(json.dumps({str(seed): index[str(seed)]}, indent=1))
    common.write_json(TRAJECTORY_DIR / "index.json", index)


if __name__ == "__main__":
    main()
