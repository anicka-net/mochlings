"""Live-world collection for the negative-outcome study (preregistered protocol).

Two arms, one variable: the outcome reward *recorded in the engram* of a genuine
`eat -> rejected_not_edible` interaction.

    A  control       engram reward 0.0   (historical rule)
    B  treatment     engram reward -0.50 (research-only option, default off)

Everything else is identical: frozen checkpoint, cozy-v3, layered habitat, the authored
family preparation, then no caretaker command at all.

Rows are the runtime's own audit flattened exactly as the activity audit did
(`collect.decision_row`), plus the truth fields this study needs (perceived entities with
radius and edibility), the engram actually written, and the retrieved engram contents.

Model-input captures (`encoded_sensory_batch` + retrieved engrams) are kept only for rows
that retrieved at least one genuine rejected-eat engram, i.e. exactly the rows the
counterfactual replay needs.

Usage:
    python collect_arms.py 161 --arm A
    python collect_arms.py 161 162 --arm B --decisions 1200
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
REPO = Path("/tmp/wt-main")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ARTIFACT_DIR.parent / "activity-audit-20261029" / "harness"))

import collect  # noqa: E402

from mochi.terrarium.day_cycle import CARE_PROFILE_COZY_V3  # noqa: E402
from mochi.terrarium.population_session import PopulationSession  # noqa: E402

HABITAT_PROFILE = "layered_habitat"
STUDY_PROFILE = CARE_PROFILE_COZY_V3
DECISIONS = 1200
EXPECTED_CHECKPOINT = collect.EXPECTED_CHECKPOINT

#: Preregistered value (docs/NEGATIVE-OUTCOME-PROTOCOL-20261029.md §4), fixed before
#: any arm was run.
TREATMENT_REWARD = -0.50
#: Protocol amendment A1: at most one captured input row per actor per 20-decision
#: block (tick-based, outcome-blind), which bounds the capture payload without
#: selecting rows by result.
CAPTURE_BLOCK = 20
ARMS = {"A": None, "B": TREATMENT_REWARD}


def write_packed(path: Path, payload: Any) -> None:
    """Trace and capture payloads are stored packed (.json.gz), never as plain JSON."""
    import gzip
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(str(path) + ".gz", "wt") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def make_session(seed: int, arm: str) -> PopulationSession:
    session = PopulationSession(
        seed=seed, count=2, habitat_profile=HABITAT_PROFILE, family_demo=True,
        care_profile=STUDY_PROFILE,
        research_rejection_engram_reward=ARMS[arm])
    assert session.runtime.research_rejection_engram_reward == ARMS[arm]
    return session


def perceived_truth(audit: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Perceived entities with the physical facts the opportunity rule needs."""
    world = audit.get("world_state") or {}
    entities = world.get("entities") or {}
    actor = ((world.get("actors") or {}).get(audit["mochling_id"]) or {})
    reach = float((world.get("configuration") or {}).get("reach_distance") or 1.0)
    out = []
    for entity in (audit.get("observation") or {}).get("perceived_entities") or []:
        truth = entities.get(entity.get("id")) or {}
        affordances = truth.get("affordances") or {}
        radius = float(truth.get("radius") or 0.0)
        distance = float(entity.get("distance") or 0.0)
        out.append({
            "id": entity.get("id"),
            "distance": round(distance, 4),
            "radius": round(radius, 4),
            "shape": entity.get("shape"),
            "color": entity.get("color"),
            "edible": bool(affordances.get("is_edible", False)),
            "in_reach": distance <= reach + radius,
        })
    return out


def retrieved_rows(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for entry in entries:
        content = entry.get("content") or {}
        outcome = content.get("outcome_delta") or {}
        out.append({
            "id": entry.get("id"),
            "verb": content.get("action_verb"),
            "target": content.get("target_id"),
            "reward": round(float(outcome.get("reward") or 0.0), 4),
            "status": outcome.get("status"),
            "perceptual_features": content.get("perceptual_features"),
        })
    return out


#: Fields of `collect.decision_row` this study does not use, or that the richer
#: `in_reach`/`retrieved` fields replace. Dropping them keeps the packed trace small
#: without removing anything an analysis step reads.
DROPPED = ("edible", "perceived_edible", "world_edible", "food_slot", "working",
           "n_entities", "deltas", "contact_dist", "nearest_dist")


def slim_row(row: Dict[str, Any]) -> Dict[str, Any]:
    out = {key: value for key, value in row.items() if key not in DROPPED}
    out["n_perceived"] = len(row.get("perceived") or [])
    out["in_reach"] = [{k: e[k] for k in ("id", "distance", "radius", "edible")}
                       for e in row.get("perceived") or [] if e.get("in_reach")]
    out.pop("perceived", None)
    out["retrieved"] = [{k: m[k] for k in ("id", "verb", "target", "reward", "status")}
                        for m in row.get("retrieved") or []]
    return out


def run_seed(seed: int, arm: str, decisions: int = DECISIONS) -> Dict[str, Any]:
    session = make_session(seed, arm)
    preparation = collect.prepare_family(session)
    identity = {}
    for audit in session.runtime.last_step_audits.values():
        identity = (audit.get("model_inputs") or {}).get("checkpoint_identity") or {}
    assert identity.get("sha256") == EXPECTED_CHECKPOINT, identity

    streams: Dict[str, List[Dict[str, Any]]] = {}
    captures: List[Dict[str, Any]] = []
    capture_block: Dict[str, int] = {}
    by_id = {a.id: a for a in session.actors}
    for _ in range(decisions):
        # A write is detected by the bank's monotonic id counter advancing (an insert
        # at capacity evicts first, so `len(bank)` can stay pinned while memories are
        # genuinely still being made).
        before = {a.id: a.cognition.memory_bank._next_id for a in session.actors}
        session.step(force_step=True)
        for actor in session.actors:
            by_id.setdefault(actor.id, actor)
        for actor_id, audit in session.runtime.last_step_audits.items():
            row = collect.decision_row(audit)
            row["perceived"] = perceived_truth(audit)
            inputs = audit.get("model_inputs") or {}
            retrieved = inputs.get("memories_retrieved") or []
            row["retrieved"] = retrieved_rows(retrieved)
            actor = by_id[actor_id]
            written = actor.cognition.last_engram_write
            if written and actor.cognition.memory_bank._next_id > before.get(actor_id, 0):
                row["engram_write"] = dict(written)
            streams.setdefault(actor_id, []).append(slim_row(row))
            # Capture the rows the counterfactual needs: a genuine rejected-eat engram
            # was retrieved this decision. One row per actor per 20-decision block,
            # deterministically (protocol amendment A1) -- the choice depends only on
            # the tick and the actor, never on the outcome, so it cannot select rows by
            # result.
            if (any(m["verb"] == "eat" and m["status"] == "rejected_not_edible"
                    for m in row["retrieved"])
                    and (audit["tick"] // CAPTURE_BLOCK) != capture_block.get(actor_id)):
                capture_block[actor_id] = audit["tick"] // CAPTURE_BLOCK
                captures.append({
                    "t": audit["tick"], "a": actor_id,
                    "batch": inputs.get("encoded_sensory_batch"),
                    "memories": retrieved,
                    "recorded_raw": (inputs.get("selection_telemetry") or {}).get("raw_verb_probs") or {},
                    "recorded_post_mask": (inputs.get("selection_telemetry") or {}).get("post_mask_verb_probs") or {},
                    "recorded_target_probs": (inputs.get("selection_telemetry") or {}).get("target_probabilities") or [],
                    "recorded_selected_verb": (audit.get("proposed_action") or {}).get("verb"),
                    "recorded_selected_target": (audit.get("proposed_action") or {}).get("target_id"),
                })

    identity_end = {}
    for audit in session.runtime.last_step_audits.values():
        identity_end = (audit.get("model_inputs") or {}).get("checkpoint_identity") or {}
    assert identity_end.get("sha256") == EXPECTED_CHECKPOINT, identity_end

    return {
        "seed": seed,
        "arm": arm,
        "arm_reward": ARMS[arm],
        "care_profile": STUDY_PROFILE,
        "habitat_profile": HABITAT_PROFILE,
        "decisions": decisions,
        "checkpoint": identity,
        "birth_tick": preparation["birth_tick"],
        "child_ids": preparation["child_ids"],
        "founder_ids": preparation["founder_ids"],
        "commands": preparation["commands"],
        "preparation_streams": preparation["preparation_streams"],
        "streams": streams,
        "captures": captures,
        "final_player_seq": session.last_applied_player_seq,
    }


def main() -> None:
    args = sys.argv[1:]
    decisions = DECISIONS
    out_dir = ARTIFACT_DIR / "traces"
    arm = "A"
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
        captures = payload.pop("captures")
        write_packed(out_dir / f"seed-{seed}-{arm}.json", payload)
        write_packed(ARTIFACT_DIR / "captures" / f"seed-{seed}-{arm}.json", captures)
        rejected = sum(1 for rows in payload["streams"].values()
                       for row in rows if row.get("st") == "rejected_not_edible")
        print(f"seed {seed} arm {arm}: {sum(len(v) for v in payload['streams'].values())} rows, "
              f"{rejected} rejected-not-edible, {len(captures)} captures", flush=True)


if __name__ == "__main__":
    main()
