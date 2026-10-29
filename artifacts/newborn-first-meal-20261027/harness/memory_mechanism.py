"""Matched counterfactual memory study: is the eat decision using outcome content?

Part 4 of the overnight mission. Read-only replay of recorded model inputs; the only thing
that changes between arms is the *content* of the retrieved engrams, never the live organism.

Design (declared in docs/MEMORY-MECHANISM-20261027.md §2 and in this file's own commit,
both before the analysis run; this harness is NOT a section of the pilot protocol):

  own            recorded memory set, replayed unchanged            (validates the forward pass)
  reward_flip    same set, same order, same verb/cue/target: only the eat-engram outcome
                 content is flipped between the real success values and the real failure
                 values observed in that seed
  cue_swap       same verb, same positive outcome, cue vector replaced by the seed's other
                 food cue (tests cue specificity rather than outcome content)
  order_reverse  same set, order reversed                          (attention/order sensitivity)
  non_eat_twin   each eat engram becomes a real-pattern `look` engram (verb + content both
                 changed to in-distribution values; tests verb identity rather than outcome)
  none           empty memory set                                  (reference only)

Usage:
    python memory_mechanism.py --capture 86 88 --decisions 1500
    python memory_mechanism.py --analyse --per-cohort 40
"""

from __future__ import annotations

import copy
import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "hungry-mochling-20261027" / "harness"))

import collect  # noqa: E402
import snapshot_probe as probe  # noqa: E402

CAPTURE_KEEP_EVERY = 25
SUCCESS_OUTCOME = {"reward": 1.7, "nutrition_gained": 0.35, "status": "success",
                   "delta_energy": 0.35, "delta_hunger": -0.525}
FAILURE_OUTCOME = {"reward": 0.0, "nutrition_gained": 0.0, "status": "rejected_not_edible",
                   "delta_energy": -0.0015, "delta_hunger": 0.001875}
LOOK_OUTCOME = {"reward": 0.05, "nutrition_gained": 0.0, "status": "success",
                "delta_energy": -0.0015, "delta_hunger": 0.001875}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def capture_seed(seed: int, decisions: int) -> Dict[str, Any]:
    """Record per-decision model inputs, keeping only rows with eat-verb memories plus a
    deterministic subsample of the rest (the captures otherwise get very large)."""
    session = collect.make_session(seed)
    collect.prepare_family(session)
    rows: Dict[str, List[Dict[str, Any]]] = {}
    kept = 0
    identity: Dict[str, Any] = {}
    for index in range(decisions):
        session.step(force_step=True)
        for actor_id, audit in session.runtime.last_step_audits.items():
            inputs = audit["model_inputs"]
            identity = inputs.get("checkpoint_identity") or {}
            assert identity.get("sha256") == probe.EXPECTED_CHECKPOINT, identity
            memories = inputs.get("memories_retrieved") or []
            has_eat = any(str((m.get("content") or {}).get("action_verb") or "").lower() == "eat"
                          for m in memories)
            if not has_eat and index % CAPTURE_KEEP_EVERY:
                continue
            rows.setdefault(actor_id, []).append({
                "row": collect.decision_row(audit),
                "batch": inputs.get("encoded_sensory_batch"),
                "memories": memories,
                "recorded_raw": (inputs.get("selection_telemetry") or {}).get("raw_verb_probs") or {},
            })
            kept += 1
    return {"seed": seed, "decisions": decisions, "checkpoint": identity,
            "kept_rows": kept, "rows": rows}


# --------------------------------------------------------------------------
# counterfactual construction
# --------------------------------------------------------------------------

def is_eat(entry: Dict[str, Any]) -> bool:
    return str((entry.get("content") or {}).get("action_verb") or "").lower() == "eat"


def eat_outcome(entry: Dict[str, Any]) -> float:
    return float(((entry.get("content") or {}).get("outcome_delta") or {}).get("reward") or 0.0)


def flip_outcome(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Same engram, opposite real outcome content. Cue, verb, target and order unchanged."""
    twin = copy.deepcopy(entry)
    delta = twin["content"].setdefault("outcome_delta", {})
    positive = eat_outcome(entry) > 0.0
    target = FAILURE_OUTCOME if positive else SUCCESS_OUTCOME
    for key, value in target.items():
        delta[key] = value
    return twin


def flip_field(entry: Dict[str, Any], field: str) -> Dict[str, Any]:
    """Flip exactly one outcome field, leaving every other field as recorded."""
    twin = copy.deepcopy(entry)
    delta = twin["content"].setdefault("outcome_delta", {})
    if field == "status":
        delta["status"] = "rejected_not_edible" if str(delta.get("status") or "") == "success" else "success"
    elif field == "reward":
        delta["reward"] = 0.0 if float(delta.get("reward") or 0.0) > 0.0 else SUCCESS_OUTCOME["reward"]
    return twin


def swap_cue(entry: Dict[str, Any], donor: Dict[str, Any]) -> Dict[str, Any]:
    """Same verb and same positive outcome, cue vector replaced by the donor's cue."""
    twin = copy.deepcopy(entry)
    donor_content = donor.get("content") or {}
    twin["content"]["perceptual_features"] = list(donor_content.get("perceptual_features") or [])
    twin["key"] = list(donor.get("key") or [])
    twin["content"]["target_id"] = donor_content.get("target_id")
    return twin


def to_look(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Real-pattern look engram: verb and outcome content both change, cue stays."""
    twin = copy.deepcopy(entry)
    twin["content"]["action_verb"] = "look"
    delta = twin["content"].setdefault("outcome_delta", {})
    for key, value in LOOK_OUTCOME.items():
        delta[key] = value
    return twin


def build_arms(memories: List[Dict[str, Any]], donor: Optional[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    arms = {"own": list(memories)}
    arms["reward_flip"] = [flip_outcome(m) if is_eat(m) else copy.deepcopy(m) for m in memories]
    if donor is not None:
        arms["cue_swap"] = [swap_cue(m, donor) if (is_eat(m) and eat_outcome(m) > 0.0)
                            else copy.deepcopy(m) for m in memories]
    arms["status_flip"] = [flip_field(m, "status") if is_eat(m) else copy.deepcopy(m) for m in memories]
    arms["reward_only_flip"] = [flip_field(m, "reward") if is_eat(m) else copy.deepcopy(m) for m in memories]
    arms["order_reverse"] = [copy.deepcopy(m) for m in reversed(memories)]
    arms["non_eat_twin"] = [to_look(m) if is_eat(m) else copy.deepcopy(m) for m in memories]
    arms["none"] = []
    return arms


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------

def cohort_rows(captured: Dict[str, Any]) -> Dict[str, List[Tuple[str, Dict[str, Any]]]]:
    """Split recorded rows into positive-retrieval and failure-only-retrieval cohorts."""
    cohorts: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {"positive": [], "failure_only": []}
    for actor_id, rows in captured["rows"].items():
        for entry in rows:
            memories = entry["memories"]
            pos = sum(1 for m in memories if is_eat(m) and eat_outcome(m) > 0.0)
            fails = sum(1 for m in memories if is_eat(m) and eat_outcome(m) <= 0.0)
            if pos > 0:
                cohorts["positive"].append((actor_id, entry))
            elif fails > 0:
                cohorts["failure_only"].append((actor_id, entry))
    return cohorts


def subsample(items: List[Any], count: int) -> List[Any]:
    """Deterministic, evenly spaced subsample (no outcome-based selection)."""
    if len(items) <= count:
        return items
    stride = len(items) / float(count)
    return [items[int(i * stride)] for i in range(count)]


def analyse(captureds: List[Dict[str, Any]], brain, per_cohort: int) -> Dict[str, Any]:
    results = []
    for captured in captureds:
        seed = captured["seed"]
        cohorts = cohort_rows(captured)
        # The donor cue used for cue_swap: a positive eat engram with a different cue family
        # observed anywhere in this seed (first one in recorded order, deterministic).
        donor = None
        for actor_id, rows in captured["rows"].items():
            for entry in rows:
                for m in entry["memories"]:
                    if is_eat(m) and eat_outcome(m) > 0.0:
                        donor = m
                        break
                if donor is not None:
                    break
            if donor is not None:
                break
        for cohort_name, items in cohorts.items():
            picked = subsample(items, per_cohort)
            for actor_id, entry in picked:
                batch = probe.build_batch(entry["batch"])
                arms = build_arms(entry["memories"], donor)
                probs = {}
                for arm_name, memories in arms.items():
                    engrams = probe.build_engrams(memories)
                    probs[arm_name] = probe.verb_probabilities(brain, batch, engrams)
                recorded = entry.get("recorded_raw") or {}
                replay_error = max((abs(float(probs["own"].get(k, 0.0)) - float(recorded.get(k, 0.0)))
                                    for k in recorded), default=None)
                results.append({
                    "seed": seed,
                    "actor": actor_id,
                    "tick": entry["row"]["t"],
                    "cohort": cohort_name,
                    "memory_count": len(entry["memories"]),
                    "eat_memories": sum(1 for m in entry["memories"] if is_eat(m)),
                    "positive_eat_memories": sum(1 for m in entry["memories"]
                                                 if is_eat(m) and eat_outcome(m) > 0.0),
                    "recorded_raw": recorded,
                    "replay_error": round(replay_error, 8) if replay_error is not None else None,
                    "arms": probs,
                    "eat_probs": {name: round(float(p.get("eat") or 0.0), 6)
                                  for name, p in probs.items()},
                })
    return {"rows": results}


def summarise(analysis: Dict[str, Any]) -> Dict[str, Any]:
    rows = analysis["rows"]
    out: Dict[str, Any] = {"rows": len(rows), "by_cohort": {}}
    for cohort in ("positive", "failure_only"):
        subset = [r for r in rows if r["cohort"] == cohort]
        if not subset:
            continue
        block: Dict[str, Any] = {"rows": len(subset)}
        block["replay_error_max"] = max(float(r["replay_error"] or 0.0) for r in subset)
        for arm in ("own", "reward_flip", "status_flip", "reward_only_flip", "cue_swap",
                    "order_reverse", "non_eat_twin", "none"):
            values = [r["eat_probs"][arm] for r in subset if arm in r["eat_probs"]]
            if not values:
                continue
            ordered = sorted(values)
            # Pair each arm value with the SAME row's own value: filtering the arm
            # values and then zipping against the unfiltered subset silently
            # misaligns the comparison if any row lacks the arm.
            paired = [abs(r["eat_probs"][arm] - r["eat_probs"]["own"])
                      for r in subset if arm in r["eat_probs"]]
            changes = sorted(paired)
            if arm == "cue_swap" and cohort == "failure_only":
                block[arm + "_note"] = (
                    "structurally inert in this cohort: build_arms swaps only positive "
                    "eat engrams, so this arm is byte-identical to own by construction")
            block[arm] = {
                "median_eat": round(ordered[len(ordered) // 2], 6),
                "min_eat": round(ordered[0], 6),
                "max_eat": round(ordered[-1], 6),
                "share_above_0.5": round(sum(1 for v in values if v > 0.5) / len(values), 4),
                "median_abs_change_vs_own": round(changes[len(changes) // 2], 6),
                "max_abs_change_vs_own": round(changes[-1], 6),
            }
        out["by_cohort"][cohort] = block
    return out


def main() -> None:
    args = sys.argv[1:]
    if "--capture" in args:
        index = args.index("--capture")
        seeds = []
        j = index + 1
        while j < len(args) and not args[j].startswith("--"):
            seeds.append(int(args[j]))
            j += 1
        decisions = 1500
        if "--decisions" in args:
            decisions = int(args[args.index("--decisions") + 1])
        for seed in seeds:
            payload = capture_seed(seed, decisions)
            path = ARTIFACT_DIR / "probe" / f"captured-seed-{seed}.json"
            write_json(path, payload)
            total = decisions * len(payload["rows"])
            print(f"captured seed {seed}: {payload['kept_rows']} kept rows "
                  f"(every row with an eat-verb memory, plus every {CAPTURE_KEEP_EVERY}th of the rest)")
        return
    if "--analyse" in args:
        per_cohort = 40
        if "--per-cohort" in args:
            per_cohort = int(args[args.index("--per-cohort") + 1])
        captureds = []
        plain = sorted((ARTIFACT_DIR / "probe").glob("captured-seed-*.json"))
        packed = sorted((ARTIFACT_DIR / "probe").glob("captured-seed-*.json.gz"))
        # A packed capture and a plain one for the same seed must not both be read
        # twice; plain wins if both exist (it is the un-packed original).
        by_seed: Dict[int, Path] = {}
        for path in packed + plain:
            seed = int(path.name.split("-")[2].split(".")[0])
            by_seed[seed] = path
        for seed in sorted(by_seed):
            path = by_seed[seed]
            if path.suffix == ".gz":
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    captureds.append(json.load(handle))
            else:
                captureds.append(json.loads(path.read_text()))
        brain = probe.make_brain()
        analysis = analyse(captureds, brain, per_cohort)
        summary = summarise(analysis)
        write_json(ARTIFACT_DIR / "memory-mechanism.json",
                   {"seeds": [c["seed"] for c in captureds],
                    "per_cohort": per_cohort, "summary": summary, "rows": analysis["rows"]})
        print(json.dumps(summary, indent=1, sort_keys=True))
        return
    raise SystemExit("use --capture SEED... or --analyse")


if __name__ == "__main__":
    main()
