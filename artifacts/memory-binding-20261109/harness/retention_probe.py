#!/usr/bin/env python3
"""M-B1 retention probe: would deduplication keep a success alive, and at what cost?

The M-B1 measurement showed the harvest engram is gone within 120 s (G6). This probe
does not change the runtime. It records the *real* write stream of one creature for
120 s of a garden session, then replays that stream through retention policies and asks
two questions at the end of the replay:

  1. is the harvest engram still present (and still in the top-4 the controller would
     read), and
  2. is negative evidence for other targets still present — i.e. did the policy keep the
     success without destroying the failures?

Policies replayed:

  current            capacity 50, evict weakest strength, ties oldest timestamp (the
                     bank's actual rule, as a control that reproduces the measured loss)
  dedup_target       same capacity and eviction, but a write whose
                     (target_id, action_verb, outcome status) already exists reinforces
                     that trace instead of appending a duplicate
  dedup_cue          as dedup_target, keyed only on what the neural vector contains
                     (perceptual features, action_verb, outcome status) — no target_id
  capacity_200       the plain capacity raise, for comparison

`dedup_cue` is the interesting falsifier: the H2 measurement showed same-cue targets
produce identical retrieval keys, so a cue-keyed dedup must merge two plants' evidence
into one trace. If it "fixes" retention by making failures indistinct, it is not a fix.

Run:
  PYTHONPATH=. python artifacts/memory-binding-20261109/harness/retention_probe.py \
      --garden-mode g1 --seed 42 --out artifacts/memory-binding-20261109/retention-g1.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "artifacts" / "garden-h2-20261104" / "harness"))

import h2_ablation as h2  # noqa: E402
from mochi.terrarium.population_session import PopulationSession  # noqa: E402

REINFORCE_RATE = 0.05
TOP_K = 4  # brain.max_retrieved_memories


def _outcome_bucket(status: str) -> str:
    # Distinguish success from every kind of failure without inventing a taxonomy:
    # the stored status string is already the world's answer.
    return "success" if status == "success" else "failure"


def _cue_signature(perceptual: List[float], places: int = 3) -> Tuple[float, ...]:
    return tuple(round(float(v), places) for v in perceptual)


def _cosine(a: List[float], b: List[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return num / (na * nb)


def _replay(writes: List[Dict[str, Any]], policy: str, capacity: int) -> List[Dict[str, Any]]:
    bank: List[Dict[str, Any]] = []
    for write in writes:
        if policy in ("dedup_target", "dedup_cue"):
            if policy == "dedup_target":
                key = (write["target_id"], write["verb"], _outcome_bucket(write["status"]))
            else:
                key = (write["cue"], write["verb"], _outcome_bucket(write["status"]))
            match = next((e for e in bank if e["dedup_key"] == key), None)
            if match is not None:
                match["strength"] = min(1.0, match["strength"] + REINFORCE_RATE)
                match["tick"] = write["tick"]
                match["repeat_count"] += 1
                continue
            entry = dict(write, strength=1.0, repeat_count=0, dedup_key=key)
        else:
            entry = dict(write, strength=1.0, repeat_count=0,
                         dedup_key=(write["target_id"], write["verb"], _outcome_bucket(write["status"])))
        if len(bank) >= capacity:
            weakest = min(range(len(bank)),
                          key=lambda i: (bank[i]["strength"], bank[i]["tick"]))
            bank.pop(weakest)
        bank.append(entry)
    return bank


def _summarise(bank: List[Dict[str, Any]], focus_write: Dict[str, Any],
               rejections: List[Dict[str, Any]]) -> Dict[str, Any]:
    ids = [e["id"] for e in bank]
    focus_present = focus_write["id"] in ids
    ranked = sorted(bank, key=lambda e: _cosine(focus_write["key"], e["key"]), reverse=True)
    focus_rank = next((i for i, e in enumerate(ranked) if e["id"] == focus_write["id"]), None)
    # Negative evidence for other targets: a failure trace whose target is not the
    # harvested plant and whose verb is eat must still be there for the creature to be
    # able to discriminate one inedible object from another.
    other_target_failures = [
        e for e in bank
        if _outcome_bucket(e["status"]) == "failure" and e["verb"] == "eat"
        and e["target_id"] != focus_write["target_id"]
    ]
    distinct_other_failed_targets = sorted({e["target_id"] for e in other_target_failures})
    return {
        "bank_size": len(bank),
        "focus_present": bool(focus_present),
        "focus_retrieved_in_top_k": bool(focus_rank is not None and focus_rank < TOP_K),
        "focus_rank": focus_rank,
        "distinct_other_failed_targets_present": distinct_other_failed_targets,
        "n_distinct_other_failed_targets": len(distinct_other_failed_targets),
        "n_other_failed_targets_ever_written": len({w["target_id"] for w in rejections}),
        "merged_duplicate_writes": sum(e["repeat_count"] for e in bank),
        "distinct_targets_in_bank": len({e["target_id"] for e in bank}),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--garden-mode", default="g1")
    parser.add_argument("--sim-seconds", type=float, default=120.0)
    parser.add_argument("--out", default="artifacts/memory-binding-20261109/retention-g1.json")
    args = parser.parse_args()
    h2.MAX_SIM_SECONDS = args.sim_seconds

    session = PopulationSession(seed=args.seed, count=2, habitat_profile="layered_habitat",
                                family_demo=True, garden_mode=args.garden_mode)
    habitat = session.habitat
    actor = session.actors[0]
    bank = actor.cognition.memory_bank
    plants = sorted(habitat.garden.plants) if habitat.garden else []
    if len(plants) < 2:
        print(f"FAIL: expected two garden plants, found {plants}")
        return 1

    writes: List[Dict[str, Any]] = []
    # The runtime writes through the deduplicating path (insert_dedup): a
    # repeat of an existing (target, verb, outcome bucket) refreshes the
    # surviving trace WITHOUT calling insert(), so wrapping insert() alone
    # silently drops those writes from the recorded stream — including real
    # meals that were repeats (e.g. the re-harvest at sim 84.0 s in g1 seed
    # 42). Record at the dedup entry point instead, logging the id the
    # experience actually lives under, so the replayed policies see the true
    # write stream.
    original_dedup = bank.insert_dedup

    def recording_dedup(engram):  # noqa: ANN001 - mirrors the runtime signature
        content = engram.content
        survivor = original_dedup(engram)
        writes.append({
            "id": survivor.id,
            "tick": engram.metadata.timestamp,
            "sim_seconds": round(habitat.sim_clock, 3),
            "target_id": content.target_id,
            "verb": content.action_verb,
            "status": str(content.outcome_delta.get("status")),
            "reward": content.outcome_delta.get("reward"),
            "key": list(engram.key),
            "cue": _cue_signature(content.perceptual_features),
            "strength": engram.metadata.strength,
        })
        return survivor

    bank.insert_dedup = recording_dedup  # type: ignore[method-assign]
    try:
        while habitat.sim_clock < args.sim_seconds:
            session.step()
    finally:
        bank.insert_dedup = original_dedup  # type: ignore[method-assign]

    focus_candidates = [w for w in writes
                        if w["verb"] == "eat" and _outcome_bucket(w["status"]) == "success"]
    if not focus_candidates:
        print("FAIL: no successful eat was written in the recorded window")
        return 1
    focus_write = focus_candidates[0]
    rejections = [w for w in writes
                  if _outcome_bucket(w["status"]) == "failure" and w["verb"] == "eat"
                  and w["target_id"] != focus_write["target_id"]]

    policies = [("current", 50), ("dedup_target", 50), ("dedup_cue", 50),
                ("capacity_200", 200)]
    results: Dict[str, Any] = {}
    for name, capacity in policies:
        replay_bank = _replay(writes, name, capacity)
        results[name] = _summarise(replay_bank, focus_write, rejections)
        results[name]["capacity"] = capacity

    actual_bank_present = focus_write["id"] in [e.id for e in bank.engrams]
    out = {
        "evidence_version": "mb1-retention-20261109/1",
        "protocol": "artifacts/memory-binding-20261109/PROTOCOL.md §6 (retention addendum A2)",
        "garden_mode": args.garden_mode,
        "seed": args.seed,
        "sim_seconds": round(habitat.sim_clock, 2),
        "checkpoint": getattr(actor.cognition.brain, "checkpoint_identity", None),
        "focus_write": {k: focus_write[k] for k in ("id", "target_id", "verb", "status",
                                                    "reward", "sim_seconds")},
        "n_writes": len(writes),
        "n_eat_failure_writes_for_other_targets": len(rejections),
        "runtime_ground_truth": {"focus_present_at_end": actual_bank_present,
                                 "bank_size_at_end": len(bank.engrams)},
        "policies": results,
        "reading": "see docs/MEMORY-BINDING-M-B1-20261109.md §4",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "checkpoint"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
