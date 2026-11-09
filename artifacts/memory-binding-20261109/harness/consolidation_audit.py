#!/usr/bin/env python3
"""Consolidation audit: does the merge preserve *which object* an experience was about?

M-B1's G6 showed a genuine harvest success is no longer retrievable at 120 s. The
retention probe showed that in an unmolested 120 s garden run the trace is not lost to
capacity pressure but to sleep consolidation; this audit measures what that consolidation
actually did to it.

Method: run a garden session past the first sleep consolidation (`sleep_consolidate` is
called by the runtime when a creature sleeps in the nest at night, measured at
sim 86.4 s in this scenario). Before the call, snapshot every trace; after it, read the
result. Then reproduce the bank's own cluster rule offline — cosine(key_i, key_j) >= 0.95
and `_merge_compatible` (same verb, same outcome-delta signs) — and report, for every
cluster of more than one trace:

  * how many distinct `target_id` values the cluster merged and
  * whether the surviving representative carries the target of the trace it absorbed.

`target_id` is metadata on `EngramContent`, so the merge predicate and the retained trace
are the only places identity can be lost — this audit does not require any change to
`mochi/`.

Run:
  PYTHONPATH=. python artifacts/memory-binding-20261109/harness/consolidation_audit.py \
      --garden-mode g1 --seed 42 --out artifacts/memory-binding-20261109/consolidation-g1.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from mochi.memory.bank import EngramMemoryBank  # noqa: E402
from mochi.terrarium.population_session import PopulationSession  # noqa: E402

MERGE_SIMILARITY = 0.95


def _trace(engram, sim_seconds: float) -> Dict[str, Any]:
    content = engram.content
    return {
        "id": engram.id,
        "target_id": content.target_id,
        "verb": content.action_verb,
        "status": str(content.outcome_delta.get("status")),
        "reward": content.outcome_delta.get("reward"),
        "tick": engram.metadata.timestamp,
        "sim_seconds": sim_seconds,
        "strength": round(engram.metadata.strength, 4),
        "key": list(engram.key),
        "vector": [float(v) for v in content.to_vector().tolist()],
    }


def _clusters(traces: List[Dict[str, Any]]) -> List[List[int]]:
    """The bank's own rule, reproduced over the snapshot (order-preserving)."""
    merged: set = set()
    out: List[List[int]] = []
    for i in range(len(traces)):
        if i in merged:
            continue
        cluster = [i]
        for j in range(i + 1, len(traces)):
            if j in merged:
                continue
            sim = float(torch.dot(torch.tensor(traces[i]["key"]),
                                  torch.tensor(traces[j]["key"])).item())
            if sim >= MERGE_SIMILARITY:
                # _merge_compatible over the stored outcome deltas
                compatible = True
                for key in ("reward",):
                    va = float(traces[i][key] or 0.0)
                    vb = float(traces[j][key] or 0.0)
                    a_neutral, b_neutral = abs(va) <= 0.05, abs(vb) <= 0.05
                    if a_neutral and b_neutral:
                        continue
                    if a_neutral != b_neutral or (va > 0) != (vb > 0):
                        compatible = False
                        break
                if compatible and traces[i]["verb"] == traces[j]["verb"]:
                    merged.add(j)
                    cluster.append(j)
        out.append(cluster)
    return [c for c in out if len(c) > 1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--garden-mode", default="g1")
    parser.add_argument("--sim-seconds", type=float, default=120.0)
    parser.add_argument("--out", default="artifacts/memory-binding-20261109/consolidation-g1.json")
    args = parser.parse_args()

    session = PopulationSession(seed=args.seed, count=2, habitat_profile="layered_habitat",
                                family_demo=True, garden_mode=args.garden_mode)
    habitat = session.habitat
    actor = session.actors[0]
    bank: EngramMemoryBank = actor.cognition.memory_bank

    snapshots: List[Dict[str, Any]] = []
    audit_events: List[Dict[str, Any]] = []
    original = bank.sleep_consolidate

    def audited(*a, **kw):  # noqa: ANN002, ANN003 - mirrors the runtime signature
        pre = [_trace(e, round(habitat.sim_clock, 3)) for e in bank.engrams]
        sim = round(habitat.sim_clock, 3)
        result = original(*a, **kw)
        post_ids = [e.id for e in bank.engrams]
        clusters = _clusters(pre)
        cluster_report = []
        for cluster in clusters:
            members = [pre[i] for i in cluster]
            surviving = [m for m in members if m["id"] in post_ids]
            cluster_report.append({
                "member_ids": [m["id"] for m in members],
                "member_targets": [m["target_id"] for m in members],
                "member_statuses": [m["status"] for m in members],
                "distinct_targets": sorted({str(m["target_id"]) for m in members}),
                "distinct_statuses": sorted({m["status"] for m in members}),
                "survivors": [m["id"] for m in surviving],
                "surviving_target": surviving[0]["target_id"] if len(surviving) == 1 else None,
                "target_identity_lost": len({str(m["target_id"]) for m in members}) > 1,
            })
        audit_events.append({
            "sim_seconds": sim,
            "pre_bank_size": len(pre),
            "result": result,
            "post_bank_size": len(post_ids),
            "post_ids": post_ids,
            "clusters": cluster_report,
        })
        snapshots.append({"sim_seconds": sim, "traces": pre})
        return result

    bank.sleep_consolidate = audited  # type: ignore[method-assign]
    try:
        while habitat.sim_clock < args.sim_seconds:
            session.step()
    finally:
        bank.sleep_consolidate = original  # type: ignore[method-assign]

    final = [_trace(e, round(habitat.sim_clock, 3)) for e in bank.engrams]
    harvest = next((t for snap in snapshots for t in snap["traces"]
                    if t["verb"] == "eat" and t["status"] == "success"), None)
    merged_away: Dict[str, Any] = {}
    if harvest is not None:
        for event in audit_events:
            for cluster in event["clusters"]:
                if harvest["id"] in cluster["member_ids"]:
                    merged_away = {"harvest": harvest, "cluster": cluster,
                                   "survivors": cluster["survivors"]}
    out = {
        "evidence_version": "mb1-consolidation-20261109/1",
        "protocol": "artifacts/memory-binding-20261109/PROTOCOL.md §7 (retention addendum A2)",
        "garden_mode": args.garden_mode,
        "seed": args.seed,
        "sim_seconds": round(habitat.sim_clock, 2),
        "checkpoint": getattr(actor.cognition.brain, "checkpoint_identity", None),
        "consolidation_events": audit_events,
        "harvest_trace_and_fate": merged_away,
        "final_bank": [{k: t[k] for k in ("id", "target_id", "verb", "status", "reward",
                                         "tick", "strength")} for t in final],
        "reading": "see docs/MEMORY-BINDING-M-B1-20261109.md §4",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "checkpoint"}, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
