"""Reproduce PR #19's playability-audit baseline from the current tree.

The audit measured, over 200 unassisted decisions with seed 42:

- path efficiency per actor 0.16-0.53 and 35-58 direction reversals while walking;
- nine consecutive decisions oscillating between x=5.98 and x=6.287 with
  status "success", then steady progress 5.98 -> 5.66 -> 5.34 when the target
  stayed unchanged.

This script re-derives those numbers from the *current* code (post PR #20) with
the audit's own care profile so the cetanā study starts from a verified baseline
rather than a remembered one. It writes its own artefact and prints a table; no
assertion depends on the historical JSON files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import metrics  # noqa: E402

OUT = common.ARTIFACT_DIR / "baseline-reproduction.json"


def find_oscillation(records: list[dict], min_run: int = 6) -> dict | None:
    """Locate the longest 2-cycle (A,B,A,B,...) with a *walking* executed status."""
    targets = [r["proposed_target"] if r["proposed_verb"] in metrics.TARGETED_VERBS
               else None for r in records]
    best = None
    index = 0
    while index < len(targets) - 1:
        a, b = targets[index], targets[index + 1]
        if a is None or b is None or a == b:
            index += 1
            continue
        run = 0
        while index + run < len(targets) and targets[index + run] == (a if run % 2 == 0 else b):
            run += 1
        if run >= min_run and (best is None or run > best["decisions"]):
            segment = records[index:index + run]
            xs = [round(r["position"].get("x", 0.0), 3) for r in segment]
            statuses = sorted({r["status"] for r in segment})
            best = {
                "start_index": index,
                "decisions": run,
                "pair": [a, b],
                "start_tick": segment[0]["tick"],
                "end_tick": segment[-1]["tick"],
                "x_positions": xs,
                "statuses": statuses,
            }
        index += 1
    return best


def steady_progress(records: list[dict], oscillation: dict | None) -> dict | None:
    """The audit's positive control: same target held for several decisions."""
    if oscillation is None:
        return None
    start = oscillation["start_index"] + oscillation["decisions"]
    for index in range(start, len(records) - 3):
        window = records[index:index + 4]
        targets = {r["proposed_target"] for r in window}
        if len(targets) == 1 and None not in targets:
            xs = [round(r["position"].get("x", 0.0), 3) for r in window]
            return {"start_index": index, "target": targets.pop(), "x_positions": xs,
                    "statuses": sorted({r["status"] for r in window})}
    return None


def compare_with_stored_trace(records: dict[str, list[dict]]) -> dict:
    """Compare this run against PR #19's stored approach trace, decision by decision.

    Alignment (verified empirically, not assumed): positions and executed statuses
    compare index-to-index and match to the trace's own 3-decimal precision, while
    the audit's body state is the PRE-action snapshot, so `stored[i]` energy equals
    `this_run[i + 1]` energy (the trace recorded energy after the decision's
    expenses). A run is reported as matching when positions, statuses and
    offset-aligned energy all agree.
    """
    stored_path = Path(__file__).resolve().parents[2] / (
        "playability-audit-20261026/baseline/approach-trace.json")
    if not stored_path.exists():
        return {"compared": False, "reason": f"missing {stored_path}"}
    stored = json.loads(stored_path.read_text())
    by_actor: dict[str, list[dict]] = {}
    for row in stored:
        for actor_row in row["rows"]:
            by_actor.setdefault(actor_row["id"], []).append(actor_row)
    result: dict = {"compared": True, "rows_stored": len(stored),
                    "rows_this_run": len(next(iter(records.values()))),
                    "alignment": ("positions and statuses index-to-index; energy "
                                  "stored[i] against this_run[i+1]"),
                    "per_actor": {}}
    identical = True
    counts = {name: {"compared": 0, "mismatches": 0, "max_abs_delta": 0.0}
              for name in ("x", "y", "status", "energy")}
    for actor_id, rows in records.items():
        stored_rows = by_actor.get(actor_id, [])
        differences = []
        for index, theirs in enumerate(stored_rows):
            if index + 1 >= len(rows):
                break
            following = rows[index + 1]
            checks = [
                ("x", round(rows[index]["position"].get("x", 0.0), 3), theirs.get("x"), 1e-9),
                ("y", round(rows[index]["position"].get("y", 0.0), 3), theirs.get("y"), 1e-9),
                ("status", rows[index]["status"], theirs.get("status"), None),
                ("energy", round(following["energy"], 3), theirs.get("energy"), 1e-9),
            ]
            for name, got, want, tolerance in checks:
                if want is None:
                    continue
                counts[name]["compared"] += 1
                mismatch = (got != want if tolerance is None
                            else abs(float(got) - float(want)) > tolerance)
                if mismatch:
                    counts[name]["mismatches"] += 1
                    if name == "energy":
                        counts[name]["max_abs_delta"] = max(
                            counts[name]["max_abs_delta"],
                            abs(float(got) - float(want)))
                    differences.append({"index": index, "field": name,
                                        "this_run": got, "stored": want})
            if len(differences) >= 8:
                break
        result["per_actor"][actor_id] = {
            "compared_rows": min(len(rows) - 1, len(stored_rows)),
            "differences": differences,
            "first_difference_index": differences[0]["index"] if differences else None,
        }
        identical = identical and not differences
    result["bit_identical"] = identical
    result["field_counts"] = counts
    return result


def main() -> None:
    session = common.make_session(42, care_profile=common.BASELINE_PROFILE)
    birth = common.prepare_family(session)
    actor_ids = [a.id for a in session.actors]
    records = common.collect(session, 200, actor_ids)

    per_actor = {}
    for actor_id, rows in records.items():
        eff = metrics.path_efficiency(rows)
        rev = metrics.reversal_rate(rows)
        per_actor[actor_id] = {
            "path_efficiency": eff,
            "reversals": rev,
            "run_length_mean": metrics.mean_run_length(rows),
            "null_run_length": metrics.null_mean_run_length(metrics.target_marginal(rows)),
            "two_cycles": metrics.two_cycles(rows),
        }

    # The audit's prose numbers used a 20-decision slice for efficiency; recompute
    # both definitions so no reader is misled by a definitional difference.
    audit_definition = {}
    for actor_id, rows in records.items():
        window = rows[:20]
        audit_definition[actor_id] = {
            "efficiency_first_20_decisions": metrics.path_efficiency(window),
            "reversals_all_walking_decisions": metrics.reversal_rate(rows),
        }

    child = birth["child_ids"][0]
    oscillation = find_oscillation(records[child])
    control = steady_progress(records[child], oscillation)
    comparison = compare_with_stored_trace(records)

    gate_events = sum(1 for rows in records.values() for r in rows if r["body_gate"])
    payload = {
        "seed": 42,
        "care_profile": common.BASELINE_PROFILE,
        "decisions": 200,
        "birth_tick": birth["birth_tick"],
        "exhaustion_or_rest_gated_decisions": gate_events,
        "per_actor": per_actor,
        "audit_prose_definitions": audit_definition,
        "child_oscillation": oscillation,
        "child_steady_progress_control": control,
        "checkpoint": session.actors[0].cognition.brain.checkpoint_identity,
        "stored_trace_comparison": comparison,
    }
    common.write_json(OUT, payload)
    print(json.dumps({k: v for k, v in payload.items()
                      if k not in ("child_oscillation", "child_steady_progress_control")},
                     indent=1, default=str))
    print("--- child oscillation ---")
    print(json.dumps(oscillation, indent=1))
    print("--- steady-progress positive control ---")
    print(json.dumps(control, indent=1))


if __name__ == "__main__":
    main()
