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
import math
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


def _rounding_tie_distance(value: float) -> float:
    """How far `value` sits from a half-unit boundary of the 3-decimal grid.

    The stored trace keeps three decimals. When a raw energy lands exactly on a
    half-unit boundary, the two sides can record neighbouring last digits purely
    because of banker's rounding (`round(0.9205, 3) == 0.92`) versus a float that
    happens to sit a hair above the tie. Such a difference is a quantization
    artefact, not a behavioural divergence, and it is identified explicitly rather
    than tolerated by a blanket tolerance.
    """
    scaled = value * 1000.0
    return abs(scaled - math.floor(scaled) - 0.5)


def compare_with_stored_trace(records: dict[str, list[dict]],
                             stored: list[dict] | None = None) -> dict:
    """Compare this run against PR #19's stored approach trace, decision by decision.

    Alignment (verified empirically, not assumed): positions and executed statuses
    compare index-to-index at the trace's own 3-decimal precision, while the audit's
    body state is the PRE-action snapshot, so `stored[i]` energy equals
    `this_run[i + 1]` energy. Every comparable row is checked (no early break), and
    the gate is strict: positions and statuses must match exactly, and an energy
    difference is only acceptable when it is one quantization unit AND the raw value
    sits exactly on a rounding boundary.
    """
    stored_path = Path(__file__).resolve().parents[2] / (
        "playability-audit-20261026/baseline/approach-trace.json")
    if stored is None:
        if not stored_path.exists():
            return {"compared": False, "reason": f"missing {stored_path}"}
        stored = json.loads(stored_path.read_text())
    by_actor: dict[str, list[dict]] = {}
    for row in stored:
        for actor_row in row["rows"]:
            by_actor.setdefault(actor_row["id"], []).append(actor_row)
    # Completeness is part of the comparison, not a separate check: a run that lost
    # decisions, or never created an actor, would otherwise compare a matching prefix
    # and report `bit_identical`. Every stored actor must exist in this run with at
    # least as many rows as it has stored rows, or the gate fails.
    stored_actors = {actor for actor, rows in by_actor.items() if rows}
    missing_actors = sorted(stored_actors - set(records))
    short_streams = {actor: {"stored": len(by_actor[actor]), "this_run": len(records[actor])}
                     for actor in sorted(stored_actors & set(records))
                     if len(records[actor]) < len(by_actor[actor])}
    complete = not missing_actors and not short_streams
    result: dict = {"compared": True, "rows_stored": len(stored),
                    "rows_this_run": len(next(iter(records.values()))),
                    "complete": complete,
                    "missing_actors": missing_actors,
                    "short_streams": short_streams,
                    "alignment": ("positions and statuses index-to-index; energy "
                                  "stored[i] against this_run[i+1]"),
                    "per_actor": {}}
    identical = complete
    tie_mismatches = 0
    non_tie_mismatches = 0
    counts = {name: {"compared": 0, "mismatches": 0, "max_abs_delta": 0.0}
              for name in ("x", "y", "status", "energy")}
    for actor_id, rows in records.items():
        stored_rows = by_actor.get(actor_id, [])
        differences = []
        compared_rows = 0
        for index, theirs in enumerate(stored_rows):
            if index >= len(rows):
                break
            compared_rows += 1
            # Positions and statuses are compared for EVERY stored row, including the
            # final one: they align index-to-index, so the last decision must be
            # checked too. Only the energy comparison depends on the shifted
            # alignment, so only it is conditional on a following row existing. An
            # earlier version broke out of the loop one row early and therefore
            # reported "all rows compared" while never inspecting each actor's final
            # decision.
            checks = [
                ("x", round(rows[index]["position"].get("x", 0.0), 3), theirs.get("x"), 1e-9),
                ("y", round(rows[index]["position"].get("y", 0.0), 3), theirs.get("y"), 1e-9),
                ("status", rows[index]["status"], theirs.get("status"), None),
            ]
            raw_energy = None
            if index + 1 < len(rows):
                raw_energy = float(rows[index + 1]["energy"])
                checks.append(("energy", round(raw_energy, 3),
                               theirs.get("energy"), 1e-9))
            for name, got, want, tolerance in checks:
                if want is None:
                    continue
                counts[name]["compared"] += 1
                mismatch = (got != want if tolerance is None
                            else abs(float(got) - float(want)) > tolerance)
                if not mismatch:
                    continue
                counts[name]["mismatches"] += 1
                detail = {"index": index, "field": name,
                          "this_run": got, "stored": want}
                if name == "energy":
                    delta = abs(float(got) - float(want))
                    counts[name]["max_abs_delta"] = max(counts[name]["max_abs_delta"], delta)
                    tie_distance = _rounding_tie_distance(raw_energy)
                    at_tie = (delta <= 0.001 + 1e-9) and tie_distance <= 1e-9
                    detail["raw_energy"] = raw_energy
                    detail["distance_to_rounding_tie"] = tie_distance
                    detail["at_rounding_tie"] = at_tie
                    if at_tie:
                        tie_mismatches += 1
                    else:
                        non_tie_mismatches += 1
                        identical = False
                else:
                    # A position or status difference is never a rounding artefact, so
                    # it counts as a non-tie difference as well as breaking identity.
                    non_tie_mismatches += 1
                    identical = False
                differences.append(detail)
        result["per_actor"][actor_id] = {
            "compared_rows": compared_rows,
            "rows_available_this_run": len(rows),
            "rows_available_stored": len(stored_rows),
            "differences_observed": len(differences),
            "differences": differences[:8],
            "differences_truncated": len(differences) > 8,
            "first_difference_index": differences[0]["index"] if differences else None,
            "non_tie_differences": sum(1 for d in differences
                                       if not d.get("at_rounding_tie", True)),
        }
    result["bit_identical"] = identical
    result["rounding_tie_mismatches"] = tie_mismatches
    result["non_tie_mismatches"] = non_tie_mismatches
    result["field_counts"] = counts
    result["audit_body_state_offset"] = (
        "the audit's body-state row is the PRE-action body state, so stored[i] "
        "corresponds to this run's rows[i+1]. Only the ENERGY comparison is therefore "
        "shifted, and only the final stored energy row has no counterpart. Positions "
        "and statuses are compared for all rows, including the final decision.")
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
    # Protocol §2: the reproduction gate must FAIL LOUDLY, not merely label itself.
    # "identical" here means: positions and statuses exactly, plus no energy
    # difference other than an identified rounding-tie artefact.
    if not comparison["bit_identical"] or comparison.get("non_tie_mismatches"):
        common.write_json(OUT, {
            "seed": 42, "care_profile": common.BASELINE_PROFILE,
            "reproduction_gate": "FAILED", "stored_trace_comparison": comparison,
            "checkpoint": session.actors[0].cognition.brain.checkpoint_identity})
        raise SystemExit(
            "reproduction gate FAILED: this run does not match the stored PR #19 trace "
            f"for seed 42 (see {OUT}); the protocol requires stopping before analysis")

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
        "reproduction_gate": "PASSED",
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
