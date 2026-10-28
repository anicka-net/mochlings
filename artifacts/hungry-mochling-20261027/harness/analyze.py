"""Aggregate analysis for the hungry-Mochling study.

Reads the recorded traces (no simulation), computes the frozen funnel, the
seed-level aggregate and the memory-mechanism table, and extracts two compact
example traces (one genuine self-feeding sequence, one full starvation
sequence). Writes `results.json`, `funnel-per-acting.json` and `examples.json`.

Usage:
    python analyze.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "cetana-20261026" / "harness"))

import funnel  # noqa: E402
import common  # noqa: E402

SEEDS = (81, 82, 83, 84, 85, 86, 87, 88, 89, 90)


def load(seed: int) -> Dict[str, Any]:
    plain = ARTIFACT_DIR / "traces" / f"seed-{seed}.json"
    packed = ARTIFACT_DIR / "traces" / f"seed-{seed}.json.gz"
    if plain.exists():
        return json.loads(plain.read_text())
    import gzip
    return json.loads(gzip.decompress(packed.read_bytes()))


def memory_dose_response(payloads: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """Eat probability as a function of how many positive eat engrams were retrieved.

    Restricted to real eat opportunities (food within mask reach, `eat` mask
    valid, no body gate), so the curve describes the decision, not the scene.
    """
    buckets: Dict[int, List[float]] = {}
    for payload in payloads.values():
        for records in payload["streams"].values():
            for index, row in enumerate(records):
                if index < funnel.WARMUP_DECISIONS or row.get("gate"):
                    continue
                d_food = row.get("d_food")
                if d_food is None or float(d_food) > funnel.MASK_REACH:
                    continue
                if not (row.get("mask") or {}).get("eat"):
                    continue
                count = int(row.get("mem_eat_pos") or 0)
                buckets.setdefault(count, []).append(
                    float((row.get("raw_verb_probs") or {}).get("eat") or 0.0))
    table = {}
    for count in sorted(buckets):
        values = buckets[count]
        table[str(count)] = {
            "opportunities": len(values),
            "mean_eat_prob": round(sum(values) / len(values), 6),
            "median_eat_prob": round(_median(values), 6),
            "share_above_0.1": round(sum(1 for value in values if value > 0.1) / len(values), 4),
        }
    return {"table": table,
            "note": ("dose-response, not an intervention: the count of retrieved positive "
                     "eat engrams is itself an outcome of earlier eating")}


def _median(values: List[float]):
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def memory_table(summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-role view: do actors that eat have positive eat memories, and vice versa?"""
    rows = []
    for summary in summaries:
        for actor_id, values in summary["actors"].items():
            rows.append({
                "seed": summary["seed"],
                "actor": actor_id,
                "meals": values["meals"],
                "mem_pos_decisions": values["mem_pos_decisions"],
                "mem_no_pos_decisions": values["mem_no_pos_decisions"],
                "eat_prob_median": values["eat_prob_median"],
                "eat_prob_max": values["eat_prob_max"],
                "eat_prob_median_with_positive_memory": values["eat_prob_median_with_positive_memory"],
                "eat_prob_median_without_positive_memory": values["eat_prob_median_without_positive_memory"],
                "exhaustion_ticks": values["exhaustion_ticks"],
                "net_balance": values["net_balance"],
                "eat_opportunities": values["eat_opportunities"],
                "meals_in_opportunity": values["meals_in_opportunity"],
                "conversion_rate": values["conversion_rate"],
                "opportunities_at_contact": values["opportunities_at_contact"],
                "opportunities_with_positive_memory": values["opportunities_with_positive_memory"],
                "mask_gap_decisions": values["mask_gap_decisions"],
                "mask_gap_would_prefer_eat": values["mask_gap_would_prefer_eat"],
                "first_eat_proposal": values["first_eat_proposal"],
                "first_meal_tick": values["first_meal_tick"],
                "first_positive_memory_tick": values["first_positive_memory_tick"],
            })
    # Group view: founders vs newborns (the role is fixed by the scenario).
    groups: Dict[str, Dict[str, Any]] = {}
    for role in ("founder", "child"):
        subset = [row for row in rows
                  if (row["actor"] == "mochi-3") == (role == "child")]
        groups[role] = {
            "actors": len(subset),
            "meals": sum(row["meals"] for row in subset),
            "actors_that_ate": sum(1 for row in subset if row["meals"] > 0),
            "eat_opportunities": sum(row["eat_opportunities"] for row in subset),
            "meals_in_opportunity": sum(row["meals_in_opportunity"] for row in subset),
            "conversion_rate": (
                sum(row["meals_in_opportunity"] for row in subset)
                / sum(row["eat_opportunities"] for row in subset)
                if sum(row["eat_opportunities"] for row in subset) else None),
            "opportunities_at_contact": sum(row["opportunities_at_contact"] for row in subset),
            "opportunities_with_positive_memory": sum(
                row["opportunities_with_positive_memory"] for row in subset),
            "exhaustion_ticks": sum(row["exhaustion_ticks"] for row in subset),
            "mask_gap_decisions": sum(row["mask_gap_decisions"] for row in subset),
            "mask_gap_would_prefer_eat": sum(row["mask_gap_would_prefer_eat"] for row in subset),
        }
        denominator = sum(row["eat_opportunities"] for row in subset)
        groups[role]["positive_memory_opportunity_share"] = (
            groups[role]["opportunities_with_positive_memory"] / denominator
            if denominator else None)

    eaters = [row for row in rows if row["meals"] > 0]
    non_eaters = [row for row in rows if row["meals"] == 0]
    return {
        "groups": groups,
        "actors": rows,
        "n_actors": len(rows),
        "n_eaters": len(eaters),
        "n_non_eaters": len(non_eaters),
        "eaters_with_positive_memory": sum(1 for row in eaters if row["mem_pos_decisions"] > 0),
        "non_eaters_with_positive_memory": sum(1 for row in non_eaters if row["mem_pos_decisions"] > 0),
        "non_eaters_without_any_positive_memory": sum(
            1 for row in non_eaters if row["mem_pos_decisions"] == 0),
        "eat_prob_median_eaters": _median([row["eat_prob_median"] for row in eaters]),
        "eat_prob_median_non_eaters": _median([row["eat_prob_median"] for row in non_eaters]),
        "eat_prob_median_with_positive_memory": _median(
            [row["eat_prob_median_with_positive_memory"] for row in rows
             if row["eat_prob_median_with_positive_memory"] is not None]),
        "eat_prob_median_without_positive_memory": _median(
            [row["eat_prob_median_without_positive_memory"] for row in rows
             if row["eat_prob_median_without_positive_memory"] is not None]),
        "first_eat_proposal_on_food": sum(
            1 for row in rows if (row["first_eat_proposal"] or {}).get("target_is_food")),
        "first_eat_proposal_on_non_food": sum(
            1 for row in rows if (row["first_eat_proposal"] or {})
            and not (row["first_eat_proposal"] or {}).get("target_is_food")),
        "first_eat_proposal_by_exploration": sum(
            1 for row in rows if (row["first_eat_proposal"] or {}).get("exploration")),
        "first_eat_proposal_succeeded": sum(
            1 for row in rows if (row["first_eat_proposal"] or {}).get("status") == "success"),
    }


def _compact(rows: List[Dict[str, Any]], limit: int = 14) -> List[Dict[str, Any]]:
    keys = ("t", "pv", "pt", "d_food", "ev", "st", "energy", "hunger",
            "mem_eat_pos", "mem_eat_fail", "gate", "explore")
    out = []
    for row in rows[:limit]:
        entry = {key: row.get(key) for key in keys}
        entry["eat_prob"] = round(float((row.get("raw_verb_probs") or {}).get("eat") or 0.0), 6)
        entry["eat_mask_valid"] = (row.get("mask") or {}).get("eat")
        entry["contact_with_food"] = bool(row.get("contact_is_food"))
        out.append(entry)
    return out


def examples(summaries: List[Dict[str, Any]], payloads: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """One genuine self-feeding sequence and one full starvation sequence."""
    success = None
    failure = None
    for summary in summaries:
        for actor_id, values in summary["actors"].items():
            rows = payloads[summary["seed"]]["streams"][actor_id]
            if values["meals"] > 0 and success is None:
                meal_index = next(i for i, row in enumerate(rows)
                                  if row.get("ev") == "eat" and row.get("st") == "success"
                                  and float(row.get("nutrition") or 0.0) > 0.0)
                start = max(0, meal_index - 8)
                success = {
                    "seed": summary["seed"], "actor": actor_id,
                    "note": "genuine self-feeding: approach to a berry, inspection, eat",
                    "rows": _compact(rows[start:meal_index + 4], limit=14),
                }
            if values["meals"] == 0 and failure is None and values["exhaustion_ticks"] > 50:
                # Anchor on the moment the body stops acting, and include the
                # last opportunities it had while still able to move.
                gate_entry = next((i for i, row in enumerate(rows)
                                   if row.get("gate") == "exhaustion"), None)
                contact = [i for i, row in enumerate(rows) if row.get("contact_is_food")]
                anchor = gate_entry if gate_entry is not None else (contact[0] if contact else 0)
                start = max(0, anchor - 8)
                failure = {
                    "seed": summary["seed"], "actor": actor_id,
                    "note": ("full starvation: eat opportunities while mobile, then the "
                             "exhaustion gate fires and the body stops acting"),
                    "rows": _compact(rows[start:start + 20], limit=20),
                }
        if success and failure:
            break
    return {"self_feeding": success, "starvation": failure}


def main() -> None:
    payloads = {seed: load(seed) for seed in SEEDS}
    summaries = [funnel.summarize_seed(payload) for seed in SEEDS for payload in [payloads[seed]]]
    report = {
        "seeds": list(SEEDS),
        "protocol": "docs/HUNGRY-MOCHLING-PROTOCOL-20261027.md",
        "aggregate": funnel.aggregate(summaries),
        "memory_mechanism": memory_table(summaries),
        "memory_dose_response": memory_dose_response(payloads),
        "per_seed": summaries,
        "examples": examples(summaries, payloads),
    }
    common.write_json(ARTIFACT_DIR / "results.json", report)
    common.write_json(ARTIFACT_DIR / "funnel-per-acting.json",
                      {"per_seed": {str(s["seed"]): s["actors"] for s in summaries}})
    common.write_json(ARTIFACT_DIR / "examples.json", report["examples"])
    print(json.dumps(report["aggregate"], indent=1)[:2500])
    print()
    print(json.dumps({k: v for k, v in report["memory_mechanism"].items() if k != "actors"},
                     indent=1))


if __name__ == "__main__":
    main()
