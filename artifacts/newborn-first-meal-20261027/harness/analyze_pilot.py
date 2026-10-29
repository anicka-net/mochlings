"""Pilot analysis: does existing caretaker mechanics produce a genuine first meal?

Reads the predeclared pilot runs (docs/FIRST-MEAL-PILOT-PROTOCOL-20261027.md) and reports,
per seed and arm, the primary outcome (a controller-executed eat on edible food with nutrition
> 0) plus the two gates that stand in front of it: the verb and the pointer.

Usage:
    python analyze_pilot.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))

ARMS = ("food_at_child", "food_elsewhere")
PILOT_SEEDS = (111, 112, 113, 114, 115, 116, 117, 118)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def rank_of(row: Dict[str, Any], verb: str = "eat") -> Optional[int]:
    probs = row.get("post_mask_verb_probs") or {}
    mask = row.get("mask") or {}
    unmasked = {k: v for k, v in probs.items() if mask.get(k, True)}
    if verb not in unmasked:
        return None
    order = [k for k, _ in sorted(unmasked.items(), key=lambda kv: -kv[1])]
    return order.index(verb) + 1


def winner(row: Dict[str, Any]) -> Optional[str]:
    probs = row.get("post_mask_verb_probs") or {}
    mask = row.get("mask") or {}
    unmasked = {k: v for k, v in probs.items() if mask.get(k, True)}
    return max(unmasked.items(), key=lambda kv: kv[1])[0] if unmasked else None


def summarize(payload: Dict[str, Any]) -> Dict[str, Any]:
    child_id = payload["child_ids"][0]
    rows = payload["streams"][child_id]
    # Primary outcome: a controller-executed eat on edible food with real nutrition.
    # A caretaker-sourced eat is counted separately and never as a first meal.
    candidates = [i for i, r in enumerate(rows)
                  if r["ev"] == "eat" and r["st"] == "success"
                  and bool(r.get("pt_edible")) and float(r.get("nutrition") or 0.0) > 0.0]
    non_controller = [rows[i] for i in candidates if rows[i].get("src") != "controller"]
    meals = [i for i in candidates if rows[i].get("src") == "controller"]
    contact = [(i, r) for i, r in enumerate(rows)
               if r.get("contact_is_food") and not r.get("gate")]
    eat_rank1 = [r for _, r in contact if rank_of(r) == 1]
    on_food = [r for _, r in contact if r.get("pv") == "eat" and r.get("pt_edible")]
    eat_proposals = [r for _, r in contact if r.get("pv") == "eat"]

    first_meal = rows[meals[0]] if meals else None
    # Provenance of the eaten object: was it the entity the caretaker carried that boundary,
    # or an autonomous regrowth at the origin where a previous meal was eaten?
    carried = payload["interventions"]
    meals_on_carried = 0
    meals_after_first = []
    for i in meals:
        item = carried[i] if i < len(carried) else {}
        if item.get("applied") and item.get("entity") == rows[i].get("et"):
            meals_on_carried += 1
        if rows[i].get("mem_eat_pos") == 0:
            meals_after_first.append({"t": rows[i]["t"], "target": rows[i].get("et"),
                                      "mem_eat_pos": 0,
                                      "eat_rank": rank_of(rows[i]),
                                      "post_eat": round(float((rows[i].get("post_mask_verb_probs") or {}).get("eat") or 0.0), 4)})
    # Did the meal happen before or after a caretaker carry on that same boundary?
    carries = sum(1 for item in payload["interventions"] if item.get("applied"))
    return {
        "seed": payload["seed"],
        "arm": payload["arm"],
        "decisions": payload["decisions"],
        "meals": len(meals),
        "meals_non_controller_source": len(non_controller),
        "first_meal_tick": first_meal["t"] if first_meal else None,
        "meals_on_carried_entity": meals_on_carried,
        "meals_on_regrowth": len(meals) - meals_on_carried,
        "meals_without_positive_memory_retrieved": len(meals_after_first),
        "meals_without_positive_memory_detail": meals_after_first[:8],
        "first_meal_detail": None if first_meal is None else {
            "target": first_meal.get("et"), "nutrition": first_meal.get("nutrition"),
            "reward": first_meal.get("reward"), "d_food": first_meal.get("d_food"),
            "post_eat": round(float((first_meal.get("post_mask_verb_probs") or {}).get("eat") or 0.0), 4),
            "eat_rank": rank_of(first_meal), "mem_eat_pos": first_meal.get("mem_eat_pos"),
            "explore": first_meal.get("explore"),
        },
        "contact_opportunities": len(contact),
        "contact_eat_rank1": len(eat_rank1),
        "contact_eat_proposals": len(eat_proposals),
        "contact_eat_on_food": len(on_food),
        "contact_winner_counts": _counts(winner(r) for _, r in contact),
        "carry_steps_applied": carries,
        "carry_steps_total": len(payload["interventions"]),
        "eat_engram_writes": sum(1 for r in rows if r["ev"] == "eat" and r["st"] == "success"),
        "rows_with_positive_eat_memory_retrieved": sum(
            1 for r in rows if int(r.get("mem_eat_pos") or 0) > 0),
        "exhaustion_gated_decisions": sum(1 for r in rows if r.get("gate") == "exhaustion"),
        "energy_first": rows[0].get("energy"),
        "energy_last": rows[-1].get("energy"),
        "energy_min": min(float(r.get("energy") or 0.0) for r in rows),
        "energy_max": max(float(r.get("energy") or 0.0) for r in rows),
        "final_gate": rows[-1].get("gate"),
    }


def _counts(values) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for value in values:
        if value is None:
            continue
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def main() -> None:
    per_run: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        for seed in PILOT_SEEDS:
            path = ARTIFACT_DIR / arm / f"seed-{seed}.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text())
            per_run[f"{arm}/seed-{seed}"] = summarize(payload)
    by_arm: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        runs = [v for k, v in per_run.items() if v["arm"] == arm]
        if not runs:
            continue
        by_arm[arm] = {
            "runs": len(runs),
            "seeds_with_a_meal": sorted(r["seed"] for r in runs if r["meals"] > 0),
            "seeds_without_a_meal": sorted(r["seed"] for r in runs if r["meals"] == 0),
            "total_meals": sum(r["meals"] for r in runs),
            "total_contact_opportunities": sum(r["contact_opportunities"] for r in runs),
            "total_eat_rank1_at_contact": sum(r["contact_eat_rank1"] for r in runs),
            "total_eat_on_food_at_contact": sum(r["contact_eat_on_food"] for r in runs),
            "non_controller_meals": sum(r["meals_non_controller_source"] for r in runs),
            "carry_steps_applied": sum(r["carry_steps_applied"] for r in runs),
            "carry_steps_total": sum(r["carry_steps_total"] for r in runs),
        }
    out = {"per_run": per_run, "by_arm": by_arm,
           "primary_outcome": {arm: by_arm.get(arm, {}).get("seeds_with_a_meal", []) for arm in ARMS}}
    write_json(ARTIFACT_DIR / "pilot-results.json", out)
    for key, run in per_run.items():
        print(f"{key}: meals {run['meals']} (first at {run['first_meal_tick']}), "
              f"contact {run['contact_opportunities']}, eat-rank1 {run['contact_eat_rank1']}, "
              f"eat-on-food {run['contact_eat_on_food']}, carries {run['carry_steps_applied']}"
              f"/{run['carry_steps_total']}, energy {run['energy_first']}→{run['energy_last']}")
    print()
    for arm, block in by_arm.items():
        print(f"{arm}: seeds with ≥1 meal {block['seeds_with_a_meal']} of {block['runs']} runs, "
              f"meals total {block['total_meals']}, non-controller meals {block['non_controller_meals']}")


if __name__ == "__main__":
    main()
