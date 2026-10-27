"""Post-hoc continuation analysis: does one lucky meal become sustained feeding?

Reads the 1,500-decision continuation traces (seeds 86 and 88, the two seeds where a
newborn had already eaten once inside the original 500-decision window) and answers six
predeclared questions. Analysis only: no simulation, no rewriting, no memory injection.

Usage:
    python analyze_continuation.py [--baseline DIR] [--out DIR]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "hungry-mochling-20261027" / "harness"))

import funnel  # noqa: E402

FIRST_MEAL_TICK = {86: 365, 88: 412}
CONTACT_THRESHOLD = 0.25
APPROACH_LOOKBACK = 6


def load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def post_mask_rank(row: Dict[str, Any]) -> Optional[int]:
    """1-based rank of `eat` among the verbs that survived the validity mask."""
    probs = row.get("post_mask_verb_probs") or {}
    mask = row.get("mask") or {}
    unmasked = {k: v for k, v in probs.items() if mask.get(k, True)}
    if "eat" not in unmasked:
        return None
    order = [k for k, _ in sorted(unmasked.items(), key=lambda kv: -kv[1])]
    return order.index("eat") + 1


def winning_verb(row: Dict[str, Any]) -> Optional[str]:
    probs = row.get("post_mask_verb_probs") or {}
    mask = row.get("mask") or {}
    unmasked = {k: v for k, v in probs.items() if mask.get(k, True)}
    if not unmasked:
        return None
    return max(unmasked.items(), key=lambda kv: kv[1])[0]


def classify_meal(rows: List[Dict[str, Any]], index: int) -> str:
    """Was the meal preceded by an approach on that target, or did food arrive/regrow?"""
    row = rows[index]
    target = row.get("et") or row.get("pt")
    for back in range(1, APPROACH_LOOKBACK + 1):
        j = index - back
        if j < 0:
            break
        prev = rows[j]
        if prev.get("pv") == "approach" and prev.get("pt") == target:
            return "approached_target"
    # Any approach anywhere in the lookback window (walking toward something else)?
    for back in range(1, APPROACH_LOOKBACK + 1):
        j = index - back
        if j < 0:
            break
        if rows[j].get("pv") == "approach":
            return "approached_other"
    return "adjacent_no_approach"


def summarize_seed(seed: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    child = payload["child_ids"][0]
    rows = payload["streams"][child]
    founders = [aid for aid in payload["streams"] if aid != child]

    meals = [i for i, r in enumerate(rows)
             if r["ev"] == "eat" and r["st"] == "success"
             and float(r.get("nutrition") or 0.0) > 0.0]
    meal_rows = [dict(rows[i], index=i, classification=classify_meal(rows, i)) for i in meals]
    first_meal_tick = meal_rows[0]["t"] if meal_rows else None

    # Engram writes attributable to eating.
    eat_writes = [dict(r, index=i) for i, r in enumerate(rows)
                  if r["ev"] == "eat" and r["st"] == "success"]

    # Contact-with-food opportunities, ungated, and what the selector did there.
    opps = [(i, r) for i, r in enumerate(rows)
            if r.get("contact_is_food") and not r.get("gate")]
    opp_rows = [{
        "t": r["t"],
        "post_eat": round(float((r.get("post_mask_verb_probs") or {}).get("eat") or 0.0), 4),
        "rank": post_mask_rank(r),
        "winner": winning_verb(r),
        "proposed": f"{r['pv']}->{r['pt']}",
        "proposed_on_food": bool(r["pv"] == "eat" and r.get("pt_edible")),
        "target_is_food": bool(r.get("pt_edible")),
        "mem_count": r.get("mem_count"),
        "mem_eat_pos": r.get("mem_eat_pos"),
        "d_food": r.get("d_food"),
        "explore": r.get("explore"),
        "energy": r.get("energy"),
        "hunger": r.get("hunger"),
    } for i, r in opps]

    # Retrieval of positive eat memory, over the whole run and post-first-meal.
    def retrieval_stats(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        with_pos = [r for r in subset if int(r.get("mem_eat_pos") or 0) > 0]
        return {
            "rows": len(subset),
            "rows_with_positive_eat_memory_retrieved": len(with_pos),
            "share": round(len(with_pos) / len(subset), 4) if subset else None,
            "rows_with_any_memory": sum(1 for r in subset if int(r.get("mem_count") or 0) > 0),
            "median_mem_count": _median([int(r.get("mem_count") or 0) for r in subset]),
        }

    post = rows[meals[0]:] if meals else rows
    # Eat probability at contact with food, split by whether a positive eat memory
    # was retrieved, to separate "memory-dependent" from "mask-driven".
    pos_opp = [o for o in opp_rows if (o["mem_eat_pos"] or 0) > 0]
    no_opp = [o for o in opp_rows if not (o["mem_eat_pos"] or 0) > 0]

    # Sign convention: `delta_energy_expense` is recorded negative, `delta_energy_recovery`
    # positive, `delta_energy` is the realised per-decision change. The net is therefore
    # nutrition + expense + recovery (NOT nutrition - expense), and it is cross-checked
    # against the observed first/last energy.
    def delta_sum(subset, key):
        return round(sum(float((r.get("deltas") or {}).get(key) or 0.0) for r in subset), 4)

    energy = {
        "nutrition_gained_total": round(sum(float(r.get("nutrition") or 0.0) for r in rows), 4),
        "expense_total_negative": delta_sum(rows, "delta_energy_expense"),
        "recovery_total_positive": delta_sum(rows, "delta_energy_recovery"),
        "delta_energy_realised_total": delta_sum(rows, "delta_energy"),
        "energy_change_observed": round(float(rows[-1].get("energy") or 0.0)
                                        - float(rows[0].get("energy") or 0.0), 4),
        "energy_first": rows[0].get("energy"),
        "energy_last": rows[-1].get("energy"),
        "energy_max": max(float(r.get("energy") or 0.0) for r in rows),
        "energy_min": min(float(r.get("energy") or 0.0) for r in rows),
    }
    net_after_first = None
    if meals:
        net_after_first = {
            "nutrition": round(sum(float(r.get("nutrition") or 0.0) for r in post), 4),
            "expense_negative": delta_sum(post, "delta_energy_expense"),
            "recovery_positive": delta_sum(post, "delta_energy_recovery"),
            "delta_energy_realised": delta_sum(post, "delta_energy"),
        }

    episodes = funnel.exhaustion_episodes(rows)
    gated = sum(1 for r in rows if r.get("gate") == "exhaustion")

    # Founder contrast in the same extended window (not independent replicates).
    founder_meals = {aid: sum(1 for r in payload["streams"][aid]
                              if r["ev"] == "eat" and r["st"] == "success") for aid in founders}

    return {
        "seed": seed,
        "child": child,
        "decisions": len(rows),
        "meals_total": len(meals),
        "meals_after_first": max(0, len(meals) - 1),
        "first_meal_tick": first_meal_tick,
        "first_meal_tick_original_window": FIRST_MEAL_TICK.get(seed),
        "meal_rows": [{"t": m["t"], "target": m.get("et"), "nutrition": m.get("nutrition"),
                       "reward": m.get("reward"), "d_food": m.get("d_food"),
                       "mem_count": m.get("mem_count"), "mem_eat_pos": m.get("mem_eat_pos"),
                       "classification": m["classification"],
                       "post_eat": round(float((m.get("post_mask_verb_probs") or {}).get("eat") or 0.0), 4)}
                      for m in meal_rows],
        "eat_engram_writes": len(eat_writes),
        "contact_opportunities": len(opp_rows),
        "contact_opportunities_after_first_meal": sum(
            1 for o in opp_rows if first_meal_tick is not None and o["t"] > first_meal_tick),
        "opportunities_with_eat_rank_1": sum(1 for o in opp_rows if o["rank"] == 1),
        "opportunities_with_eat_on_food": sum(1 for o in opp_rows if o["proposed_on_food"]),
        "contact_opportunity_detail": opp_rows,
        "retrieval_all": retrieval_stats(rows),
        "retrieval_post_first_meal": retrieval_stats(post),
        "contact_eat_probability_with_positive_memory": {
            "rows": len(pos_opp),
            "median_post_eat": _median([o["post_eat"] for o in pos_opp]),
            "max_post_eat": max([o["post_eat"] for o in pos_opp], default=None),
        },
        "contact_eat_probability_without_positive_memory": {
            "rows": len(no_opp),
            "median_post_eat": _median([o["post_eat"] for o in no_opp]),
            "max_post_eat": max([o["post_eat"] for o in no_opp], default=None),
            "eat_rank_1": sum(1 for o in no_opp if o["rank"] == 1),
        },
        "energy": {**energy, "net_after_first_meal": net_after_first},
        "exhaustion_episodes": len(episodes),
        "exhaustion_gated_decisions": gated,
        "founder_meals_total": founder_meals,
        "final_energy": rows[-1].get("energy"),
    }


def _median(values: List[float]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return round(ordered[mid], 4)
    return round((ordered[mid - 1] + ordered[mid]) / 2.0, 4)


def main() -> None:
    args = sys.argv[1:]
    out_dir = ARTIFACT_DIR
    if "--out" in args:
        index = args.index("--out")
        out_dir = Path(args[index + 1]).resolve()
    seeds = sorted(int(p.stem.split("-")[1]) for p in (ARTIFACT_DIR / "traces").glob("seed-*.json"))
    per_seed = {}
    for seed in seeds:
        payload = load(ARTIFACT_DIR / "traces" / f"seed-{seed}.json")
        per_seed[seed] = summarize_seed(seed, payload)
        s = per_seed[seed]
        print(f"seed {seed}: {s['meals_total']} meals ({s['meals_after_first']} after the first), "
              f"{s['contact_opportunities']} contact opportunities, "
              f"eat rank 1 in {s['opportunities_with_eat_rank_1']}, "
              f"positive-memory rows {s['retrieval_post_first_meal']['rows_with_positive_eat_memory_retrieved']}"
              f"/{s['retrieval_post_first_meal']['rows']}, "
              f"exhaustion episodes {s['exhaustion_episodes']}, final energy {s['final_energy']}")
    write_json(out_dir / "continuation.json",
               {"seeds": seeds, "first_meal_tick_declared": FIRST_MEAL_TICK,
                "per_seed": per_seed,
                "note": "Post-hoc continuation of seeds selected because a lucky meal had already "
                        "occurred in the original window. Not a confirmatory sample."})


if __name__ == "__main__":
    main()
