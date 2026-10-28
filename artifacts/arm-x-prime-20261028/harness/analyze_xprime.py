"""X' analysis: did the newborn perceive, target, approach and eat food beyond reach?

Reads the collected traces and reports, per seed and per arm, the ten facts fixed in
`docs/ARM-X-PRIME-PROTOCOL-20261028.md` §3, then the three interpretation levels of §5.
Nothing here decides what any creature does; every number is a transformation of recorded
decision rows.

Usage:
    python analyze_xprime.py traces/
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

AUTHORED_ID = "arm_x_prime_food_1"
EAT_REACH = 1.4
CONTACT_THRESHOLD = 0.25


def load(directory: Path) -> Dict[str, Dict[int, Dict[str, Any]]]:
    out: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for path in sorted(directory.glob("arm-*/seed-*.json.gz")):
        payload = json.loads(gzip.decompress(path.read_bytes()).decode())
        out.setdefault(payload["arm"], {})[payload["seed"]] = payload
    return out


def is_child_meal(row: Dict[str, Any], authored_only: bool = False) -> bool:
    if row.get("ev") != "eat" or row.get("st") != "success":
        return False
    if float(row.get("nutrition") or 0.0) <= 0.0:
        return False
    if authored_only:
        return row.get("et") == AUTHORED_ID
    return True


def chain(payload: Dict[str, Any]) -> Dict[str, Any]:
    """The ten separate facts for one seed, plus the level-1 conjunction.

    The child's first decision happens during the paused family preparation (pause/step),
    so its rows live in `preparation_streams` rather than in the running stream. Those
    rows are the same decisions either way -- a paused step advances exactly one cognition
    boundary -- but they must be included or the first approach would be invisible.
    """
    child = payload["child_ids"][0]
    warmup = payload.get("preparation_streams", {}).get(child) or []
    rows = warmup + payload["streams"][child]
    founders = payload.get("founder_ids") or []

    perceived_rows = [row for row in rows if row.get("perceived_authored")]
    targeted_rows = [row for row in rows if row.get("pt") == AUTHORED_ID]
    beyond_reach_approaches = [
        row for row in rows
        if row.get("ev") == "approach" and row.get("et") == AUTHORED_ID
        and row.get("d_authored") is not None and float(row["d_authored"]) > EAT_REACH]

    approach_reduced = None
    if beyond_reach_approaches:
        first = beyond_reach_approaches[0]
        index = rows.index(first)
        if index + 1 < len(rows):
            after = rows[index + 1].get("d_authored")
            approach_reduced = (after is not None
                                and float(after) < float(first["d_authored"]))

    authored_meals = [row for row in rows if is_child_meal(row, authored_only=True)]
    first_meal = authored_meals[0] if authored_meals else None

    positive_engram_rows = [row for row in rows
                            if row.get("retrieved_eat_positive") and row.get("mem_eat_pos", 0) > 0]
    first_retrieval = positive_engram_rows[0] if positive_engram_rows else None
    if first_meal and first_retrieval and first_retrieval.get("t") <= first_meal.get("t"):
        first_retrieval = next((row for row in positive_engram_rows
                                if row.get("t") > first_meal.get("t")), None)

    other_meals = [row for row in rows
                   if is_child_meal(row) and row.get("et") != AUTHORED_ID
                   and row.get("src") == "controller"]
    contact_opportunities = [row for row in rows
                             if row.get("d_food") is not None
                             and float(row["d_food"]) <= EAT_REACH]
    eat_proposals_at_contact = [row for row in contact_opportunities
                                if row.get("pv") == "eat"]
    episodes = payload.get("exhaustion_episodes", {}).get(child) or []

    founder_authored_meals = [
        {"founder": actor_id, "tick": row["t"]}
        for actor_id in founders
        for row in payload["streams"].get(actor_id, [])
        if is_child_meal(row, authored_only=True)]

    meal_raw_eat = None
    meal_approach_masked = None
    if first_meal:
        meal_raw_eat = (first_meal.get("raw_verb_probs") or {}).get("eat")
        meal_approach_masked = bool(first_meal.get("approach_masked"))

    min_distance = min((float(row["d_authored"]) for row in rows
                        if row.get("d_authored") is not None), default=None)

    level1 = bool(perceived_rows and targeted_rows and beyond_reach_approaches
                  and approach_reduced and first_meal)

    return {
        "seed": payload["seed"],
        "arm": payload["arm"],
        "child": child,
        "decisions": len(rows),
        "perceived_authored": bool(perceived_rows),
        "first_perceived_tick": perceived_rows[0]["t"] if perceived_rows else None,
        "perceived_rows": len(perceived_rows),
        "targeted_authored": bool(targeted_rows),
        "first_targeted_tick": targeted_rows[0]["t"] if targeted_rows else None,
        "targeted_rows": len(targeted_rows),
        "approach_beyond_reach_rows": len(beyond_reach_approaches),
        "first_approach_tick": beyond_reach_approaches[0]["t"] if beyond_reach_approaches else None,
        "approach_reduced_distance": approach_reduced,
        "min_distance_to_authored_m": round(min_distance, 3) if min_distance is not None else None,
        "authored_meals": len(authored_meals),
        "first_authored_meal_tick": first_meal["t"] if first_meal else None,
        "meal_raw_eat_prob": meal_raw_eat,
        "meal_approach_masked": meal_approach_masked,
        "positive_engram_retrieval_tick": first_retrieval["t"] if first_retrieval else None,
        "other_controller_meals": len(other_meals),
        "total_controller_meals": len([r for r in rows if is_child_meal(r)
                                       and r.get("src") == "controller"]),
        "contact_opportunities": len(contact_opportunities),
        "eat_proposals_at_contact": len(eat_proposals_at_contact),
        "exhaustion_episodes": len(episodes),
        "final_energy": round(float(rows[-1].get("energy") or 0.0), 4) if rows else None,
        "founder_authored_meals": founder_authored_meals,
        "level1_autonomous_food_seeking": level1,
    }


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_arm.setdefault(row["arm"], []).append(row)

    def arm_summary(items: List[Dict[str, Any]], arm: str) -> Dict[str, Any]:
        level1 = [item for item in items if item["level1_autonomous_food_seeking"]]
        return {
            "arm": arm,
            "seeds": len(items),
            "seeds_level1": len(level1),
            "seeds_level1_list": [item["seed"] for item in level1],
            "child_meals": sum(item["total_controller_meals"] for item in items),
            "authored_meals": sum(item["authored_meals"] for item in items),
            "contact_opportunities": sum(item["contact_opportunities"] for item in items),
            "eat_proposals_at_contact": sum(item["eat_proposals_at_contact"] for item in items),
            "exhaustion_episodes": sum(item["exhaustion_episodes"] for item in items),
            "seeds_with_any_meal": sum(1 for item in items if item["total_controller_meals"] > 0),
            "median_first_meal_tick": _median([item["first_authored_meal_tick"] for item in items
                                               if item["first_authored_meal_tick"]]),
            "seeds_perceiving": sum(1 for item in items if item["perceived_authored"]),
            "seeds_targeting": sum(1 for item in items if item["targeted_authored"]),
            "seeds_approaching_beyond_reach": sum(1 for item in items
                                                 if item["approach_beyond_reach_rows"] > 0),
            "seeds_approach_reduced_distance": sum(1 for item in items
                                                   if item["approach_reduced_distance"]),
            "mean_final_energy": round(sum(float(item["final_energy"] or 0.0)
                                           for item in items) / max(1, len(items)), 4),
        }

    return {"arms": {arm: arm_summary(items, arm) for arm, items in by_arm.items()}}


def _median(values: List[Any]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return round((ordered[middle - 1] + ordered[middle]) / 2.0, 1)


def main() -> None:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else
                     Path(__file__).resolve().parent.parent / "traces")
    traces = load(directory)
    if not traces:
        raise SystemExit(f"no traces under {directory}")
    rows = [chain(payload) for seed_map in traces.values() for payload in seed_map.values()]
    rows.sort(key=lambda row: (row["seed"], row["arm"]))
    summary = summarise(rows)
    out = directory.parent / "xprime.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows},
                              indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=1, sort_keys=True))
    print()
    for row in rows:
        print(f"seed {row['seed']} arm {row['arm']}: perceived={row['perceived_authored']} "
              f"targeted={row['targeted_authored']} approaches_beyond={row['approach_beyond_reach_rows']} "
              f"reduced={row['approach_reduced_distance']} authored_meals={row['authored_meals']} "
              f"other_meals={row['other_controller_meals']} level1={row['level1_autonomous_food_seeking']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
