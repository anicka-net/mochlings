"""Observational ecology analysis: where feeding places form, and how stable they are.

Reads the passive history dumps from `ecology.py` and reports descriptive
measurements only. It does not call a hotspot a garden, a territory or a
tradition, and it does not test a mechanism it cannot observe.

Questions (A4 of the mission):

1. Do stable feeding hotspots arise repeatedly across seeds?
2. Are they explained by food regrowth, by initial spawn geometry, or by creature
   activity?
3. Do several organisms share the same hotspot?
4. How stable are the hotspots inside a single run?
5. Does changing the environment change where organisms spend time without a new
   policy? (Answered from the E1/continuation traces, which record positions for
   the same seeds with and without the starter berry.)

Usage:
    python analyze_ecology.py [--runs DIR] [--out DIR]
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
REPO = HERE.parent.parent.parent

RUN_SEEDS = [81, 82, 83, 84, 85, 86]
TOP_K = 5


def load_run(path_stem: Path) -> Dict[str, Any]:
    packed = path_stem.with_suffix(".json.gz")
    if packed.exists():
        with gzip.open(packed, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path_stem.with_suffix(".json").read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def cell_of(position: Dict[str, float], cell: float = 1.0) -> Tuple[int, int]:
    return (int(float(position["x"]) // cell), int(float(position["y"]) // cell)) 


def consumption_cells(events: List[Dict[str, Any]]) -> Counter:
    return Counter(tuple(event["cell"]) for event in events
                   if event["kind"] == "resource_use")


def regrowth_cells(events: List[Dict[str, Any]]) -> Counter:
    return Counter(tuple(event["cell"]) for event in events
                   if event["kind"] == "resource_availability")


def actor_time_cells(events: List[Dict[str, Any]]) -> Counter:
    return Counter(tuple(event["cell"]) for event in events
                   if event["kind"] == "actor_activity")


def split_half_jaccard(events: List[Dict[str, Any]], kind: str,
                       k: int = TOP_K) -> Optional[float]:
    """Top-k agreement between the first and second half of the recorded window."""
    if not events:
        return None
    ticks = sorted({event["tick"] for event in events})
    midpoint = ticks[len(ticks) // 2]
    first = Counter(tuple(event["cell"]) for event in events
                    if event["kind"] == kind and event["tick"] <= midpoint)
    second = Counter(tuple(event["cell"]) for event in events
                     if event["kind"] == kind and event["tick"] > midpoint)
    if not first or not second:
        return None
    top_first = {cell for cell, _ in first.most_common(k)}
    top_second = {cell for cell, _ in second.most_common(k)}
    return round(len(top_first & top_second) / len(top_first | top_second), 3)


def summarize_seed(payload: Dict[str, Any]) -> Dict[str, Any]:
    events = payload["history"]["events"]
    cell = float(payload["history"].get("cell") or 1.0)
    consumption = consumption_cells(events)
    regrowth = regrowth_cells(events)
    activity = actor_time_cells(events)

    # Per-cell actor identity for consumption: who ate in that cell.
    eaters: Dict[Tuple[int, int], set] = defaultdict(set)
    nutrition: Dict[Tuple[int, int], float] = defaultdict(float)
    for event in events:
        if event["kind"] != "resource_use":
            continue
        key = tuple(event["cell"])
        eaters[key].add(event.get("actor_id"))
        nutrition[key] += float(event.get("nutrition") or 0.0)

    initial_food_cells = Counter(
        cell_of(item, cell) for item in (payload["initial"]["food"] or {}).values())

    top_consumption = consumption.most_common(TOP_K)
    rows = []
    for cell_key, count in top_consumption:
        rows.append({
            "cell": list(cell_key),
            "meals": count,
            "nutrition": round(nutrition[cell_key], 4),
            "distinct_eaters": len(eaters[cell_key]),
            "eaters": sorted(eaters[cell_key]),
            "regrowth_events_here": int(regrowth.get(cell_key, 0)),
            "activity_decisions_here": int(activity.get(cell_key, 0)),
            "was_initial_food_cell": bool(initial_food_cells.get(cell_key, 0)),
            "initial_food_entities_here": int(initial_food_cells.get(cell_key, 0)),
        })

    # Four mutually exclusive classes, so the four counts must sum to the meals
    # total. (An earlier version counted the initial-food class twice, once as a
    # subset of itself, and produced a negative "other" residual.)
    meals_total = sum(consumption.values())
    in_both = sum(count for cell_key, count in consumption.items()
                  if regrowth.get(cell_key, 0) > 0 and initial_food_cells.get(cell_key, 0) > 0)
    in_initial_only = sum(count for cell_key, count in consumption.items()
                          if initial_food_cells.get(cell_key, 0) > 0
                          and regrowth.get(cell_key, 0) == 0)
    in_regrowth_cells = sum(count for cell_key, count in consumption.items()
                            if regrowth.get(cell_key, 0) > 0 and initial_food_cells.get(cell_key, 0) == 0)
    elsewhere = sum(count for cell_key, count in consumption.items()
                    if regrowth.get(cell_key, 0) == 0 and initial_food_cells.get(cell_key, 0) == 0)
    assert in_both + in_initial_only + in_regrowth_cells + elsewhere == meals_total

    shared_cells = sum(1 for cell_key in consumption if len(eaters[cell_key]) >= 2)
    return {
        "seed": payload["seed"],
        "decisions": payload["decisions"],
        "window": payload["snapshot"]["window"],
        "meals_total": meals_total,
        "consumption_cells": len(consumption),
        "shared_consumption_cells": shared_cells,
        "top_consumption_cells": rows,
        "explained": {
            "in_regrowth_only_cells": in_regrowth_cells,
            "in_initial_food_only_cells": in_initial_only,
            "in_both_cells": in_both,
            "in_other_cells": elsewhere,
        },
        "stability": {
            "consumption_top5_jaccard": split_half_jaccard(events, "resource_use"),
            "regrowth_top5_jaccard": split_half_jaccard(events, "resource_availability"),
            "activity_top5_jaccard": split_half_jaccard(events, "actor_activity"),
        },
        "counts": {
            "resource_use": sum(1 for e in events if e["kind"] == "resource_use"),
            "resource_availability": sum(1 for e in events if e["kind"] == "resource_availability"),
            "actor_activity": sum(1 for e in events if e["kind"] == "actor_activity"),
            "object_movement": sum(1 for e in events if e["kind"] == "object_movement"),
            "caretaker_activity": sum(1 for e in events if e["kind"] == "caretaker_activity"),
            "family_event": sum(1 for e in events if e["kind"] == "family_event"),
        },
        "nutrition_consumed": round(payload["snapshot"]["categories"]["resource_use"]
                                    ["nutrition_consumed"], 4),
    }


def occupancy_shift() -> Dict[str, Any]:
    """Question 5: does the environment change where they spend time?

    Uses the already-collected traces: the same ten seeds with and without the
    authored starter berry. No new runs, no policy change — only the world differs.
    """
    rows = {}
    rows_path = REPO / "artifacts" / "newborn-first-meal-20261027" / "traces"
    e1_path = REPO / "artifacts" / "newborn-starter-food-20261028" / "traces"
    for seed in (81, 82, 83, 84, 85, 86, 87, 88, 89, 90):
        def median_distance(path: Path, packed: bool) -> Optional[float]:
            try:
                if packed:
                    with gzip.open(path, "rt", encoding="utf-8") as handle:
                        payload = json.load(handle)
                else:
                    payload = json.loads(path.read_text())
            except FileNotFoundError:
                return None
            child = payload["child_ids"][0]
            rows_ = payload["streams"][child]
            nest = payload.get("nest_pos") or {"x": 3.5, "y": 12.2}
            if isinstance(nest, dict) and "x" in nest:
                nx, ny = float(nest["x"]), float(nest["y"])
            else:
                nx, ny = 3.5, 12.2
            distances = sorted(((float(r["x"]) - nx) ** 2 + (float(r["y"]) - ny) ** 2) ** 0.5
                               for r in rows_)
            return round(distances[len(distances) // 2], 2)

        without = median_distance(rows_path / f"seed-{seed}.json.gz", packed=True)
        with_starter = median_distance(e1_path / f"seed-{seed}.json.gz", packed=True)
        rows[str(seed)] = {"median_distance_from_nest_without": without,
                           "median_distance_from_nest_with_starter": with_starter}
    return {"note": ("Same seeds, same controller, same length; only the world differs "
                     "(one authored berry at the birth spot in the second arm)."),
            "per_seed": rows}


def main() -> None:
    args = sys.argv[1:]
    runs_dir = ARTIFACT_DIR / "runs"
    out_dir = ARTIFACT_DIR
    for flag, cast in (("--runs", Path), ("--out", Path)):
        if flag in args:
            index = args.index(flag)
            value = cast(args[index + 1]).resolve()
            del args[index:index + 2]
            if flag == "--runs":
                runs_dir = value
            else:
                out_dir = value

    per_seed: Dict[str, Any] = {}
    for seed in RUN_SEEDS:
        path = runs_dir / f"seed-{seed}"
        if not (path.with_suffix(".json").exists() or path.with_suffix(".json.gz").exists()):
            continue
        per_seed[str(seed)] = summarize_seed(load_run(path))

    # Cross-seed repetition: which cells are top-5 feeding cells in more than one seed?
    shared_cells: Counter = Counter()
    for row in per_seed.values():
        for cell_row in row["top_consumption_cells"]:
            shared_cells[tuple(cell_row["cell"])] += 1

    totals = {
        "seeds_analysed": len(per_seed),
        "meals_total": sum(r["meals_total"] for r in per_seed.values()),
        "consumption_cells_total": sum(r["consumption_cells"] for r in per_seed.values()),
        "shared_consumption_cells_total": sum(r["shared_consumption_cells"]
                                              for r in per_seed.values()),
        "cells_in_top5_of_more_than_one_seed": sorted(
            [{"cell": list(cell), "seeds": count}
             for cell, count in shared_cells.items() if count > 1],
            key=lambda item: (-item["seeds"], item["cell"])),
        "explained_totals": {
            key: sum(r["explained"][key] for r in per_seed.values())
            for key in ("in_regrowth_only_cells", "in_initial_food_only_cells",
                        "in_both_cells", "in_other_cells")},
        # Upper-middle element of the sorted per-seed values, no interpolation.
        "stability_medians": {
            key: sorted([r["stability"][key] for r in per_seed.values()
                         if r["stability"][key] is not None])
            for key in ("consumption_top5_jaccard", "regrowth_top5_jaccard",
                        "activity_top5_jaccard")},
        "median_convention": "upper-middle element of the sorted values, no interpolation",
    }

    write_json(out_dir / "ecology.json", {
        "note": ("Observational ecology over passive spatial histories. Descriptive "
                 "measurements only; no claim about gardens, territories or traditions."),
        "grid_cell_metres": 1.0,
        "seeds": RUN_SEEDS,
        "totals": totals,
        "per_seed": per_seed,
        "occupancy_shift": occupancy_shift(),
    })
    print(json.dumps({"seeds": len(per_seed), "meals": totals["meals_total"],
                      "shared_cells": totals["shared_consumption_cells_total"]}, indent=1))


if __name__ == "__main__":
    main()
