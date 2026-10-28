"""E1 analysis: does one authored meal at birth bootstrap feeding?

Reads the ten E1 traces (starter food ON, seeds 81-90, 1,500 decisions) and the
matched continuation control (same seeds, same length, starter food OFF) and applies
the interpretation rule fixed in `docs/NEWBORN-STARTER-FOOD-PROTOCOL-20261028.md`.

Analysis only: no simulation, no rewriting, no memory injection.

Usage:
    python analyze_starter.py [--e1 DIR] [--control DIR] [--out DIR]
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO / "artifacts" / "hungry-mochling-20261027" / "harness"))

import funnel  # noqa: E402

SEEDS = [81, 82, 83, 84, 85, 86, 87, 88, 89, 90]
STARTER_PREFIX = "starter_berry"
CONTROL_DIR = REPO / "artifacts" / "newborn-first-meal-20261027" / "traces"


def load_trace(path_stem: Path) -> Dict[str, Any]:
    """Read a trace as .json.gz (packed) or plain .json (during collection)."""
    packed = path_stem.with_suffix(".json.gz")
    if packed.exists():
        with gzip.open(packed, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    plain = path_stem.with_suffix(".json")
    if plain.exists():
        return json.loads(plain.read_text())
    raise FileNotFoundError(f"no trace at {packed} or {plain}")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def controller_meals(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Genuine meals only: controller-proposed, executed, success, real nutrition."""
    return [dict(r, index=i) for i, r in enumerate(rows)
            if r.get("src") == "controller"
            and r.get("ev") == "eat"
            and r.get("st") == "success"
            and float(r.get("nutrition") or 0.0) > 0.0]


def is_starter(entity_id: Optional[str]) -> bool:
    return bool(entity_id) and str(entity_id).startswith(STARTER_PREFIX)


def summarize_seed(seed: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    child = payload["child_ids"][0]
    rows = payload["streams"][child]
    founder_rows = {aid: rs for aid, rs in payload["streams"].items() if aid != child}

    meals = controller_meals(rows)
    starter_meals = [m for m in meals if is_starter(m.get("et"))]
    other_meals = [m for m in meals if not is_starter(m.get("et"))]

    # The starter berry's fate: who consumed it, and when. `None` means nobody did
    # (food entities are removed only by a real executed eat).
    consumed: Optional[Dict[str, Any]] = None
    for r in rows + [r for rs in founder_rows.values() for r in rs]:
        if r.get("ev") == "eat" and r.get("st") == "success" and is_starter(r.get("et")):
            candidate = {"t": r["t"], "actor": r["a"], "nutrition": r.get("nutrition")}
            if consumed is None or candidate["t"] < consumed["t"]:
                consumed = candidate
    consumed_tick = consumed["t"] if consumed else 0

    # Predeclared rule: unassisted meals are counted after the starter is consumed,
    # or from birth when it never is. Both variants are reported so nothing depends
    # on the wording: with a first-decision starter meal they are identical.
    unassisted = [m for m in other_meals if m["t"] > consumed_tick]
    unassisted_from_birth = other_meals

    # Did the child actually see food at its feet on its first recorded decision?
    first_row = rows[0] if rows else {}
    birth_food = [e for e in (first_row.get("edible") or []) if is_starter(e.get("id"))]

    # Was the starter meal chosen, not merely inherited? The mask rule masks
    # `approach` at contact, so an eat at contact can look mask-driven; record the
    # post-mask eat probability and the winning verb to keep that visible.
    def meal_detail(m: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "t": m["t"], "target": m.get("et"), "is_starter": is_starter(m.get("et")),
            "nutrition": m.get("nutrition"), "source": m.get("src"),
            "post_eat": round(float((m.get("post_mask_verb_probs") or {}).get("eat") or 0.0), 4),
            "mem_count": m.get("mem_count"), "mem_eat_pos": m.get("mem_eat_pos"),
            "gate": m.get("gate"), "energy": m.get("energy"), "hunger": m.get("hunger"),
            "d_food": m.get("d_food"),
        }

    retrieval_after_starter = None
    if starter_meals:
        after = [r for r in rows if r["t"] > starter_meals[0]["t"]]
        with_pos = [r for r in after if int(r.get("mem_eat_pos") or 0) > 0]
        retrieval_after_starter = {
            "rows": len(after),
            "rows_with_positive_eat_memory": len(with_pos),
            "share": round(len(with_pos) / len(after), 4) if after else None,
        }

    energy_first = float(rows[0].get("energy") or 0.0) if rows else None
    energy_last = float(rows[-1].get("energy") or 0.0) if rows else None
    realised = round(sum(float((r.get("deltas") or {}).get("delta_energy") or 0.0)
                         for r in rows), 4)

    return {
        "seed": seed,
        "child": child,
        "starter_food": bool(payload.get("starter_food")),
        "decisions": len(rows),
        "birth_tick": payload.get("birth_tick"),
        "first_row_tick": first_row.get("t"),
        "birth_food_seen": birth_food,
        "starter_consumed": consumed,
        "starter_consumed_by_child": bool(consumed and consumed["actor"] == child),
        "starter_contested_by_founder": bool(consumed and consumed["actor"] != child),
        "first_meal": meal_detail(meals[0]) if meals else None,
        "first_meal_is_starter": bool(meals and is_starter(meals[0].get("et"))),
        "starter_meals": [meal_detail(m) for m in starter_meals],
        "meals_total": len(meals),
        "unassisted_meals": len(unassisted),
        "unassisted_from_birth": len(unassisted_from_birth),
        "unassisted_meal_rows": [meal_detail(m) for m in unassisted],
        "meal_rows": [meal_detail(m) for m in meals],
        "eat_engram_writes": sum(1 for r in rows
                                 if r.get("ev") == "eat" and r.get("st") == "success"),
        "exhaustion_episodes": funnel.exhaustion_episodes(rows),
        "gated_decisions": sum(1 for r in rows if r.get("gate")),
        "retrieval_after_starter": retrieval_after_starter,
        "energy": {
            "energy_first": energy_first,
            "energy_last": energy_last,
            "energy_change_observed": (round(energy_last - energy_first, 4)
                                       if energy_first is not None else None),
            "delta_energy_realised_total": realised,
            "nutrition_gained_total": round(sum(float(m.get("nutrition") or 0.0)
                                                for m in meals), 4),
        },
        "founder_meals_total": sum(len(controller_meals(rs)) for rs in founder_rows.values()),
    }


def summarize_control(seed: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    child = payload["child_ids"][0]
    rows = payload["streams"][child]
    meals = controller_meals(rows)
    return {
        "seed": seed,
        "meals_total": len(meals),
        # The control has no starter berry, so every meal is an unassisted meal.
        "unassisted_meals": len(meals),
        "first_meal_tick": meals[0]["t"] if meals else None,
        "decisions": len(rows),
        "exhaustion_episodes": funnel.exhaustion_episodes(rows),
        "gated_decisions": sum(1 for r in rows if r.get("gate")),
        "energy_first": float(rows[0].get("energy") or 0.0) if rows else None,
        "energy_last": float(rows[-1].get("energy") or 0.0) if rows else None,
    }


def main() -> None:
    args = sys.argv[1:]
    e1_dir = ARTIFACT_DIR
    control_dir = CONTROL_DIR
    out_dir = ARTIFACT_DIR
    for flag, cast in (("--e1", Path), ("--control", Path), ("--out", Path)):
        if flag in args:
            index = args.index(flag)
            value = cast(args[index + 1]).resolve()
            del args[index:index + 2]
            if flag == "--e1":
                e1_dir = value
            elif flag == "--control":
                control_dir = value
            else:
                out_dir = value

    per_seed: Dict[str, Any] = {}
    control: Dict[str, Any] = {}
    for seed in SEEDS:
        per_seed[str(seed)] = summarize_seed(seed, load_trace(e1_dir / "traces" / f"seed-{seed}"))
        control[str(seed)] = summarize_control(seed, load_trace(control_dir / f"seed-{seed}"))

    seeds_with_controller_meal = [s for s, row in per_seed.items()
                                  if row["first_meal_is_starter"]]
    seeds_with_any_meal = [s for s, row in per_seed.items() if row["meals_total"]]
    seeds_bootstrapped = [s for s, row in per_seed.items()
                          if row["first_meal_is_starter"] and row["unassisted_meals"] > 0]
    beats_control = [s for s, row in per_seed.items()
                     if row["unassisted_from_birth"] > control[s]["meals_total"]]
    contested = [s for s, row in per_seed.items() if row["starter_contested_by_founder"]]

    totals = {
        "e1_meals_total": sum(row["meals_total"] for row in per_seed.values()),
        "e1_starter_meals": sum(len(row["starter_meals"]) for row in per_seed.values()),
        "e1_unassisted_meals": sum(row["unassisted_meals"] for row in per_seed.values()),
        "control_meals_total": sum(row["meals_total"] for row in control.values()),
        "e1_seeds_with_any_meal": len(seeds_with_any_meal),
        "control_seeds_with_any_meal": sum(1 for row in control.values() if row["meals_total"]),
    }

    # The interpretation rule is applied mechanically and reported, not editorialised.
    verdict = {
        "environment_produces_first_meal": bool(seeds_with_controller_meal),
        "seeds_first_meal_on_starter": seeds_with_controller_meal,
        "bootstraps_feeding": bool(seeds_bootstrapped),
        "seeds_bootstrapped": seeds_bootstrapped,
        "seeds_beating_matched_control": beats_control,
        "starter_contested_by_founder": contested,
        "no_bootstrap": bool(seeds_with_controller_meal) and not seeds_bootstrapped,
        "per_seed_comparison": {
            s: {"e1_unassisted_from_birth": per_seed[s]["unassisted_from_birth"],
                "e1_unassisted_after_consumption": per_seed[s]["unassisted_meals"],
                "control_meals": control[s]["meals_total"],
                "e1_first_meal_tick": (per_seed[s]["first_meal"] or {}).get("t"),
                "control_first_meal_tick": control[s]["first_meal_tick"]}
            for s in per_seed},
    }

    write_json(out_dir / "starter.json", {
        "note": ("E1: starter food ON, seeds 81-90, 1500 decisions, matched against the "
                 "already-collected no-starter continuation control. Rule fixed in "
                 "docs/NEWBORN-STARTER-FOOD-PROTOCOL-20261028.md before the run."),
        "seeds": SEEDS,
        "totals": totals,
        "verdict": verdict,
        "per_seed": per_seed,
        "control": control,
    })
    print(json.dumps({"totals": totals, "verdict": verdict["seeds_bootstrapped"]}, indent=1))


if __name__ == "__main__":
    main()
