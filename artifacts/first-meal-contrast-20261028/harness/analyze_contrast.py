"""Analysis of the preregistered E1b first-meal contrast (protocol 2026-10-28).

Answers the protocol's §5 measurements and applies the §6 interpretation rule
mechanically. Every rate carries its denominator; the seed is the unit.

Inputs
    traces/arm-{N,O,R}/seed-{82..89}.json.gz    the 24 runs
Outputs
    contrast.json                               per-seed rows, totals, rule outcome
and, if captures exist, a read-only reward-flip counterfactual over the child's
later eat decisions that retrieved an eat engram.

Usage
    python analyze_contrast.py [--dir DIR]
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
HUNGRY = HERE.parent.parent / "hungry-mochling-20261027" / "harness"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HUNGRY))

import snapshot_probe as probe  # noqa: E402

ARMS = ("N", "O", "R")
SEEDS = (82, 83, 84, 85, 86, 87, 88, 89)
AUTHORED_PREFIX = "birth_food_"
CONTACT_THRESHOLD = 0.25
EAT_REACH = 1.4
FAR_FROM_BIRTH = 2.0


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def load_payload(path: Path) -> Dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text())


def trace_path(root: Path, arm: str, seed: int) -> Optional[Path]:
    """A packed trace wins only if there is no plain one for the same run."""
    plain = root / "traces" / f"arm-{arm}" / f"seed-{seed}.json"
    if plain.exists():
        return plain
    packed = root / "traces" / f"arm-{arm}" / f"seed-{seed}.json.gz"
    if packed.exists():
        return packed
    return None


# --------------------------------------------------------------------------
# per-run measurements
# --------------------------------------------------------------------------

def is_meal(row: Dict[str, Any]) -> bool:
    """A genuine meal: the controller chose it, it executed, it fed the animal."""
    return (row.get("src") == "controller" and row.get("ev") == "eat"
            and row.get("st") == "success" and float(row.get("nutrition") or 0.0) > 0.0)


def authored_ids(payload: Dict[str, Any]) -> set:
    food = (payload.get("birth_geometry") or {}).get("food") or {}
    return {entity_id for entity_id in food if entity_id.startswith(AUTHORED_PREFIX)}


def birth_point(payload: Dict[str, Any]) -> Optional[Dict[str, float]]:
    child = payload["child_ids"][0]
    for row in payload.get("preparation_streams", {}).get(child, []) or []:
        return {"x": float(row.get("x") or 0.0), "y": float(row.get("y") or 0.0)}
    return None


def distance(row: Dict[str, Any], point: Dict[str, float]) -> float:
    return ((float(row.get("x") or 0.0) - point["x"]) ** 2
            + (float(row.get("y") or 0.0) - point["y"]) ** 2) ** 0.5


def summarize_run(payload: Dict[str, Any]) -> Dict[str, Any]:
    child = payload["child_ids"][0]
    rows = payload["streams"][child]
    authored = authored_ids(payload)
    origin = birth_point(payload)
    founders = set(payload["founder_ids"])

    # The child's first genuine meal on the authored food.
    authored_meal = next((r for r in rows
                          if r.get("et") in authored and is_meal(r)), None)
    authored_tick = authored_meal.get("t") if authored_meal else None
    raw_eat = float(((authored_meal or {}).get("raw_verb_probs") or {}).get("eat") or 0.0)
    post_eat = float(((authored_meal or {}).get("post_mask_verb_probs") or {}).get("eat") or 0.0)

    # Positive engram retrieval. `mem_eat_pos` counts retrieved eat engrams with
    # reward > 0, so this is "a positive eat engram was returned", not "one exists".
    after = [r for r in rows if authored_tick is not None and r["t"] > authored_tick]
    first_pos_retrieval = next((r["t"] for r in after if int(r.get("mem_eat_pos") or 0) > 0), None)
    eat_decisions_after = [r for r in after if r.get("pv") == "eat"]
    eat_decisions_with_pos = [r for r in eat_decisions_after if int(r.get("mem_eat_pos") or 0) > 0]

    # Later meals, split by whether the food can be the authored entity or its regrowth.
    later_meals = [r for r in after if is_meal(r)]
    unsupported = [r for r in later_meals if r.get("et") not in authored]
    far_meals = [r for r in later_meals
                 if origin is not None and distance(r, origin) >= FAR_FROM_BIRTH]
    herb_meals = [r for r in later_meals
                  if (r.get("food_slot") or {}).get("shape") == "triangle"]

    # Approach-preceded feeding vs opportunistic: the previous decision's executed verb.
    approach_preceded = 0
    for index, row in enumerate(rows):
        if not is_meal(row) or index == 0:
            continue
        previous = rows[index - 1]
        if previous.get("ev") == "approach" and previous.get("et") == row.get("et"):
            approach_preceded += 1

    opportunities = [r for r in rows
                     if r.get("contact_is_food") and not r.get("gate")]
    unsupported_opportunities = [r for r in opportunities
                                 if authored_tick is not None and r["t"] > authored_tick]
    gated = [r for r in rows if r.get("gate")]

    founder_authored = any(
        r.get("et") in authored and is_meal(r)
        for actor_id in founders
        for r in payload["streams"].get(actor_id, []))

    return {
        "seed": payload["seed"],
        "arm": payload["arm"],
        "rows": len(rows),
        "authored_meal": bool(authored_meal),
        "authored_tick": authored_tick,
        "authored_meal_kind": ("preference-driven" if raw_eat >= 0.5 else "mask-selected")
                               if authored_meal else None,
        "authored_raw_eat": round(raw_eat, 4),
        "authored_post_mask_eat": round(post_eat, 4),
        "founder_ate_authored": founder_authored,
        "first_positive_retrieval_tick": first_pos_retrieval,
        "eat_decisions_after": len(eat_decisions_after),
        "eat_decisions_with_positive_engram": len(eat_decisions_with_pos),
        "meals_total": sum(1 for r in rows if is_meal(r)),
        "unsupported_meals": len(unsupported),
        "far_from_birth_meals": len(far_meals),
        "different_cue_meals": len(herb_meals),
        "approach_preceded_meals": approach_preceded,
        "opportunistic_meals": sum(1 for r in rows if is_meal(r)) - approach_preceded,
        "contact_opportunities": len(opportunities),
        "unsupported_opportunities": len(unsupported_opportunities),
        "unsupported_meals_per_opportunity": (round(len(unsupported)
                                                    / len(unsupported_opportunities), 4)
                                              if unsupported_opportunities else None),
        "gated_share": round(len(gated) / len(rows), 4) if rows else None,
        "exhaustion_episodes": (payload.get("exhaustion_episodes") or {}).get(child),
        "energy_start": round(float((rows[0].get("energy") if rows else 0) or 0.0), 4),
        "energy_end": round(float((rows[-1].get("energy") if rows else 0) or 0.0), 4),
        "captures": len(payload.get("captures") or []),
    }


# --------------------------------------------------------------------------
# read-only counterfactual: flip only the numeric reward of retrieved eat engrams
# --------------------------------------------------------------------------

def flip_reward(memories: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    flipped = json.loads(json.dumps(memories))
    for entry in flipped:
        content = entry.get("content") or {}
        if str(content.get("action_verb") or "").lower() != "eat":
            continue
        delta = content.get("outcome_delta") or {}
        reward = float(delta.get("reward") or 0.0)
        delta["reward"] = 0.0 if reward > 0.0 else 1.7
    return flipped


def counterfactual(payloads: Dict[int, Dict[str, Any]], brain) -> Dict[str, Any]:
    rows = []
    for seed, payload in sorted(payloads.items()):
        for capture in payload.get("captures") or []:
            try:
                batch = probe.build_batch(capture["batch"])
            except Exception:  # noqa: BLE001 - a missing batch channel is a data gap
                continue
            own = probe.verb_probabilities(brain, batch,
                                           probe.build_engrams(capture["memories"]))
            flipped = probe.verb_probabilities(brain, batch,
                                               probe.build_engrams(
                                                   flip_reward(capture["memories"])))
            rows.append({"seed": seed, "arm": payload["arm"], "t": capture["t"],
                         "eat_own": round(float(own.get("eat") or 0.0), 6),
                         "eat_reward_flipped": round(float(flipped.get("eat") or 0.0), 6),
                         "abs_change": round(abs(float(own.get("eat") or 0.0)
                                                 - float(flipped.get("eat") or 0.0)), 6)})
    if not rows:
        return {"rows": 0}
    changes = sorted(row["abs_change"] for row in rows)
    return {
        "rows": len(rows),
        "median_abs_change": changes[len(changes) // 2],
        "max_abs_change": changes[-1],
        "rows_moving_above_0.01": sum(1 for row in rows if row["abs_change"] > 0.01),
        "per_row": rows,
    }


# --------------------------------------------------------------------------
# interpretation rule (protocol §6), applied mechanically
# --------------------------------------------------------------------------

def apply_rule(per_seed: Dict[int, Dict[str, Dict[str, Any]]],
               cf: Dict[str, Any]) -> Dict[str, Any]:
    seeds = sorted(per_seed)

    # Environmental facilitation: arm R's raw meal count exceeds arm O's.
    facilitation = {str(seed): per_seed[seed]["R"]["meals_total"] > per_seed[seed]["O"]["meals_total"]
                    for seed in seeds}
    facilitation_majority = sum(facilitation.values()) > len(seeds) / 2

    # Episodic influence: every clause must hold for that seed.
    moved = {str(row["seed"]) for row in cf.get("per_row", []) if row["abs_change"] > 0.01}
    episodic = {}
    for seed in seeds:
        o = per_seed[seed]["O"]
        n = per_seed[seed]["N"]
        clause_a = bool(o["authored_meal"])
        clause_b = bool(o["first_positive_retrieval_tick"]
                        and o["first_positive_retrieval_tick"] < (o["authored_tick"] or 10 ** 9)
                        or o["eat_decisions_with_positive_engram"] > 0)
        clause_c = str(seed) in moved
        clause_d = (o["unsupported_meals_per_opportunity"] is not None
                    and n["unsupported_meals_per_opportunity"] is not None
                    and o["unsupported_meals_per_opportunity"]
                    > n["unsupported_meals_per_opportunity"])
        episodic[str(seed)] = {"a": clause_a, "b": clause_b, "c": clause_c, "d": clause_d,
                               "supported": clause_a and clause_b and clause_c and clause_d}

    supported = [seed for seed, value in episodic.items() if value["supported"]]

    # Acquired skill, reported as separate components, never as the word alone.
    components = {
        "improves_without_support": sum(1 for seed in seeds
                                        if per_seed[seed]["O"]["unsupported_meals"]
                                        > per_seed[seed]["N"]["unsupported_meals"]),
        "not_explained_by_supply": sum(1 for seed in seeds
                                       if episodic[str(seed)]["d"]),
        "transfers_to_other_cue": sum(1 for seed in seeds
                                      if per_seed[seed]["O"]["different_cue_meals"] > 0),
        "seeds_supported": len(supported),
    }
    skill = (len(supported) >= len(seeds) / 2
             and components["transfers_to_other_cue"] >= len(seeds) / 2
             and components["not_explained_by_supply"] >= len(seeds) / 2)

    # Negative result: arm O shows no improvement over arm N in unsupported meals.
    improved = sum(1 for seed in seeds
                   if per_seed[seed]["O"]["unsupported_meals"]
                   > per_seed[seed]["N"]["unsupported_meals"])
    return {
        "environmental_facilitation": {
            "per_seed": facilitation,
            "majority": facilitation_majority,
        },
        "episodic_influence": {"per_seed": episodic, "supported_seeds": supported},
        "acquired_skill": {"components": components, "supported": bool(skill)},
        "negative_result": improved == 0,
        "seeds_improving_without_support": improved,
    }


def main() -> None:
    args = sys.argv[1:]
    root = ARTIFACT_DIR
    if "--dir" in args:
        root = Path(args[args.index("--dir") + 1]).resolve()

    payloads: Dict[str, Dict[int, Dict[str, Any]]] = {arm: {} for arm in ARMS}
    missing = []
    for arm in ARMS:
        for seed in SEEDS:
            path = trace_path(root, arm, seed)
            if path is None:
                missing.append(f"{arm}/{seed}")
                continue
            payloads[arm][seed] = load_payload(path)

    per_seed = {seed: {arm: summarize_run(payloads[arm][seed])
                       for arm in ARMS if seed in payloads[arm]}
                for seed in SEEDS if all(seed in payloads[arm] for arm in ARMS)}

    cf = {"rows": 0}
    if per_seed:
        brain = probe.make_brain()
        cf = counterfactual({seed: payloads["O"][seed] for seed in per_seed
                             if payloads["O"][seed].get("captures")}, brain)
        rule = apply_rule(per_seed, cf)
    else:
        rule = {}

    output = {
        "protocol": "docs/FIRST-MEAL-CONTRAST-PROTOCOL-20261028.md",
        "arms": list(ARMS),
        "seeds": [seed for seed in SEEDS if seed in per_seed],
        "missing_runs": missing,
        "per_seed": {str(seed): {arm: per_seed[seed][arm] for arm in ARMS}
                     for seed in sorted(per_seed)},
        "counterfactual": {key: value for key, value in cf.items() if key != "per_row"},
        "counterfactual_rows": cf.get("per_row", []),
        "rule": rule,
    }
    out = root / "contrast.json"
    out.write_text(json.dumps(output, indent=1, sort_keys=True) + "\n")
    print(json.dumps({key: output[key] for key in
                      ("seeds", "missing_runs", "counterfactual", "rule")},
                     indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
