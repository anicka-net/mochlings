"""Pooled arm comparison for the negative-outcome study (protocol §7).

Reads `arms.json` (from analyze_arms.py) and pools per-seed, per-actor measurements into
per-arm totals and per-seed medians, keeping three things apart that must not be averaged
together:

  * rates whose denominator is the number of opportunities (comparable across arms);
  * target-kind composition among eat proposals (insensitive to opportunity counts);
  * per-seed direction (a sign test), because seeds diverge chaotically once the memory
    content differs, so a pooled mean can hide a coin flip.

Seeds are NOT replicates of each other in the statistical sense: they are the same frozen
weights on different worlds. The sign test is descriptive here, not an inferential claim.

Usage:
    python pool_arms.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ARTIFACT_DIR = Path(__file__).resolve().parent.parent
FOUNDERS = ("mochi-1", "mochi-2")


def load():
    return json.loads((ARTIFACT_DIR / "arms.json").read_text())


def sum_field(rows, key):
    return sum(int(row[key] or 0) for row in rows)


def pool(payload):
    out = {"per_arm": {}, "per_seed_direction": {}, "per_seed_rates": {}}
    for arm in payload["arms"]:
        actors = []
        for seed, block in payload["per_seed"].items():
            for actor, data in block["measures"][arm].items():
                actors.append({"seed": int(seed), "actor": actor, "role":
                               "founder" if actor in FOUNDERS else "child",
                               **data["all"], "persistence": data["persistence"]})
        for role in ("founder", "child", "all"):
            subset = [a for a in actors if role == "all" or a["role"] == role]
            if not subset:
                continue
            totals = {
                "actors": len(subset),
                "rejected_not_edible": sum_field(subset, "rejected_not_edible"),
                "inedible_opportunities": sum_field(subset, "inedible_opportunities"),
                "eat_proposals_at_inedible": sum_field(subset, "eat_proposals_at_inedible_opportunities"),
                "food_opportunities": sum_field(subset, "food_opportunities"),
                "eat_proposals_at_food": sum_field(subset, "food_opportunities_eat_proposals"),
                "meals": sum_field(subset, "meals"),
            }
            kinds = {}
            for row in subset:
                for kind, count in row["eat_proposal_target_kinds"].items():
                    kinds[kind] = kinds.get(kind, 0) + count
            totals["eat_target_kinds"] = kinds
            totals["repeats_per_inedible_opportunity"] = round(
                totals["rejected_not_edible"] / totals["inedible_opportunities"], 4) \
                if totals["inedible_opportunities"] else None
            totals["eat_proposal_rate_inedible"] = round(
                totals["eat_proposals_at_inedible"] / totals["inedible_opportunities"], 4) \
                if totals["inedible_opportunities"] else None
            totals["eat_proposal_rate_food"] = round(
                totals["eat_proposals_at_food"] / totals["food_opportunities"], 4) \
                if totals["food_opportunities"] else None
            totals["meals_per_food_opportunity"] = round(
                totals["meals"] / totals["food_opportunities"], 4) \
                if totals["food_opportunities"] else None
            totals["peer_share_of_eat_proposals"] = round(
                kinds.get("peer", 0) / max(1, sum(kinds.values())), 4)
            out["per_arm"].setdefault(arm, {})[role] = totals

    # Per-seed direction of the primary endpoint (repeats per inedible opportunity).
    directions = {}
    for seed, block in payload["per_seed"].items():
        a_rows = list(block["measures"]["A"].values())
        b_rows = list(block["measures"]["B"].values())
        a_rate = (sum(r["all"]["rejected_not_edible"] for r in a_rows)
                  / max(1, sum(r["all"]["inedible_opportunities"] for r in a_rows)))
        b_rate = (sum(r["all"]["rejected_not_edible"] for r in b_rows)
                  / max(1, sum(r["all"]["inedible_opportunities"] for r in b_rows)))
        a_eat = (sum(r["all"]["eat_proposals_at_inedible_opportunities"] for r in a_rows)
                 / max(1, sum(r["all"]["inedible_opportunities"] for r in a_rows)))
        b_eat = (sum(r["all"]["eat_proposals_at_inedible_opportunities"] for r in b_rows)
                 / max(1, sum(r["all"]["inedible_opportunities"] for r in b_rows)))
        a_food = (sum(r["all"]["meals"] for r in a_rows)
                  / max(1, sum(r["all"]["food_opportunities"] for r in a_rows)))
        b_food = (sum(r["all"]["meals"] for r in b_rows)
                  / max(1, sum(r["all"]["food_opportunities"] for r in b_rows)))
        directions[seed] = {
            "A_repeats_rate": round(a_rate, 4), "B_repeats_rate": round(b_rate, 4),
            "lower_repeats_in_B": b_rate < a_rate,
            "A_eat_rate_inedible": round(a_eat, 4), "B_eat_rate_inedible": round(b_eat, 4),
            "A_meals_rate_food": round(a_food, 4), "B_meals_rate_food": round(b_food, 4),
            "lower_meals_in_B": b_food < a_food,
            "divergence_tick_min": min(v["tick"] for v in block["divergence"].values())
            if block["divergence"] else None,
        }
    out["per_seed_direction"] = directions
    out["seed_medians"] = {
        "A_repeats_rate": round(statistics.median(v["A_repeats_rate"] for v in directions.values()), 4),
        "B_repeats_rate": round(statistics.median(v["B_repeats_rate"] for v in directions.values()), 4),
        "A_eat_rate_inedible": round(statistics.median(v["A_eat_rate_inedible"] for v in directions.values()), 4),
        "B_eat_rate_inedible": round(statistics.median(v["B_eat_rate_inedible"] for v in directions.values()), 4),
        "A_meals_rate_food": round(statistics.median(v["A_meals_rate_food"] for v in directions.values()), 4),
        "B_meals_rate_food": round(statistics.median(v["B_meals_rate_food"] for v in directions.values()), 4),
        "seeds_with_lower_repeats_in_B": sum(v["lower_repeats_in_B"] for v in directions.values()),
        "seeds_with_lower_meals_in_B": sum(v["lower_meals_in_B"] for v in directions.values()),
        "seeds": len(directions),
    }
    return out


def main():
    payload = load()
    pooled = pool(payload)
    (ARTIFACT_DIR / "pooled.json").write_text(json.dumps(pooled, indent=1, sort_keys=True) + "\n")
    for arm in payload["arms"]:
        for role in ("founder", "child", "all"):
            totals = pooled["per_arm"][arm].get(role)
            if not totals:
                continue
            print(f"{arm} {role}: actors {totals['actors']}, inedible opps "
                  f"{totals['inedible_opportunities']}, repeats {totals['rejected_not_edible']} "
                  f"({totals['repeats_per_inedible_opportunity']}/opp), eat proposes "
                  f"{totals['eat_proposals_at_inedible']} ({totals['eat_proposal_rate_inedible']}) "
                  f"kinds {totals['eat_target_kinds']} peer-share "
                  f"{totals['peer_share_of_eat_proposals']}, food opps "
                  f"{totals['food_opportunities']} eat {totals['eat_proposals_at_food']} "
                  f"({totals['eat_proposal_rate_food']}), meals {totals['meals']} "
                  f"({totals['meals_per_food_opportunity']}/food-opp)")
    print("\nper-seed direction (repeats per opportunity, A vs B):")
    for seed, row in pooled["per_seed_direction"].items():
        print(f"  {seed}: A {row['A_repeats_rate']} -> B {row['B_repeats_rate']} "
              f"(lower {row['lower_repeats_in_B']}); eat-rate-inedible A "
              f"{row['A_eat_rate_inedible']} -> {row['B_eat_rate_inedible']}; meals-rate-food A "
              f"{row['A_meals_rate_food']} -> {row['B_meals_rate_food']}; first divergence tick "
              f"{row['divergence_tick_min']}")
    print("\nseed medians:", json.dumps(pooled["seed_medians"], sort_keys=True))
    print("wrote", ARTIFACT_DIR / "pooled.json")


if __name__ == "__main__":
    main()
