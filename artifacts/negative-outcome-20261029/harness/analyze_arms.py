"""Arm comparison for the negative-outcome study (protocol §7, §8).

Reads the packed traces produced by `collect_arms.py` and computes the pre-declared
measurements. Nothing here selects or filters rows by outcome; every rate has its
opportunity denominator declared in the protocol.

Usage:
    python analyze_arms.py 161 162 ... 168
"""

from __future__ import annotations

import collections
import gzip
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
ARMS = ("A", "B")


def load(seed, arm):
    with gzip.open(ARTIFACT_DIR / "traces" / f"seed-{seed}-{arm}.json.gz", "rt") as handle:
        return json.load(handle)


def kind_of(target_id):
    if not target_id:
        return "none"
    if target_id.startswith("mochi"):
        return "peer"
    if "berry" in target_id or "herb" in target_id:
        return "food"
    return "other"


def rows_of(payload):
    out = []
    for actor_id, rows in payload["streams"].items():
        for row in rows:
            row = dict(row, a=actor_id)
            out.append(row)
    return out


def is_free(row):
    return row.get("gate") is None


def has_inedible_in_reach(row):
    return any(not e["edible"] for e in row.get("in_reach") or [])


def has_food_in_reach(row):
    return any(e["edible"] for e in row.get("in_reach") or [])


def rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def arm_symmetry(payload_a, payload_b, divergence):
    """Protocol §7.1: the rejected-eat engram sets must match except for the reward.

    Only decisions up to each actor's divergence tick can be identical, so the strict
    comparison is made there; the whole-run sets are reported for completeness.
    """
    def writes(payload, before=None):
        out = {}
        for row in rows_of(payload):
            write = row.get("engram_write")
            if not write or write.get("action_verb") != "eat":
                continue
            if write.get("outcome_status") != "rejected_not_edible":
                continue
            if before is not None and row["t"] >= before.get(row["a"], 10 ** 9):
                continue
            key = (row["a"], row["t"], write.get("target_id"))
            out[key] = {"salience": write.get("salience"), "reward": write.get("reward"),
                        "delta_energy": write.get("delta_energy"),
                        "delta_hunger": write.get("delta_hunger"),
                        "cue": write.get("cue")}
        return out

    before = {actor: info["tick"] for actor, info in divergence.items()}
    a, b = writes(payload_a, before), writes(payload_b, before)
    shared = sorted(set(a) & set(b))
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    mismatched = [key for key in shared
                  if a[key]["salience"] != b[key]["salience"]
                  or a[key]["cue"] != b[key]["cue"]
                  or a[key]["delta_energy"] != b[key]["delta_energy"]
                  or a[key]["delta_hunger"] != b[key]["delta_hunger"]]
    rewards_a = collections.Counter(round(v["reward"], 3) for v in a.values())
    rewards_b = collections.Counter(round(v["reward"], 3) for v in b.values())
    return {"shared_engrams": len(shared), "only_in_A": len(only_a), "only_in_B": len(only_b),
            "mismatched_fields": len(mismatched), "mismatch_examples": mismatched[:5],
            "rewards_A": dict(rewards_a), "rewards_B": dict(rewards_b),
            "example": ({"key": list(shared[0]), "A": a[shared[0]], "B": b[shared[0]]}
                        if shared else None)}


def divergence(payload_a, payload_b):
    """First decision at which the arms differ, per actor (protocol §7.2)."""
    index_b = {(row["a"], row["t"]): row for row in rows_of(payload_b)}
    first = {}
    for row in rows_of(payload_a):
        other = index_b.get((row["a"], row["t"]))
        if other is None:
            continue
        key = row["a"]
        differs = (row.get("pv") != other.get("pv") or row.get("pt") != other.get("pt")
                   or row.get("st") != other.get("st"))
        if differs and key not in first:
            first[key] = {"tick": row["t"], "A": [row.get("pv"), row.get("pt"), row.get("st")],
                          "B": [other.get("pv"), other.get("pt"), other.get("st")]}
    return first


def measures(rows, first_rejection=None, after=None):
    """Protocol §7.3–§7.8 on one set of rows."""
    out = {}
    rejected = [row for row in rows if row.get("st") == "rejected_not_edible"]
    inedible_opps = [row for row in rows if is_free(row) and has_inedible_in_reach(row)]
    food_opps = [row for row in rows if is_free(row) and has_food_in_reach(row)]

    def subset_after(items):
        if after is None:
            return items
        return [row for row in items if row["t"] >= after]

    if after is not None:
        rejected = subset_after(rejected)
        inedible_opps = subset_after(inedible_opps)
        food_opps = subset_after(food_opps)

    out["decisions"] = len(rows)
    out["free_decisions"] = sum(1 for row in rows if is_free(row))
    out["rejected_not_edible"] = len(rejected)
    out["inedible_opportunities"] = len(inedible_opps)
    out["food_opportunities"] = len(food_opps)
    out["repeats_per_inedible_opportunity"] = rate(len(rejected), len(inedible_opps))

    eat_proposals_inedible = [row for row in inedible_opps if row.get("pv") == "eat"]
    out["eat_proposals_at_inedible_opportunities"] = len(eat_proposals_inedible)
    out["eat_proposal_rate_inedible"] = rate(len(eat_proposals_inedible), len(inedible_opps))
    out["eat_proposal_target_kinds"] = dict(collections.Counter(
        kind_of(row.get("pt")) for row in eat_proposals_inedible))
    out["raw_eat_median_inedible"] = round(statistics.median(
        [float((row.get("raw_verb_probs") or {}).get("eat", 0.0)) for row in inedible_opps]), 6) \
        if inedible_opps else None

    eat_proposals_food = [row for row in food_opps if row.get("pv") == "eat"]
    out["food_opportunities_eat_proposals"] = len(eat_proposals_food)
    out["eat_proposal_rate_food"] = rate(len(eat_proposals_food), len(food_opps))
    out["raw_eat_median_food"] = round(statistics.median(
        [float((row.get("raw_verb_probs") or {}).get("eat", 0.0)) for row in food_opps]), 6) \
        if food_opps else None

    meals = [row for row in rows if row.get("st") == "success" and row.get("ev") == "eat"]
    out["meals"] = len(meals)
    out["meals_per_food_opportunity"] = rate(len(meals), len(food_opps))

    rows_with_failure_memory = [
        row for row in rows
        if any(m.get("verb") == "eat" and m.get("status") == "rejected_not_edible"
               for m in row.get("retrieved") or [])]
    out["rows_retrieving_failure_memory"] = len(rows_with_failure_memory)
    out["share_retrieving_failure_memory"] = rate(len(rows_with_failure_memory), len(rows))
    rewards = collections.Counter()
    for row in rows:
        for memory in row.get("retrieved") or []:
            if memory.get("verb") == "eat" and memory.get("status") == "rejected_not_edible":
                rewards[round(float(memory.get("reward") or 0.0), 2)] += 1
    out["retrieved_failure_rewards"] = dict(rewards)
    return out


def main():
    seeds = [int(arg) for arg in sys.argv[1:] if not arg.startswith("--")]
    payload = {"seeds": seeds, "arms": list(ARMS), "per_seed": {}, "pooled": {}}
    for seed in seeds:
        a, b = load(seed, "A"), load(seed, "B")
        rows_a, rows_b = rows_of(a), rows_of(b)
        div = divergence(a, b)
        symmetry = arm_symmetry(a, b, div)
        first_rejection = {}
        for arm_name, rows in (("A", rows_a), ("B", rows_b)):
            for row in rows:
                if row.get("st") == "rejected_not_edible":
                    actor = row["a"]
                    first_rejection.setdefault((arm_name, actor), row["t"])
                    first_rejection[(arm_name, actor)] = min(
                        first_rejection[(arm_name, actor)], row["t"])
        block = {"symmetry": symmetry, "divergence": div, "first_rejection": {}, "measures": {}}
        for (arm_name, actor), tick in sorted(first_rejection.items()):
            block["first_rejection"].setdefault(arm_name, {})[actor] = tick
        for arm_name, rows in (("A", rows_a), ("B", rows_b)):
            per_actor = {}
            for actor in sorted({row["a"] for row in rows}):
                actor_rows = [row for row in rows if row["a"] == actor]
                first = block["first_rejection"].get(arm_name, {}).get(actor)
                per_actor[actor] = {
                    "all": measures(actor_rows),
                    "persistence": measures(actor_rows, after=(first + 100) if first else None),
                }
            block["measures"][arm_name] = per_actor
        payload["per_seed"][str(seed)] = block

        print(f"\n== seed {seed} arm symmetry: {symmetry['shared_engrams']} shared engrams, "
              f"{symmetry['mismatched_fields']} mismatched fields, "
              f"A rewards {symmetry['rewards_A']}, B rewards {symmetry['rewards_B']}, "
              f"only-A {symmetry['only_in_A']}, only-B {symmetry['only_in_B']}")
        if symmetry["mismatch_examples"]:
            print("   mismatches:", symmetry["mismatch_examples"])
        print(f"   divergence: {div}")
        for arm_name in ARMS:
            for actor, data in block["measures"][arm_name].items():
                all_m, per_m = data["all"], data["persistence"]
                print(f"   {arm_name} {actor}: inedible opps {all_m['inedible_opportunities']}, "
                      f"repeats {all_m['rejected_not_edible']} "
                      f"({all_m['repeats_per_inedible_opportunity']}/opp), "
                      f"eat proposes {all_m['eat_proposals_at_inedible_opportunities']} "
                      f"({all_m['eat_proposal_rate_inedible']}), kinds "
                      f"{all_m['eat_proposal_target_kinds']}, "
                      f"food opps {all_m['food_opportunities']} eat {all_m['food_opportunities_eat_proposals']}"
                      f" ({all_m['eat_proposal_rate_food']}), meals {all_m['meals']}, "
                      f"raw-eat med inedible {all_m['raw_eat_median_inedible']} "
                      f"food {all_m['raw_eat_median_food']} | post-100: repeats "
                      f"{per_m['rejected_not_edible']}/{per_m['inedible_opportunities']}, "
                      f"eat proposes {per_m['eat_proposals_at_inedible_opportunities']}")

    out = ARTIFACT_DIR / "arms.json"
    out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
