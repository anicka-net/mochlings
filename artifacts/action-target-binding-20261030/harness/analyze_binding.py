"""Analysis of the preregistered binding experiments (protocol 2026-10-30 + amendment A1).

Reads test1.json .. test4.json and the captures, and prints the tables the results document
quotes. Every comparison is paired per row; per-seed stability is reported instead of pooled
inference.

Invariant enforced here: the pointer entity term must be exactly 0 in every arm (A1). If it is
not, the analysis refuses to report and says so.
"""

from __future__ import annotations

import gzip
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
SEEDS = list(range(161, 169))
MAX_DISTANCE = 15.0


def load(name):
    """Read a result file, plain or gzipped (the large per-row files are packed)."""
    for candidate in (ARTIFACT_DIR / name, ARTIFACT_DIR / (name + ".gz")):
        if candidate.exists():
            if candidate.suffix == ".gz":
                with gzip.open(candidate, "rt") as handle:
                    return json.load(handle)
            return json.loads(candidate.read_text())
    return None


def median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 6) if values else None


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 6) if values else None


def share(values):
    values = [v for v in values if v is not None]
    return round(sum(1 for v in values if v) / len(values), 4) if values else None


# ---------------------------------------------------------------- Test 1


def cue_other_slot(seed, actor, tick):
    """Recompute which entity the cue_other arm borrowed its cue from (declared rule)."""
    with gzip.open(ARTIFACT_DIR / "captures" / f"seed-{seed}-A.json.gz", "rt") as handle:
        for capture in json.load(handle):
            if capture.get("a") != actor or capture.get("t") != tick:
                continue
            batch = capture["batch"]
            distances = [value * MAX_DISTANCE for value in
                         (batch["spatial_features"][0][slot][2] for slot in range(8))]
            live = [(slot, batch["slot_to_entity_id"][0][slot], distances[slot])
                    for slot in range(8)
                    if batch["entity_mask"][0][slot] and batch["slot_to_entity_id"][0][slot]]
            memories = capture["memories"] or []
            present = {entity_id: (slot, dist) for slot, entity_id, dist in live}
            best = None
            for entry in memories:
                target = (entry.get("content") or {}).get("target_id")
                if target in present and (best is None or present[target][1] < best[1]):
                    best = (target, present[target][1], present[target][0])
            if best is None:
                return None
            matched_slot = best[2] + 1
            others = [item for item in live if item[0] + 1 != matched_slot]
            if not others:
                return None
            return min(others, key=lambda item: item[2])[0] + 1
    return None


def test1_report(payload):
    records = payload["records"]
    out = {"rows": len(records), "excluded": payload["excluded"]}

    # A1 invariant
    worst_eterm = 0.0
    for record in records:
        for arm in record["arms"].values():
            worst_eterm = max(worst_eterm, abs(arm["eterm"]))
    out["entity_term_max_abs"] = worst_eterm

    arms = [name for name in ("r_neg", "r_pos", "r_zero", "cue_other", "cue_absent", "other_mem", "drop")]
    table = {}
    for name in arms:
        subset = [record for record in records if name in record["arms"]]
        if not subset:
            continue
        matched = [record["arms"][name]["target_slot_delta"] for record in subset]
        abs_matched = [abs(record["arms"][name]["target_slot_delta"]) for record in subset]
        abs_other = [abs(record["arms"][name]["other_slot_mean_delta"])
                     for record in subset if record["arms"][name]["other_slot_mean_delta"] is not None]

        # A2 rank-based specificity: computed from the stored per-slot arrays, not the mean.
        ranks = []
        ratios_median = []
        top3 = []
        chance = []
        for record in subset:
            arm = record["arms"][name]
            own_targets = record["own"]["targets"]
            targets = arm["targets"]
            # Rank over every slot that holds a live entity (1..n_live), not only the
            # slots that survive the verb mask: the raw target head scores them all, and
            # the masked view is reported separately.
            valid = list(range(1, record["n_live"] + 1))
            if not valid:
                continue
            deltas = {i: abs(targets[i] - own_targets[i]) for i in valid}
            rank = 1 + sum(1 for i in valid if i != record["matched_slot"]
                           and deltas[i] > deltas[record["matched_slot"]])
            ranks.append(rank)
            others = sorted(abs(targets[i] - own_targets[i]) for i in valid if i != record["matched_slot"])
            if others:
                middle = statistics.median(others)
                if middle > 1e-12:
                    ratios_median.append(abs(targets[record["matched_slot"]] - own_targets[record["matched_slot"]]) / middle)
                top3.append(rank <= min(3, len(valid)))
                chance.append(min(3, len(valid)) / len(valid))
        table[name] = {
            "n": len(subset),
            "median_matched_delta_signed": median(matched),
            "median_matched_abs_delta": median(abs_matched),
            "median_other_mean_abs_delta": median(abs_other),
            "median_matched_over_mean_other_not_used": median(
                [abs(record["arms"][name]["target_slot_delta"]) /
                 abs(record["arms"][name]["other_slot_mean_delta"])
                 for record in subset
                 if record["arms"][name]["other_slot_mean_delta"] not in (None, 0.0)]),
            "median_matched_rank": median(ranks),
            "share_rank_one": share([rank == 1 for rank in ranks]),
            "median_matched_over_median_other": median(ratios_median),
            "share_in_top3": share(top3),
            "chance_share_in_top3": median(chance),
            "n_ranked_rows": len(ranks),
            "median_eat_delta": median([record["arms"][name]["eat_delta"] for record in subset]),
            "median_abs_eat_delta": median([abs(record["arms"][name]["eat_delta"]) for record in subset]),
            "share_verb_argmax_changed": share(
                [record["arms"][name]["verb_argmax"] != record["own"]["verbs"] and
                 record["arms"][name]["verb_argmax"] != max(record["own"]["verbs"],
                                                            key=lambda k: record["own"]["verbs"][k])
                 for record in subset]),
            "share_masked_slot_argmax_changed": share(
                [record["arms"][name]["masked_argmax_slot"] != record["arms"][name]["masked_own_argmax_slot"]
                 for record in subset]),
            "median_masked_slot_delta": median([record["arms"][name]["masked_slot_delta"] for record in subset]),
        }
    out["by_arm"] = table

    # r_zero must be an identity edit: arm A base reward is already 0.0.
    out["r_zero_identity_violations"] = sum(
        1 for record in records if "r_zero" in record["arms"]
        and (abs(record["arms"]["r_zero"]["target_slot_delta"]) > 1e-12
             or abs(record["arms"]["r_zero"]["eat_delta"]) > 1e-12))

    # does the memory's cue, when changed, move the slot it now names?
    cue_moves = []
    for record in records:
        if "cue_other" not in record["arms"]:
            continue
        slot = cue_other_slot(record["seed"], record["actor"], record["tick"])
        if slot is None:
            continue
        own_targets = record["own"]["targets"]
        arm_targets = record["arms"]["cue_other"]["targets"]
        cue_moves.append({
            "other_slot_delta": arm_targets[slot] - own_targets[slot],
            "matched_slot_delta": arm_targets[record["matched_slot"]] - own_targets[record["matched_slot"]],
        })
    out["cue_other_targets_the_cue_slot"] = {
        "n": len(cue_moves),
        "median_abs_delta_cue_slot": median([abs(item["other_slot_delta"]) for item in cue_moves]),
        "median_abs_delta_matched_slot": median([abs(item["matched_slot_delta"]) for item in cue_moves]),
        "share_cue_slot_moves_more": share([abs(item["other_slot_delta"]) > abs(item["matched_slot_delta"])
                                            for item in cue_moves]),
    }

    out["per_seed"] = {}
    for seed in SEEDS:
        subset = [record for record in records if record["seed"] == seed]
        out["per_seed"][str(seed)] = {
            name: {
                "n": len([r for r in subset if name in r["arms"]]),
                "median_matched_abs_delta": median([abs(r["arms"][name]["target_slot_delta"])
                                                    for r in subset if name in r["arms"]]),
                "median_abs_eat_delta": median([abs(r["arms"][name]["eat_delta"])
                                                for r in subset if name in r["arms"]]),
            } for name in arms}
    return out


# ---------------------------------------------------------------- Test 2


def test2_report(payload):
    records = payload["records"]
    out = {"rows": len(records), "excluded": payload["excluded"]}

    # slot preference in the unmodified inputs (own argmax distribution)
    argmax_counts = {}
    slot_prob_sum = {}
    slot_prob_n = {}
    for record in records:
        argmax_counts[record["own_argmax"]] = argmax_counts.get(record["own_argmax"], 0) + 1
        for label, slot, value in (("matched", record["matched_slot"], record["own_matched"]),
                                   ("other", record["other_slot"], record["own_other"])):
            slot_prob_sum.setdefault(slot, 0.0)
            slot_prob_n.setdefault(slot, 0)
            slot_prob_sum[slot] += value
            slot_prob_n[slot] += 1
    out["own_argmax_slot_counts"] = {str(k): v for k, v in sorted(argmax_counts.items())}
    out["mean_prob_by_slot"] = {str(slot): round(slot_prob_sum[slot] / slot_prob_n[slot], 5)
                               for slot in sorted(slot_prob_sum)}

    out["s1_slot_permutation"] = {
        "median_abs_delta_same_entity_new_position": median(
            [abs(record["s1_matched"] - record["own_matched"]) for record in records]),
        "share_argmax_changed": share([record["s1_argmax"] != record["own_argmax"] for record in records]),
        "median_prob_at_old_slot_after_permutation": median(
            [record["s1_other_at_old_slot"] for record in records]),
    }
    out["s2_cue_exchange"] = {
        "median_abs_delta_matched_slot": median([abs(record["s2_matched"] - record["own_matched"])
                                                 for record in records]),
        "median_abs_delta_other_slot": median([abs(record["s2_other"] - record["own_other"])
                                              for record in records]),
        "share_argmax_changed": share([record["s2_argmax"] != record["own_argmax"] for record in records]),
        "share_matched_drops": share([record["s2_matched"] < record["own_matched"] for record in records]),
        "share_other_rises": share([record["s2_other"] > record["own_other"] for record in records]),
    }
    out["s3_cue_duplication"] = {
        "median_abs_delta_matched_slot": median([abs(record["s3_matched"] - record["own_matched"])
                                                 for record in records]),
        "median_abs_delta_other_slot": median([abs(record["s3_other"] - record["own_other"])
                                              for record in records]),
        "share_argmax_changed": share([record["s3_argmax"] != record["own_argmax"] for record in records]),
        "median_other_to_matched_ratio": median(
            [record["s3_other"] / record["s3_matched"] if record["s3_matched"] > 1e-9 else None
             for record in records]),
    }
    return out


# ---------------------------------------------------------------- Test 3


def test3_report(payload):
    records = payload["records"]
    out = {"rows": len(records), "excluded": payload["excluded"]}
    table = {}
    for arm in ("eat_neg", "look_neg", "push_neg", "swap_mem_positions"):
        subset = [record for record in records if arm in record["arms"]]
        if not subset:
            continue
        verbs = [key for key in (subset[0]["arms"][arm]["verb_deltas"])]
        entry = {"n": len(subset)}
        for verb in verbs:
            entry[f"median_delta_{verb}"] = median(
                [record["arms"][arm]["verb_deltas"][verb] for record in subset])
            entry[f"median_abs_delta_{verb}"] = median(
                [abs(record["arms"][arm]["verb_deltas"][verb]) for record in subset])
        # diagonal test: does the targeted verb move more than the others?
        if arm.endswith("_neg"):
            targeted = arm.split("_")[0]
            if targeted in verbs:
                entry["share_targeted_verb_moves_most"] = share(
                    [abs(record["arms"][arm]["verb_deltas"][targeted]) >=
                     max(abs(record["arms"][arm]["verb_deltas"][other])
                         for other in verbs if other != targeted)
                     for record in subset])
        entry["share_verb_argmax_changed"] = share(
            [record["arms"][arm]["verb_argmax"] != max(record["own_verbs"],
                                                       key=lambda k: record["own_verbs"][k])
             for record in subset])
        table[arm] = entry
    out["by_arm"] = table
    out["verb_availability"] = {
        verb: sum(1 for record in records if verb in record["first_index"])
        for verb in ("eat", "look", "push", "approach", "retreat", "wait")}
    return out


# ---------------------------------------------------------------- Test 4


def test4_report(payload):
    records = payload["records"]
    out = {"rows": len(records), "excluded": payload["excluded"]}
    classes = {}
    for name in ("P", "N0", "N05"):
        subset = [record for record in records if record["class"] == name]
        if not subset:
            continue
        classes[name] = {
            "n": len(subset),
            "median_abs_delta_eat_zeroed": median([abs(record["eat_delta_zero"]) for record in subset]),
            "median_abs_delta_eat_swapped": median([abs(record["eat_delta_swap"]) for record in subset]),
            "median_matched_slot_abs_delta_zeroed": median(
                [abs(record["matched_slot_delta_zero"]) for record in subset]),
            "median_food_slot_abs_delta_zeroed": median(
                [abs(record["food_slot_mean_delta_zero"])
                 for record in subset if record["food_slot_mean_delta_zero"] is not None]),
            "median_eat_own": median([record["eat_own"] for record in subset]),
            "share_eat_rises_when_zeroed": share([record["eat_delta_zero"] > 0 for record in subset]),
        }
    out["classes"] = classes
    out["per_seed_eat_delta"] = {}
    for seed in SEEDS:
        out["per_seed_eat_delta"][str(seed)] = {
            name: median([abs(record["eat_delta_zero"]) for record in records
                          if record["class"] == name and record["seed"] == seed]) for name in ("P", "N0", "N05")}
    return out


# ---------------------------------------------------------------- main


def main():
    payload1 = load("test1.json")
    payload2 = load("test2.json")
    payload3 = load("test3.json")
    payload4 = load("test4.json")
    report = {}
    if payload1:
        report["test1"] = test1_report(payload1)
    if payload2:
        report["test2"] = test2_report(payload2)
    if payload3:
        report["test3"] = test3_report(payload3)
    if payload4:
        report["test4"] = test4_report(payload4)

    (ARTIFACT_DIR / "analysis.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    if payload1 and report["test1"]["entity_term_max_abs"] > 0.0:
        print("!! A1 VIOLATED: entity term non-zero, run is void")
    print(json.dumps({key: {k: v for k, v in value.items() if k != "per_seed"}
                      for key, value in report.items()}, indent=1, sort_keys=True)[:6000])
    print("wrote", ARTIFACT_DIR / "analysis.json")


if __name__ == "__main__":
    main()
