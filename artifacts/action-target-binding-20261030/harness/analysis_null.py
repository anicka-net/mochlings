"""Corrected specificity statistics (protocol amendment A4).

The original report compared "share of rows where the matched entity is the largest mover" against
1/n_live. Slots are not exchangeable: baseline probability is concentrated at slot 5, the matched
entity is systematically a rejection target (a peer or the nest, at contact), and the verb mask
removes some slots. This script computes a within-row conditional permutation null that preserves
availability, validity and (in P2) cue class, plus cluster-bootstrap uncertainty over the 24
independent actor-runs.

Read-only: no model is run. Input is test1.json.gz and the captures (for per-slot metadata).

Usage:
    python analysis_null.py [--permutations 200] [--boot 1000]
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
CAPTURE_DIR = ARTIFACT_DIR / "captures"
ARMS = ("r_neg", "r_pos", "drop", "other_mem", "cue_other", "cue_absent")
MAX_DISTANCE = 15.0


def load(name):
    for candidate in (ARTIFACT_DIR / name, ARTIFACT_DIR / (name + ".gz")):
        if candidate.exists():
            if candidate.suffix == ".gz":
                with gzip.open(candidate, "rt") as handle:
                    return json.load(handle)
            return json.loads(candidate.read_text())
    raise FileNotFoundError(name)


def slot_classes(seed, actor, tick):
    """Cue class per live slot, recomputed from the capture (deterministic rule)."""
    with gzip.open(CAPTURE_DIR / f"seed-{seed}-A.json.gz", "rt") as handle:
        for capture in json.load(handle):
            if capture.get("a") != actor or capture.get("t") != tick:
                continue
            batch = capture["batch"]
            mask = batch["entity_mask"][0]
            slot_map = batch["slot_to_entity_id"][0]
            out = {}
            for slot in range(8):
                if not (mask[slot] and slot_map[slot]):
                    continue
                entity_id = slot_map[slot]
                if "berry" in entity_id or "herb" in entity_id:
                    kind = "food"
                elif entity_id.startswith("mochi"):
                    kind = "peer"
                else:
                    kind = "other"
                out[slot + 1] = kind
            return out
    raise KeyError((seed, actor, tick))


def bootstrap_ci(values, runs, stat, boot, rng):
    """Cluster bootstrap: resample whole actor-runs, not rows."""
    by_run = {}
    for value, run in zip(values, runs):
        by_run.setdefault(run, []).append(value)
    run_keys = sorted(by_run)
    draws = []
    for _ in range(boot):
        sample = []
        for _ in range(len(run_keys)):
            sample.extend(by_run[rng.choice(run_keys)])
        if sample:
            draws.append(stat(sample))
    draws.sort()
    return {"low": round(draws[int(0.025 * len(draws))], 6),
            "high": round(draws[int(0.975 * len(draws)) - 1], 6),
            "n_runs": len(run_keys)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--boot", type=int, default=1000)
    args = parser.parse_args()
    rng = random.Random(20261030)

    payload = load("test1.json")
    records = payload["records"]

    # Precompute per-row per-slot deltas for every arm, with slot metadata.
    rows = []
    for record in records:
        classes = slot_classes(record["seed"], record["actor"], record["tick"])
        arms = {}
        for arm in ARMS:
            if arm not in record["arms"]:
                continue
            own = record["own"]["targets"]
            targets = record["arms"][arm]["targets"]
            masked = record["arms"][arm]["masked"]
            eligible = [slot for slot in classes if masked[slot] > 0.0]
            deltas = {slot: abs(targets[slot] - own[slot]) for slot in classes}
            arms[arm] = {"eligible": eligible, "deltas": deltas}
        rows.append({
            "seed": record["seed"], "actor": record["actor"], "tick": record["tick"],
            "matched": record["matched_slot"], "classes": classes, "arms": arms,
            "run": f"{record['seed']}-{record['actor']}",
        })

    def largest_mover(row, arm, labelled):
        info = row["arms"].get(arm)
        if not info or labelled not in info["deltas"]:
            return None
        candidates = info["eligible"] or list(info["deltas"])
        if labelled not in candidates:
            return None
        return info["deltas"][labelled] >= max(info["deltas"][slot] for slot in candidates)

    def class_pool_of(row, arm, matched):
        info = row["arms"].get(arm)
        if not info:
            return []
        kind = row["classes"].get(matched)
        pool = [slot for slot in (info["eligible"] or list(info["deltas"]))
                if row["classes"].get(slot) == kind]
        return pool

    out = {"rows": len(rows), "permutations": args.permutations, "boot": args.boot,
           "arms": {}, "note": ("Amendment A4: within-row conditional permutation nulls. P1 permutes the "
                                "matched label over slots surviving the verb mask; P2 restricts the pool to "
                                "slots of the same cue class. Uncertainty is a cluster bootstrap over the 24 "
                                "actor-runs, not over decision rows.")}

    for arm in ARMS:
        subset = [row for row in rows if arm in row["arms"] and row["matched"] in row["arms"][arm]["deltas"]]
        observed = [largest_mover(row, arm, row["matched"]) for row in subset]
        observed = [value for value in observed if value is not None]
        runs = [row["run"] for row in subset]
        p1_counts = []
        p2_counts = []
        p2_rows = 0
        for row in subset:
            pool = row["arms"][arm]["eligible"] or list(row["arms"][arm]["deltas"])
            pool = [slot for slot in pool if slot in row["arms"][arm]["deltas"]]
            if not pool:
                continue
            hits = sum(1 for _ in range(args.permutations)
                       if largest_mover(row, arm, rng.choice(pool)))
            p1_counts.append(hits / args.permutations)
            class_pool = class_pool_of(row, arm, row["matched"])
            if class_pool:
                p2_rows += 1
                hits2 = sum(1 for _ in range(args.permutations)
                            if largest_mover(row, arm, rng.choice(class_pool)))
                p2_counts.append(hits2 / args.permutations)

        per_seed = {}
        for seed in sorted({row["seed"] for row in subset}):
            seed_rows = [row for row in subset if row["seed"] == seed]
            values = [largest_mover(row, arm, row["matched"]) for row in seed_rows]
            values = [value for value in values if value is not None]
            per_seed[str(seed)] = {"n": len(values), "share_largest": round(sum(values) / len(values), 4)}

        out["arms"][arm] = {
            "n": len(observed),
            "observed_share_largest": round(sum(observed) / len(observed), 4),
            "observed_ci95_cluster_bootstrap": bootstrap_ci(
                [1 if value else 0 for value in observed], runs, statistics.fmean, args.boot, rng),
            "null_p1_mean": round(statistics.fmean(p1_counts), 4),
            "null_p1_rows": len(p1_counts),
            "null_p2_mean": round(statistics.fmean(p2_counts), 4) if p2_counts else None,
            "null_p2_rows": p2_rows,
            "excess_over_p1": round(sum(observed) / len(observed) - statistics.fmean(p1_counts), 4),
            "excess_over_p2": (round(sum(observed) / len(observed) - statistics.fmean(p2_counts), 4)
                               if p2_counts else None),
            "per_seed": per_seed,
        }

    # Magnitude comparison: matched |delta| against same-class other slots.
    mag = {}
    for arm in ARMS:
        diffs = []
        runs = []
        for row in rows:
            info = row["arms"].get(arm)
            if not info or row["matched"] not in info["deltas"]:
                continue
            kind = row["classes"].get(row["matched"])
            others = [info["deltas"][slot] for slot in info["deltas"]
                      if slot != row["matched"] and row["classes"].get(slot) == kind]
            if not others:
                continue
            diffs.append(info["deltas"][row["matched"]] - statistics.fmean(others))
            runs.append(row["run"])
        if not diffs:
            continue
        mag[arm] = {
            "n": len(diffs),
            "median_paired_difference": round(statistics.median(diffs), 6),
            "share_matched_less_than_class_mean": round(sum(1 for d in diffs if d < 0) / len(diffs), 4),
            "median_ci95_cluster_bootstrap": bootstrap_ci(diffs, runs, statistics.median, args.boot, rng),
        }
    out["magnitude_vs_same_class"] = mag

    (ARTIFACT_DIR / "analysis_null.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in out.items() if key != "arms"}, indent=1, sort_keys=True))
    print()
    print(f"{'arm':12s} {'obs':>6s} {'P1':>6s} {'P2':>6s} {'excessP1':>9s}  ci95")
    for arm, values in out["arms"].items():
        print(f"{arm:12s} {values['observed_share_largest']:6.4f} {values['null_p1_mean']:6.4f} "
              f"{str(values['null_p2_mean']):>6s} {values['excess_over_p1']:+9.4f}  "
              f"[{values['observed_ci95_cluster_bootstrap']['low']}, "
              f"{values['observed_ci95_cluster_bootstrap']['high']}]")
    print("wrote", ARTIFACT_DIR / "analysis_null.json")


if __name__ == "__main__":
    main()
