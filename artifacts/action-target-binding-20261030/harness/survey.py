"""Structural survey of the captured rows: what subsets exist for the binding experiments.

Structure only. This script never runs the model and never looks at a counterfactual result —
it answers "how many rows contain a memory whose remembered target is present, how many contain
two remembered verbs, how many contain a successful eat, how many have duplicate perceptual
cues". Those counts decide the bounded subsets in the preregistered protocol.

Usage:
    python survey.py
"""

from __future__ import annotations

import collections
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
SEEDS = list(range(161, 169))

FOOD = ("berry", "herb")


def load(seed, arm):
    with gzip.open(ARTIFACT_DIR / "captures" / f"seed-{seed}-{arm}.json.gz", "rt") as handle:
        return json.load(handle)


def cue_of(entry):
    features = (entry.get("content") or {}).get("perceptual_features") or []
    if len(features) < 8:
        return None
    shape = features[:4].index(1.0) if 1.0 in features[:4] else -1
    color = features[4:8].index(1.0) if 1.0 in features[4:8] else -1
    return (shape, color)


def survey_arm(arm):
    counters = collections.Counter()
    rows = []
    for seed in SEEDS:
        for capture in load(seed, arm):
            slot_map = (capture["batch"].get("slot_to_entity_id") or [[]])[0]
            distances = [(value * 15.0) for value in
                         (capture["batch"]["spatial_features"][0][slot][2] for slot in range(8))]
            shape_ids = capture["batch"]["shape_ids"][0]
            color_ids = capture["batch"]["color_ids"][0]
            mask = capture["batch"]["entity_mask"][0]
            present = [(slot, slot_map[slot], distances[slot], int(shape_ids[slot]), int(color_ids[slot]))
                       for slot in range(8) if mask[slot] and slot_map[slot]]
            memories = capture["memories"] or []

            mem_targets = [(m["content"].get("target_id"),
                            (m["content"].get("outcome_delta") or {}).get("reward"),
                            (m["content"].get("outcome_delta") or {}).get("status"),
                            m["content"].get("action_verb"), cue_of(m)) for m in memories]
            present_ids = {p[1]: p for p in present}

            matched = [t for t in mem_targets if t[0] in present_ids]
            matched_reachable = [t for t in matched if present_ids[t[0]][2] <= 1.0]
            verbs = {t[3] for t in mem_targets}
            kinds = collections.Counter(
                "success_eat" if (t[3] == "eat" and t[2] == "success") else
                "rejected_eat" if (t[3] == "eat" and t[2] == "rejected_not_edible") else
                "rejected_push" if (t[3] == "push" and str(t[2]).startswith("rejected")) else
                "other" for t in mem_targets)
            cues = [(p[3], p[4]) for p in present]
            row = {
                "seed": seed, "actor": capture.get("a"), "tick": capture.get("t"),
                "n_present": len(present), "n_memories": len(memories),
                "matched": len(matched), "matched_reachable": len(matched_reachable),
                "distinct_mem_verbs": len(verbs),
                "mem_verbs": sorted(verbs),
                "kinds": dict(kinds),
                "duplicate_cues": len(cues) != len(set(cues)),
                "recorded_verb": capture.get("recorded_selected_verb"),
                "n_slot_pairs_same_cue": sum(1 for c in set(cues) if cues.count(c) > 1),
            }
            rows.append(row)
            counters["rows"] += 1
            counters["rows_matched"] += bool(matched)
            counters["rows_matched_reachable"] += bool(matched_reachable)
            counters["rows_two_verbs"] += len(verbs) >= 2
            counters["rows_three_verbs"] += len(verbs) >= 3
            counters["rows_success_eat"] += kinds["success_eat"] > 0
            counters["rows_rejected_eat"] += kinds["rejected_eat"] > 0
            counters["rows_success_and_rejected_eat"] += kinds["success_eat"] > 0 and kinds["rejected_eat"] > 0
            counters["rows_duplicate_cues"] += row["duplicate_cues"]
            counters["rows_matched_and_two_verbs"] += bool(matched) and len(verbs) >= 2
            counters["rows_matched_and_duplicate_cues"] += bool(matched) and row["duplicate_cues"]
            counters["rows_eat_verb_recorded"] += str(capture.get("recorded_selected_verb")) == "eat"
    return counters, rows


def main():
    payload = {}
    all_rows = {}
    for arm in ("A", "B"):
        counters, rows = survey_arm(arm)
        payload[arm] = dict(counters)
        all_rows[arm] = rows
    print(json.dumps(payload, indent=1, sort_keys=True))
    (ARTIFACT_DIR / "survey.json").write_text(json.dumps(
        {"counts": payload, "rows": all_rows}, indent=1, sort_keys=True) + "\n")

    print("\narm A rows with a matched (remembered-target-present) memory, by seed:")
    for seed in SEEDS:
        subset = [r for r in all_rows["A"] if r["seed"] == seed and r["matched"]]
        print(f"  {seed}: {len(subset)} rows, matched_reachable={sum(1 for r in subset if r['matched_reachable'])}")
    print("\narm A matched rows with two or more remembered verbs:", sum(
        1 for r in all_rows["A"] if r["matched"] and r["distinct_mem_verbs"] >= 2))
    print("arm A rows with duplicate perceptual cues:", sum(1 for r in all_rows["A"] if r["duplicate_cues"]))
    print("arm A rows with a successful eat memory:", sum(
        1 for r in all_rows["A"] if r["kinds"].get("success_eat")))


if __name__ == "__main__":
    main()
