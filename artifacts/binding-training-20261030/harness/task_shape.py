"""Task-shape audit: how much of the genuine dataset can a proximity prior solve?

The matched memory's remembered target is present again, and the creature met it at contact, so the
matched entity is usually the *nearest* entity in the row. If that is true for most rows, then a
memory-blind "suppress the nearest" head can score well without reading the memory at all -- which is
exactly the confound architecture C exists to expose. This script measures it and writes task-shape.json.

Read-only, no model. Usage: python task_shape.py
"""

from __future__ import annotations

import collections
import json
import statistics
from pathlib import Path

import torch

ARTIFACT_DIR = Path(__file__).resolve().parent.parent
TEST_SEEDS = [167, 168]
TRAIN_SEEDS = [161, 162, 163, 164, 165]


def main():
    records = torch.load(ARTIFACT_DIR / "cache" / "records.pt", weights_only=False)
    summary = {"checkpoint": "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb",
               "by_split": {}}
    for split_name, seeds in (("train", TRAIN_SEEDS), ("test", TEST_SEEDS), ("all", None)):
        slot_counts = collections.Counter()
        rank_counts = collections.Counter()
        competing = []
        matched_class = collections.Counter()
        matched_verb = collections.Counter()
        swap_rank = []
        rows = 0
        for record in records:
            if seeds is not None and record["seed"] not in seeds:
                continue
            own = record["variants"].get("own")
            if own is None or own["target_slot"] is None:
                continue
            rows += 1
            slot = int(own["target_slot"])
            slot_counts[slot] += 1
            mask = record["entity_mask"].tolist()
            distances = record["ent_features"][:, 10].tolist()
            live = sorted([slot_index for slot_index in range(8) if mask[slot_index]],
                          key=lambda slot_index: distances[slot_index])
            rank = 1 + live.index(slot)
            rank_counts[rank] += 1
            competing.append(len(live) - 1)
            matched_class[record["slot_classes"][slot]] += 1
            matched_verb[own["mem_verb"]] += 1
            swap = record["variants"].get("cue_swap")
            if swap is not None and swap["target_slot"] is not None:
                swap_slot = int(swap["target_slot"])
                if swap_slot in live:
                    swap_rank.append(1 + live.index(swap_slot))
        summary["by_split"][split_name] = {
            "rows": rows,
            "matched_slot_counts": {str(key): value for key, value in sorted(slot_counts.items())},
            "matched_distance_rank_counts": {str(key): value for key, value in sorted(rank_counts.items())},
            "share_matched_is_nearest": (rank_counts[1] / rows) if rows else None,
            "share_matched_in_top_two": ((rank_counts[1] + rank_counts[2]) / rows) if rows else None,
            "median_matched_distance_rank": statistics.median(
                [rank for rank, count in rank_counts.items() for _ in range(count)]) if rows else None,
            "mean_competing_slots": statistics.fmean(competing) if competing else None,
            "matched_class_counts": dict(sorted(matched_class.items())),
            "matched_verb_counts": dict(sorted(matched_verb.items())),
            "cue_swap_share_target_is_nearest": (
                sum(1 for rank in swap_rank if rank == 1) / len(swap_rank)) if swap_rank else None,
            "cue_swap_median_distance_rank": statistics.median(swap_rank) if swap_rank else None,
            "cue_swap_rows": len(swap_rank),
        }
    out = ARTIFACT_DIR / "task-shape.json"
    out.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    for name, entry in summary["by_split"].items():
        print(f"{name}: rows={entry['rows']} nearest={entry['share_matched_is_nearest']:.3f} "
              f"top2={entry['share_matched_in_top_two']:.3f} "
              f"swap_nearest={entry['cue_swap_share_target_is_nearest']} "
              f"swap_median_rank={entry['cue_swap_median_distance_rank']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
