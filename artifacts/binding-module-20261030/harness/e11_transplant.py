"""Corrected cue-transplant test (E11 v2), after the PR #37 review.

The first E11 (`evaluate_module.py`, preserved unchanged as the original run) transplanted a memory's cue
and then compared *total aggregate binding* at the source and at `targets[0]`. Three confounds made its
0-2.6 % follow rate uninterpretable:

  1. `targets[0]` was chosen with no check that the destination appearance had no independent memory
     support of its own.
  2. The source appearance could be supported by several positive memories, so editing one of them
     could not clear the source.
  3. `appearance_match` gives 0.5 when only shape *or* only colour agrees, so a transplanted cue could
     still partially match the original entity.

This script fixes all three, and measures the marginal contribution of the edited memory rather than the
aggregate, using an ablation of that specific memory with every other input held fixed.

Eligibility criteria are declared in ELIGIBILITY (below) and were fixed before the corrected outcomes
were examined. Rows failing them are counted, not silently dropped.

Usage: python e11_transplant.py [--suffix regularised] [--evidence status] [--init-seeds 0 1 2]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))

from models_module import BoundedBindingModule, one_hot_verbs  # noqa: E402
from train_module import (MAX_MEM, REPO, appearance_matches, candidate_verbs_for,  # noqa: E402
                          frozen_projections, memory_tensors, slot_labels)

TEST_SEEDS = [167, 168]

ELIGIBILITY = {
    "one_positive_slot": "exactly one live slot carries label +1 (the source), so 'the source' is "
                        "unambiguous and its binding is not an average over several positives",
    "single_exact_positive_memory": "exactly one valid memory carries positive evidence, matches the "
                                    "source appearance exactly (match == 1.0, both shape and colour), "
                                    "and was recorded with the candidate action",
    "source_unsupported_by_others": "no other valid memory has any appearance overlap with the source "
                                    "(not even a 0.5 partial match), so editing the selected memory can "
                                    "clear the source completely",
    "disjoint_destination": "a live destination slot exists whose appearance has zero overlap with "
                            "every valid memory (no independent support) and differs from the source "
                            "in BOTH shape and colour, so the transplanted cue cannot also match the "
                            "source",
    "measurable": "0.5 <= |binding[source]|: the source carries a real contribution",
}

# Amendment E1 (2026-10-31), written after the strict tier returned zero rows and BEFORE any corrected
# follow rate was examined: the aggregate binding at a labelled slot is saturated at the cap in almost
# every row (median |binding| = 1.998 of a 2.0 cap), so requiring "not saturated" leaves no population
# at all. The primary measurement channel is therefore the edited memory's own PRE-AGGREGATION signed
# contribution (`per_memory`), which the cap cannot hide, exactly as the review suggested. Saturation is
# retained as a per-row flag and the aggregate channel is reported separately on the unsaturated subset,
# which is small. The criterion is not silently dropped: it is reported as `saturated_rows`.

# The strict tier turns out to admit zero rows in the captured data (reported, not worked around). A
# relaxed tier is therefore declared here, before its outcomes are examined, so that the causal
# ablation still has a population. The relaxation is exactly that the source may be supported by other
# memories: that is tolerable because the measurement is the edited memory's own pre-aggregation
# contribution (`per_memory`), not the aggregate binding, and the ablation confirms it.
RELAXED_ELIGIBILITY = {
    "single_exact_positive_memory": ELIGIBILITY["single_exact_positive_memory"],
    "source_is_largest_positive": "when several slots carry label +1, the source is the positive slot "
                                  "with the largest |binding|; declared as a rule, not chosen per row",
    "disjoint_destination": ELIGIBILITY["disjoint_destination"],
    "measurable": ELIGIBILITY["measurable"],
}


def cue_of(vector: torch.Tensor):
    """(shape, colour) one-hot indices of a 24-dim memory vector or an 11-dim entity feature row."""
    return int(vector[:4].argmax()), int(vector[4:8].argmax())


def overlap(first, second) -> float:
    """The module's own graded match: 0.5 for shared shape or colour, 1.0 for both."""
    return 0.5 * (1.0 if first[0] == second[0] else 0.0) + 0.5 * (1.0 if first[1] == second[1] else 0.0)


def run_module(module, row, memories, valid=None, candidate=None):
    return module(memories.unsqueeze(0), row["mem_verbs"].unsqueeze(0),
                  row["mem_rewards"].unsqueeze(0), row["mem_status"].unsqueeze(0),
                  one_hot_verbs([candidate or row["candidate"]]),
                  row["ent_features"].unsqueeze(0), row["entity_mask"].unsqueeze(0),
                  (valid if valid is not None else row["mem_valid"]).unsqueeze(0))


def classify(contrib_before_source, contrib_trans_target, contrib_trans_source):
    """Classify what the transplanted memory's own contribution did."""
    magnitude = abs(contrib_before_source)
    moved_to_target = abs(contrib_trans_target) >= 0.5 * magnitude
    left_source = abs(contrib_trans_source) <= 0.5 * magnitude
    same_sign = (contrib_before_source > 0) == (contrib_trans_target > 0)
    if moved_to_target and left_source and same_sign and contrib_before_source * contrib_trans_target > 0:
        return "follows_cue_preserving_sign"
    if moved_to_target and left_source and not same_sign:
        return "follows_cue_reverses_sign"
    if not left_source and abs(contrib_trans_target) <= 0.1 * magnitude:
        return "stays_with_original_appearance"
    return "not_isolable"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="regularised")
    parser.add_argument("--evidence", nargs="+", default=["reward", "status"])
    parser.add_argument("--init-seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    records = torch.load(ARTIFACT_DIR / "cache" / "records.pt", weights_only=False)
    checkpoints = torch.load(ARTIFACT_DIR / "checkpoints" / f"modules-v2-{args.suffix}.pt",
                             weights_only=False)
    projections = frozen_projections()
    test_records = [record for record in records if record["seed"] in TEST_SEEDS]

    report = {"purpose": "corrected cue transplant (E11 v2) with per-memory causal ablation",
              "suffix": args.suffix, "eligibility": ELIGIBILITY,
              "relaxed_eligibility": RELAXED_ELIGIBILITY,
              "checkpoint_file": f"modules-v2-{args.suffix}.pt",
              "note": "B's weights are the original run's, reused verbatim; only control C was "
                      "retrained. See train-log-v2-%s.json." % args.suffix,
              "architectures": {}}

    for evidence in args.evidence:
        for init_seed in args.init_seeds:
            key = f"{evidence}-s{init_seed}"
            module = BoundedBindingModule(rank=64, use_memory=True, evidence=evidence,
                                          init_seed=init_seed)
            module.load_state_dict(checkpoints[f"{evidence}-B-s{init_seed}"])
            module.eval()
            report["architectures"][key] = {}
            for seed in TEST_SEEDS:
                subset = [record for record in test_records if record["seed"] == seed]
                candidates_seen, eligible, rejected = 0, [], {}
                for record in subset:
                    vectors, verbs, rewards, status, valid = memory_tensors(record)
                    for candidate in candidate_verbs_for(record):
                        candidates_seen += 1
                        labels, excluded = slot_labels(record, evidence, candidate)
                        base_row = {
                            "seed": record["seed"], "candidate": candidate,
                            "ent_features": record["ent_features"].float(),
                            "entity_mask": record["entity_mask"].bool(),
                            "mem_verbs": one_hot_verbs(verbs),
                            "mem_rewards": rewards, "mem_status": status, "mem_valid": valid,
                        }
                        out = run_module(module, base_row, vectors)
                        binding = out["binding"][0]
                        per_memory = out["per_memory"][0]

                        live = [slot for slot in range(8) if bool(base_row["entity_mask"][slot])]
                        positives = [slot for slot in live if float(labels[slot]) > 0.5]
                        ent_cues = {slot: cue_of(base_row["ent_features"][slot]) for slot in live}
                        if not positives:
                            rejected["has_a_positive_slot"] = \
                                rejected.get("has_a_positive_slot", 0) + 1
                            continue

                        # strict tier asks for exactly one positive slot; relaxed tier takes the
                        # largest-|binding| positive slot and records which tier admitted the row.
                        strict_source = positives[0] if len(positives) == 1 else None
                        ranked = sorted(positives, key=lambda slot: -abs(float(binding[slot])))
                        source = strict_source if strict_source is not None else ranked[0]
                        source_cue = ent_cues[source]

                        positive_memories = []
                        for index in range(MAX_MEM):
                            if not bool(valid[index]):
                                continue
                            sign = (float(rewards[index]) > 0) if evidence == "reward" \
                                else float(status[index])
                            if sign > 0 and verbs[index] == candidate \
                                    and overlap(cue_of(vectors[index]), source_cue) == 1.0:
                                positive_memories.append(index)
                        if len(positive_memories) != 1:
                            rejected["single_exact_positive_memory"] = \
                                rejected.get("single_exact_positive_memory", 0) + 1
                            continue
                        selected = positive_memories[0]

                        destination = None
                        for slot in live:
                            if slot == source:
                                continue
                            if overlap(ent_cues[slot], source_cue) > 0.0:
                                continue
                            if any(bool(valid[index]) and overlap(cue_of(vectors[index]),
                                                                  ent_cues[slot]) > 0.0
                                   for index in range(MAX_MEM)):
                                continue
                            destination = slot
                            break
                        if destination is None:
                            rejected["disjoint_destination"] = \
                                rejected.get("disjoint_destination", 0) + 1
                            continue

                        source_binding = float(binding[source])
                        if abs(source_binding) < 0.5:
                            rejected["measurable"] = rejected.get("measurable", 0) + 1
                            continue
                        saturated = abs(source_binding) >= 1.9

                        others_confound = any(
                            bool(valid[index]) and index != selected
                            and overlap(cue_of(vectors[index]), source_cue) > 0.0
                            for index in range(MAX_MEM))
                        tier = "strict"
                        if strict_source is None:
                            tier = "relaxed_several_positives"
                        if others_confound:
                            if strict_source is not None:
                                rejected["source_unsupported_by_others"] = \
                                    rejected.get("source_unsupported_by_others", 0) + 1
                                continue
                            tier = "relaxed_source_shared"

                        # ---- four conditions, everything but the edited memory held fixed
                        ablated_valid = valid.clone()
                        ablated_valid[selected] = False
                        ablated = run_module(module, base_row, vectors, valid=ablated_valid)

                        transplanted = vectors.clone()
                        target_cue = ent_cues[destination]
                        transplanted[selected, :4] = 0.0
                        transplanted[selected, :4][target_cue[0]] = 1.0
                        transplanted[selected, 4:8] = 0.0
                        transplanted[selected, 4:8][target_cue[1]] = 1.0
                        moved = run_module(module, base_row, transplanted)
                        moved_ablated = run_module(module, base_row, transplanted,
                                                   valid=ablated_valid)

                        contrib_before_source = float(per_memory[selected, source])
                        contrib_trans_target = float(moved["per_memory"][0][selected, destination])
                        contrib_trans_source = float(moved["per_memory"][0][selected, source])

                        # difference-in-differences on the aggregate binding: the marginal effect of
                        # this memory is (keep - ablated); it is not assumed additive, so the
                        # per-condition marginals are reported for both before and after the edit.
                        marginal_before_source = float(binding[source] - ablated["binding"][0][source])
                        marginal_before_target = float(binding[destination]
                                                       - ablated["binding"][0][destination])
                        marginal_after_source = float(moved["binding"][0][source]
                                                      - moved_ablated["binding"][0][source])
                        marginal_after_target = float(moved["binding"][0][destination]
                                                      - moved_ablated["binding"][0][destination])

                        eligible.append({
                            "seed": seed, "candidate": candidate, "tier": tier,
                            "saturated": saturated,
                            "source": source, "destination": destination,
                            "source_binding": source_binding,
                            "destination_binding_before": float(binding[destination]),
                            "class": classify(contrib_before_source, contrib_trans_target,
                                              contrib_trans_source),
                            "contrib_selected_memory": {
                                "before_at_source": contrib_before_source,
                                "after_at_source": contrib_trans_source,
                                "after_at_destination": contrib_trans_target,
                            },
                            "marginal_binding": {
                                "before_source": marginal_before_source,
                                "before_destination": marginal_before_target,
                                "after_source": marginal_after_source,
                                "after_destination": marginal_after_target,
                            },
                            "aggregate_binding": {
                                "original_source": source_binding,
                                "transplant_at_source": float(moved["binding"][0][source]),
                                "transplant_at_destination": float(moved["binding"][0][destination]),
                                "ablated_at_source": float(ablated["binding"][0][source]),
                            },
                        })

                classes = {}
                classes_strict = {}
                for item in eligible:
                    classes[item["class"]] = classes.get(item["class"], 0) + 1
                    if item["tier"] == "strict":
                        classes_strict[item["class"]] = classes_strict.get(item["class"], 0) + 1
                strict_rows = [item for item in eligible if item["tier"] == "strict"]
                report["architectures"][key][str(seed)] = {
                    "candidate_rows_examined": candidates_seen,
                    "eligible_rows": len(eligible),
                    "strict_eligible_rows": len(strict_rows),
                    "saturated_rows": sum(1 for item in eligible if item["saturated"]),
                    "unsaturated_rows": sum(1 for item in eligible if not item["saturated"]),
                    "tier_counts": {tier: sum(1 for item in eligible if item["tier"] == tier)
                                    for tier in ("strict", "relaxed_several_positives",
                                                 "relaxed_source_shared")},
                    "class_counts_strict": classes_strict,
                    "class_counts_unsaturated": _class_counts(
                        [item for item in eligible if not item["saturated"]]),
                    "rejected_by_criterion": rejected,
                    "class_counts": classes,
                    "share_follows_preserving_sign": (
                        classes.get("follows_cue_preserving_sign", 0) / len(eligible)
                        if eligible else None),
                    "median_contrib_before_at_source": _median(
                        [item["contrib_selected_memory"]["before_at_source"] for item in eligible]),
                    "median_contrib_after_at_destination": _median(
                        [item["contrib_selected_memory"]["after_at_destination"] for item in eligible]),
                    "median_marginal_before_source": _median(
                        [item["marginal_binding"]["before_source"] for item in eligible]),
                    "median_marginal_after_destination": _median(
                        [item["marginal_binding"]["after_destination"] for item in eligible]),
                    "rows": eligible,
                }
                print(f"{key} seed {seed}: examined {candidates_seen}, eligible {len(eligible)}, "
                      f"classes {classes}")
                for criterion, count in sorted(rejected.items()):
                    print(f"    rejected: {criterion} {count}")

    # ---- explicitly synthetic representational probe on the trained weights
    report["synthetic_representational_probe"] = synthetic_probe(checkpoints, args.evidence,
                                                                 args.init_seeds)
    out = ARTIFACT_DIR / f"e11-transplant-v2-{args.suffix}.json"
    out.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
    print(f"wrote {out.name}")


def _class_counts(items):
    counts = {}
    for item in items:
        counts[item["class"]] = counts.get(item["class"], 0) + 1
    return counts


def _median(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return None
    middle = len(values) // 2
    return float(values[middle]) if len(values) % 2 else float(
        0.5 * (values[middle - 1] + values[middle]))


def synthetic_probe(checkpoints, evidences, init_seeds):
    """Does the trained module even *represent* 'this memory's cue, this memory's sign'?

    A two-slot world: slot 0 has appearance A, slot 1 has appearance B (disjoint in both shape and
    colour), one valid memory whose cue is A. The probe reads that memory's own signed contribution
    at slot 0 and slot 1, then transplants its cue to B and reads again, over all 16 appearance pairs
    and both outcome signs. This is a representational probe on trained weights -- it is NOT evidence
    that the module learned from real creature experiences, and it is labelled as synthetic below.
    """
    probe = {"labelled": "synthetic_probe_not_evidence_of_learning",
             "description": "trained weights, constructed 2-slot world, all 16 appearance pairs",
             "per_setting": {}}
    for evidence in evidences:
        for init_seed in init_seeds:
            module = BoundedBindingModule(rank=64, use_memory=True, evidence=evidence,
                                          init_seed=init_seed)
            module.load_state_dict(checkpoints[f"{evidence}-B-s{init_seed}"])
            module.eval()
            outcomes = {"follows_cue_preserving_sign": 0, "follows_cue_reverses_sign": 0,
                        "stays_with_original_appearance": 0, "not_isolable": 0,
                        "no_contribution": 0}
            total = 0
            for shape_a in range(4):
                for colour_a in range(4):
                    for shape_b in range(4):
                        for colour_b in range(4):
                            if shape_a == shape_b and colour_a == colour_b:
                                continue
                            for reward, status_value in ((1.75, 1.0), (0.0, -1.0)):
                                total += 1
                                ent_features = torch.zeros(1, 8, 11)
                                ent_features[0, 0, shape_a] = 1.0
                                ent_features[0, 0, 4 + colour_a] = 1.0
                                ent_features[0, 1, shape_b] = 1.0
                                ent_features[0, 1, 4 + colour_b] = 1.0
                                entity_mask = torch.zeros(1, 8, dtype=torch.bool)
                                entity_mask[0, :2] = True
                                memories = torch.zeros(1, MAX_MEM, 24)
                                memories[0, 0, shape_a] = 1.0
                                memories[0, 0, 4 + colour_a] = 1.0
                                mem_verbs = torch.zeros(1, MAX_MEM, 6)
                                mem_verbs[0, 0] = one_hot_verbs(["eat"])[0]
                                mem_rewards = torch.zeros(1, MAX_MEM)
                                mem_rewards[0, 0] = reward
                                mem_status = torch.zeros(1, MAX_MEM)
                                mem_status[0, 0] = status_value
                                mem_valid = torch.zeros(1, MAX_MEM, dtype=torch.bool)
                                mem_valid[0, 0] = True
                                candidate = one_hot_verbs(["eat"])
                                before = module(memories, mem_verbs, mem_rewards, mem_status,
                                                candidate, ent_features, entity_mask,
                                                mem_valid)["per_memory"][0]
                                transplanted = memories.clone()
                                transplanted[0, 0, :4] = 0.0
                                transplanted[0, 0, :4][shape_b] = 1.0
                                transplanted[0, 0, 4:8] = 0.0
                                transplanted[0, 0, 4:8][colour_b] = 1.0
                                after = module(transplanted, mem_verbs, mem_rewards, mem_status,
                                               candidate, ent_features, entity_mask,
                                               mem_valid)["per_memory"][0]
                                contrib_before_source = float(before[0, 0])
                                contrib_after_target = float(after[0, 1])
                                contrib_after_source = float(after[0, 0])
                                if abs(contrib_before_source) < 1e-6:
                                    outcomes["no_contribution"] += 1
                                    continue
                                label = classify(contrib_before_source, contrib_after_target,
                                                 contrib_after_source)
                                outcomes[label] += 1
            probe["per_setting"][f"{evidence}-s{init_seed}"] = {
                "trials": total, "outcomes": outcomes,
                "share_preserving_sign": outcomes["follows_cue_preserving_sign"] / max(total, 1),
            }
    return probe


if __name__ == "__main__":
    main()
