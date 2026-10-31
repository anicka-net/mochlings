"""Evaluate the bounded binding module against its control C and baseline A (protocol §6).

E1a same-appearance transfer (different id)   E1b suppression (status evidence only)
E2  action congruence                        E3  conflicting evidence / abstention
E4  boundedness                              E5  memory-selection leakage (id shuffle)
E6  no relevant memory                       E7  controlled geometry (slot permutation)
E8  appearance collisions                    E9  baselines A and C
E10 held-out worlds, reported per seed

Nothing is fitted here. Usage: python evaluate_module.py
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))

from models_module import (BoundedBindingModule, CAP, ABSTAIN, LowRankQuery, base_scores,
                           masked_softmax, one_hot_verbs)  # noqa: E402
from train_module import (MAX_MEM, OPPOSITE, REPO, appearance_matches, build_examples,
                          candidate_verbs_for, frozen_projections, memory_tensors,
                          slot_labels, stack)  # noqa: E402

CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
TEST_SEEDS = [167, 168]


def median(values):
    values = [value for value in values if value is not None and math.isfinite(value)]
    return float(statistics.median(values)) if values else None


def mean(values):
    values = [value for value in values if value is not None and math.isfinite(value)]
    return float(statistics.fmean(values)) if values else None


def share(flags):
    return mean([1.0 if flag else 0.0 for flag in flags])


def load_modules(checkpoints, evidence, init_seed, projections):
    modules = {}
    for kind in ("B", "C"):
        for variant in ([evidence] if kind == "B" else ["reward"]):
            key = f"{variant}-{kind}-s{init_seed}"
            module = BoundedBindingModule(rank=64, use_memory=(kind != "C"), evidence=variant,
                                          init_seed=init_seed)
            module.load_state_dict(checkpoints[key])
            module.eval()
            modules[kind] = module
    query_weight, query_bias, _ = projections
    module = LowRankQuery(query_weight, query_bias, rank=8, init_seed=init_seed)
    module.load_state_dict(checkpoints[f"{evidence}-A-s{init_seed}"])
    module.eval()
    modules["A"] = module
    return modules


def score_rows(kind, module, records, projections, candidate_verb_override=None):
    """Return per-record dicts with base, binding and the labels actually used."""
    rows = []
    for record in records:
        vectors, verbs, rewards, status, valid = memory_tensors(record)
        for candidate in candidate_verbs_for(record):
            if candidate_verb_override is not None and candidate != candidate_verb_override:
                continue
            evidence = getattr(module, "evidence", "reward") if kind != "C" else "reward"
            labels, excluded = slot_labels(record, evidence, candidate)
            base = base_scores(record["query_state"].float().unsqueeze(0),
                               record["entity_states"].float().unsqueeze(0),
                               projections[0], projections[1], projections[2])[0]
            if kind == "A":
                import torch.nn.functional as F
                query = module(record["query_state"].float().unsqueeze(0))
                keys = F.linear(record["entity_states"].float().unsqueeze(0), projections[2])
                total = (torch.sum(query.unsqueeze(1) * keys, dim=-1) / math.sqrt(512))[0]
                binding = total - base
                per_memory = None
                share_map = None
                conflict = torch.zeros(8, dtype=torch.bool)
            else:
                out = module(vectors.unsqueeze(0), one_hot_verbs(verbs).unsqueeze(0),
                             rewards.unsqueeze(0), status.unsqueeze(0),
                             one_hot_verbs([candidate]),
                             record["ent_features"].float().unsqueeze(0),
                             record["entity_mask"].bool().unsqueeze(0),
                             valid.unsqueeze(0))
                binding = out["binding"][0]
                total = base + binding
                per_memory = out["per_memory"][0]
                share_map = out["share"][0]
                conflict = out["conflict"][0]
            rows.append({
                "seed": record["seed"],
                "candidate": candidate,
                "base": base, "binding": binding, "total": total,
                "labels": labels, "excluded": excluded,
                "entity_mask": record["entity_mask"].bool(),
                "ent_features": record["ent_features"].float(),
                "memories": vectors, "mem_verbs": one_hot_verbs(verbs),
                "mem_rewards": rewards, "mem_status": status, "mem_valid": valid,
                "match": appearance_matches(record),
                "per_memory": per_memory, "share": share_map, "conflict": conflict,
                "eval_only": record["eval_only"],
            })
    return rows


def positive_slots(row):
    return [slot for slot in range(8) if float(row["labels"][slot]) > 0.5]


def negative_slots(row):
    return [slot for slot in range(8) if float(row["labels"][slot]) < -0.5]


def same_class_others(row, slot):
    classes = row["eval_only"]["slot_classes"]
    return [other for other in range(8)
            if other != slot and bool(row["entity_mask"][other]) and classes[other] == classes[slot]]


def summarise(rows):
    """The pre-registered statistics for one architecture on one test world.

    A1: E1a/E1b are scored at the decision level (argmax correctness) and by relative delta, because the
    sign of an absolute score delta is not the decision -- a large uniform shift can preserve or break
    ordering without its own sign meaning anything.
    """
    positives, suppressions, conflicts, collisions = [], [], [], []
    base_top1, total_top1, relative_deltas, prob_changes = [], [], [], []
    negative_argmax_base, negative_argmax_total, multi_match_shares = [], [], []
    max_abs_binding = 0.0
    max_top_probability = 0.0
    max_single_memory_share = 0.0
    different_id, same_id = [], []
    for row in rows:
        binding = row["binding"]
        max_abs_binding = max(max_abs_binding, float(binding.abs().max()))
        probabilities = masked_softmax(row["total"].unsqueeze(0), row["entity_mask"].unsqueeze(0))[0]
        max_top_probability = max(max_top_probability, float(probabilities.max()))
        base_probabilities = masked_softmax(row["base"].unsqueeze(0),
                                           row["entity_mask"].unsqueeze(0))[0]
        live = [slot for slot in range(8) if bool(row["entity_mask"][slot])]
        labelled = positive_slots(row)
        if labelled:
            base_top1.append(int(row["base"].argmax()) in labelled)
            total_top1.append(int(row["total"].argmax()) in labelled)
            for slot in labelled:
                competitors = [other for other in live if other != slot]
                if not competitors:
                    continue
                relative_deltas.append(float(binding[slot])
                                        - median([float(binding[other]) for other in competitors]))
                prob_changes.append(float(probabilities[slot]) - float(base_probabilities[slot]))
        negatives = negative_slots(row)
        if negatives:
            negative_argmax_base.append(int(row["base"].argmax()) in negatives)
            negative_argmax_total.append(int(row["total"].argmax()) in negatives)
        for slot in range(8):
            if not bool(row["entity_mask"][slot]):
                continue
            matching = int(row["match"][slot].sum())
            if matching >= 2 and row["share"] is not None:
                multi_match_shares.append(float(row["share"][:, slot].max()))
        for slot in positive_slots(row):
            competitors = same_class_others(row, slot)
            entry = {
                "binding": float(binding[slot]),
                "competitor_abs": median([abs(float(binding[other])) for other in competitors]),
                "class": row["eval_only"]["slot_classes"][slot],
                "slot_id": row["eval_only"]["slot_ids"][slot],
            }
            positives.append(entry)
            if row["share"] is not None:
                max_single_memory_share = max(max_single_memory_share,
                                              float(row["share"][:, slot].max()))
        for slot in negative_slots(row):
            competitors = same_class_others(row, slot)
            suppressions.append({
                "binding": float(binding[slot]),
                "competitor_abs": median([abs(float(binding[other])) for other in competitors]),
            })
        for slot in range(8):
            if bool(row["excluded"][slot]) and bool(row["entity_mask"][slot]):
                conflicts.append({"abs_binding": abs(float(binding[slot])),
                                  "abstains": abs(float(binding[slot])) < ABSTAIN})
        for slot in range(8):
            if bool(row["entity_mask"][slot]) and row["eval_only"]["slot_classes"][slot] == "other":
                if any(bool(row["match"][slot, index]) and float(row["mem_rewards"][index]) > 0
                       for index in range(MAX_MEM)):
                    collisions.append({"binding": float(binding[slot]),
                                       "class": row["eval_only"]["slot_classes"][slot]})

    summary = {
        "rows": len(rows),
        "E1a_positive_slots": len(positives),
        "E1a_median_binding_at_positive": median([entry["binding"] for entry in positives]),
        "E1a_median_competitor_abs": median([entry["competitor_abs"] for entry in positives]),
        "E1a_share_raised": share([entry["binding"] > 0 for entry in positives]),
        "E1a_ratio_over_competitors": None,
        "E1b_negative_slots": len(suppressions),
        "E1b_median_binding_at_negative": median([entry["binding"] for entry in suppressions]),
        "E1b_share_suppressed": share([entry["binding"] < 0 for entry in suppressions]),
        "E3_conflict_slots": len(conflicts),
        "E3_share_abstains": share([entry["abstains"] for entry in conflicts]),
        "E3_median_abs_binding_conflict": median([entry["abs_binding"] for entry in conflicts]),
        "E4_max_abs_binding": max_abs_binding,
        "E4_cap": CAP,
        "E4_max_top_probability": max_top_probability,
        "E4_bound_satisfied": max_abs_binding <= CAP + 1e-6,
        "E4_max_single_memory_share": max_single_memory_share,
        "E8_collision_slots": len(collisions),
        "E8_median_binding_collision": median([entry["binding"] for entry in collisions]),
    }
    summary.update({
        "A1_base_top1_share": share(base_top1),
        "A1_total_top1_share": share(total_top1),
        "A1_top1_gain": (share(total_top1) - share(base_top1)) if base_top1 else None,
        "A1_median_relative_delta": median(relative_deltas),
        "A1_median_prob_change": median(prob_changes),
        "A1_negative_argmax_share_base": share(negative_argmax_base),
        "A1_negative_argmax_share_total": share(negative_argmax_total),
        "A1_multi_match_slots": len(multi_match_shares),
        "A1_multi_match_max_share": median(multi_match_shares),
    })
    positives_median = summary["E1a_median_binding_at_positive"]
    competitors = summary["E1a_median_competitor_abs"]
    if positives_median is not None and competitors:
        summary["E1a_ratio_over_competitors"] = abs(positives_median) / competitors
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--suffix", default="regularised")
    parser.add_argument("--checkpoints", default=None,
                        help="checkpoint file name; defaults to modules-<suffix>.pt. "
                             "Use modules-v2-<suffix>.pt for the corrected control C.")
    parser.add_argument("--report-suffix", default=None,
                        help="output name; defaults to <suffix> so the original run is preserved")
    args = parser.parse_args()

    records = torch.load(ARTIFACT_DIR / "cache" / "records.pt", weights_only=False)
    checkpoint_file = args.checkpoints or f"modules-{args.suffix}.pt"
    checkpoints = torch.load(ARTIFACT_DIR / "checkpoints" / checkpoint_file, weights_only=False)
    report_name = args.report_suffix or args.suffix
    projections = frozen_projections()
    test_records = [record for record in records if record["seed"] in TEST_SEEDS]

    report = {"checkpoint": CHECKPOINT, "test_seeds": TEST_SEEDS,
              "checkpoint_file": checkpoint_file, "report_name": report_name,
              "architectures": {}}
    for evidence in ("reward", "status"):
        for init_seed in args.init_seeds:
            modules = load_modules(checkpoints, evidence, init_seed, projections)
            key = f"{evidence}-s{init_seed}"
            report["architectures"][key] = {}
            for seed in TEST_SEEDS:
                subset = [record for record in test_records if record["seed"] == seed]
                entry = {}
                for kind in ("B", "C", "A"):
                    rows = score_rows(kind, modules[kind], subset, projections)
                    entry[kind] = summarise(rows)
                    if kind == "B":
                        # E5: id shuffle must be bit-identical -- ids are not an input at all.
                        before = torch.stack([row["binding"] for row in rows])
                        for row in rows:
                            ids = row["eval_only"]["slot_ids"][:]
                            ids.reverse()
                            row["eval_only"]["slot_ids"] = ids
                        after_rows = score_rows(kind, modules[kind], subset, projections)
                        after = torch.stack([row["binding"] for row in after_rows])
                        entry["E5_id_shuffle_bit_identical"] = bool(torch.equal(before, after))
                        # E6: remove every memory -> contribution must vanish exactly.
                        zero_rows = []
                        for row in rows:
                            out = modules[kind](
                                torch.zeros_like(row["memories"]).unsqueeze(0),
                                row["mem_verbs"].unsqueeze(0), torch.zeros(1, MAX_MEM),
                                torch.zeros(1, MAX_MEM),
                                one_hot_verbs([row["candidate"]]),
                                row["ent_features"].unsqueeze(0),
                                row["entity_mask"].unsqueeze(0),
                                torch.zeros(1, MAX_MEM, dtype=torch.bool))
                            zero_rows.append(float(out["binding"].abs().max()))
                        entry["E6_max_binding_without_memories"] = max(zero_rows)
                        # E2: does the candidate action matter? Compare each row's positive slot
                        # under the congruent verb with the same slot under the mismatched verb.
                        deltas = []
                        for verb in ("push", "eat"):
                            alt_rows = score_rows(kind, modules[kind], subset, projections,
                                                  candidate_verb_override=verb)
                            alt_by_row = {}
                            for alt in alt_rows:
                                alt_by_row[(alt["seed"], tuple(alt["eval_only"]["slot_ids"]),
                                            alt["candidate"])] = alt
                            for row in rows:
                                slots = positive_slots(row)
                                if not slots or row["candidate"] == verb:
                                    continue
                                alt = alt_by_row.get((row["seed"],
                                                      tuple(row["eval_only"]["slot_ids"]), verb))
                                if alt is None:
                                    continue
                                deltas.append((float(row["binding"][slots[0]]),
                                               float(alt["binding"][slots[0]])))
                        entry["E2_verb_congruence"] = {
                            "pairs": len(deltas),
                            "median_binding_congruent": median([pair[0] for pair in deltas]),
                            "median_binding_mismatched": median([pair[1] for pair in deltas]),
                        }
                        # ---- A3/E11: cue transplant. The effect must follow the remembered appearance.
                        transplanted = []
                        for row in rows:
                            slots = positive_slots(row)
                            if not slots:
                                continue
                            source = slots[0]
                            live = [slot for slot in range(8) if bool(row["entity_mask"][slot])]
                            targets = [slot for slot in live if slot != source]
                            if not targets:
                                continue
                            target = targets[0]
                            cue = (int(row["ent_features"][target, :4].argmax()),
                                   int(row["ent_features"][target, 4:8].argmax()))
                            index = next(i for i in range(MAX_MEM)
                                         if bool(row["match"][source, i])
                                         and float(row["mem_rewards"][i]) > 0)
                            memories = row["memories"].clone()
                            memories[index, :4] = 0.0
                            memories[index, :4][cue[0]] = 1.0
                            memories[index, 4:8] = 0.0
                            memories[index, 4:8][cue[1]] = 1.0
                            out = modules["B"](memories.unsqueeze(0),
                                               row["mem_verbs"].unsqueeze(0),
                                               row["mem_rewards"].unsqueeze(0),
                                               row["mem_status"].unsqueeze(0),
                                               one_hot_verbs([row["candidate"]]),
                                               row["ent_features"].unsqueeze(0),
                                               row["entity_mask"].unsqueeze(0),
                                               row["mem_valid"].unsqueeze(0))
                            binding_after = out["binding"][0]
                            before_source = float(row["binding"][source])
                            after_target = float(binding_after[target])
                            after_source = float(binding_after[source])
                            followed = (abs(after_target) > 0.5 * abs(before_source)
                                        and abs(after_source) < 0.5 * abs(before_source))
                            transplanted.append({"followed": followed,
                                                 "before_source": before_source,
                                                 "after_target": after_target,
                                                 "after_source": after_source})
                        entry["E11_cue_transplant"] = {
                            "rows": len(transplanted),
                            "share_follows_appearance": share([item["followed"]
                                                               for item in transplanted]),
                            "median_before_source": median([item["before_source"]
                                                            for item in transplanted]),
                            "median_after_target": median([item["after_target"]
                                                           for item in transplanted]),
                            "median_after_source": median([item["after_source"]
                                                           for item in transplanted]),
                        }
                        # ---- A3/E12: retrieval-order invariance (C must also be unchanged)
                        order_deltas, control_deltas = 0.0, 0.0
                        for row in rows:
                            permutation = [1, 0, 3, 2]
                            permuted = row["memories"][permutation]
                            verbs = row["mem_verbs"][permutation]
                            rewards = row["mem_rewards"][permutation]
                            status = row["mem_status"][permutation]
                            valid = row["mem_valid"][permutation]
                            for kind_name in ("B", "C"):
                                base_out = modules[kind_name](row["memories"].unsqueeze(0),
                                                              row["mem_verbs"].unsqueeze(0),
                                                              row["mem_rewards"].unsqueeze(0),
                                                              row["mem_status"].unsqueeze(0),
                                                              one_hot_verbs([row["candidate"]]),
                                                              row["ent_features"].unsqueeze(0),
                                                              row["entity_mask"].unsqueeze(0),
                                                              row["mem_valid"].unsqueeze(0))["binding"][0]
                                perm_out = modules[kind_name](permuted.unsqueeze(0),
                                                              verbs.unsqueeze(0),
                                                              rewards.unsqueeze(0),
                                                              status.unsqueeze(0),
                                                              one_hot_verbs([row["candidate"]]),
                                                              row["ent_features"].unsqueeze(0),
                                                              row["entity_mask"].unsqueeze(0),
                                                              valid.unsqueeze(0))["binding"][0]
                                difference = float((base_out - perm_out).abs().max())
                                if kind_name == "C":
                                    control_deltas = max(control_deltas, difference)
                                else:
                                    order_deltas = max(order_deltas, difference)
                        entry["E12_order_invariance"] = {
                            "max_abs_difference_B": order_deltas,
                            "max_abs_difference_C": control_deltas,
                            "B_invariant": order_deltas <= 1e-5,
                            "C_invariant": control_deltas <= 1e-5,
                        }
                report["architectures"][key][str(seed)] = entry

    out = ARTIFACT_DIR / f"evaluation-{report_name}.json"
    out.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")

    for evidence in ("reward", "status"):
        print(f"\n=== evidence {evidence} " + "=" * 46)
        for init_seed in args.init_seeds:
            for seed in TEST_SEEDS:
                entry = report["architectures"][f"{evidence}-s{init_seed}"][str(seed)]
                for kind in ("B", "C", "A"):
                    summary = entry[kind]
                    print(f"s{init_seed} seed{seed} {kind}: "
                          f"pos n={summary['E1a_positive_slots']} "
                          f"b={_f(summary['E1a_median_binding_at_positive'])} "
                          f"comp={_f(summary['E1a_median_competitor_abs'])} "
                          f"ratio={_f(summary['E1a_ratio_over_competitors'])} "
                          f"raised={_f(summary['E1a_share_raised'])} "
                          f"neg n={summary['E1b_negative_slots']} "
                          f"b={_f(summary['E1b_median_binding_at_negative'])} "
                          f"supp={_f(summary['E1b_share_suppressed'])} "
                          f"conf n={summary['E3_conflict_slots']} "
                          f"abstain={_f(summary['E3_share_abstains'])} "
                          f"max|b|={summary['E4_max_abs_binding']:.3f} "
                          f"maxp={summary['E4_max_top_probability']:.3f} "
                          f"share1={summary['E4_max_single_memory_share']:.2f} "
                          f"top1 {_f(summary['A1_base_top1_share'])}->{_f(summary['A1_total_top1_share'])} "
                          f"reld={_f(summary['A1_median_relative_delta'])} "
                          f"dp={_f(summary['A1_median_prob_change'])}")
                print(f"      E5 identical={entry.get('E5_id_shuffle_bit_identical')} "
                      f"E6 no-memory max|b|={_f(entry.get('E6_max_binding_without_memories'))} "
                      f"E2 {entry.get('E2_verb_congruence')}")
                transplant = entry.get("E11_cue_transplant") or {}
                order = entry.get("E12_order_invariance") or {}
                print(f"      E11 transplant rows={transplant.get('rows')} "
                      f"follows={_f(transplant.get('share_follows_appearance'))} "
                      f"src_before={_f(transplant.get('median_before_source'))} "
                      f"tgt_after={_f(transplant.get('median_after_target'))} "
                      f"src_after={_f(transplant.get('median_after_source'))} "
                      f"| E12 B={order.get('B_invariant')} C={order.get('C_invariant')}")
    print("\nwrote", out)


def _f(value):
    if value is None:
        return "  -  "
    if abs(value) >= 1:
        return f"{value:.3f}"
    return f"{value:.2e}"


if __name__ == "__main__":
    main()
