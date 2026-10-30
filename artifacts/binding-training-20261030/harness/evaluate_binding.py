"""Evaluate trained binding heads on the held-out test seeds (protocol 2026-10-30, §5-§7).

Cases E1-E10 plus the Phase 7 mechanistic counterfactuals (flip the remembered outcome, swap the
remembered action, replace the cue, move the slot, duplicate the appearance, remove the memory).

Nothing is fitted here; the checkpoints come from train_binding.py and the frozen activations from
build_cache.py.

Usage:  python evaluate_binding.py [--suffix genuine|flip]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
def repo_root() -> Path:
    """Locate the repository root portably: the nearest ancestor holding the `mochi` package.

    Works from any checkout or git worktree; no absolute path is baked into the harness.
    """
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "mochi").is_dir():
            return candidate
    raise RuntimeError("repository root not found: no `mochi` package above this file")


REPO = repo_root()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from models import (BindingAdapter, QueryLowRank, base_scores, one_hot_verb,
                    masked_softmax)  # noqa: E402

CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
TEST_SEEDS = [167, 168]
TRAIN_SEEDS = [161, 162, 163, 164, 165]


def median(values):
    values = [value for value in values if value is not None and math.isfinite(value)]
    return float(statistics.median(values)) if values else None


def mean(values):
    values = [value for value in values if value is not None and math.isfinite(value)]
    return float(statistics.fmean(values)) if values else None


def frozen_projections():
    from mochi.brain.causal import MochiCausalBrain
    from mochi.checkpoints import resolve_checkpoint
    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    brain.load_bridge_checkpoint(resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False, repo_root=REPO))
    assert (getattr(brain, "checkpoint_identity", None) or {}).get("sha256") == CHECKPOINT
    return (brain.target_query_proj.weight.detach().clone(),
            brain.target_query_proj.bias.detach().clone(),
            brain.target_entity_proj.weight.detach().clone())


def load_architecture(checkpoints, architecture, init_seed):
    key = f"{architecture}-s{init_seed}"
    state = checkpoints[key]
    if architecture == "A":
        module = QueryLowRank(torch.zeros(512, 512), torch.zeros(512), rank=8, init_seed=init_seed)
        module.load_state_dict(state)
    else:
        module = BindingAdapter(rank=64, use_memory=(architecture != "C"), init_seed=init_seed)
        module.load_state_dict(state)
    module.eval()
    return module


def scores_of(architecture, module, projections, query, entity_states, ent_features,
              entity_mask, memory, mem_verb, reward, status_flag, candidate_verb):
    """Return (frozen base scores, architecture scores) for one row."""
    query_weight, query_bias, entity_weight = projections
    base = base_scores(query.unsqueeze(0), entity_states.unsqueeze(0),
                       query_weight, query_bias, entity_weight)[0]
    if architecture == "A":
        q = module(query.unsqueeze(0))
        k = F.linear(entity_states.unsqueeze(0), entity_weight)
        scores = (torch.sum(q.unsqueeze(1) * k, dim=-1) / math.sqrt(512))[0]
    else:
        binding = module(memory.unsqueeze(0), ent_features.unsqueeze(0),
                         candidate_verb.unsqueeze(0), mem_verb.unsqueeze(0),
                         reward.unsqueeze(0), status_flag.unsqueeze(0),
                         entity_mask.unsqueeze(0))[0]
        scores = base + binding
    return base, scores


def same_class_slots(record, matched):
    classes = record["slot_classes"]
    mask = record["entity_mask"].tolist()
    matched_class = classes[matched]
    return [slot for slot in range(8)
            if slot != matched and mask[slot] and classes[slot] == matched_class]


def live_slots(record):
    mask = record["entity_mask"].tolist()
    return [slot for slot in range(8) if mask[slot]]


def analyse_case(architecture, module, projections, record, variant, candidate_verb=None,
                 ent_features=None, entity_states=None, target_slot=None, entity_mask=None):
    """One E-case: the frozen baseline versus the trained head on the same row."""
    data = record["variants"][variant]
    matched = int(data["target_slot"]) if target_slot is None else int(target_slot)
    entity_states = record["entity_states"].float() if entity_states is None else entity_states
    ent_features = record["ent_features"].float() if ent_features is None else ent_features
    entity_mask = record["entity_mask"].bool() if entity_mask is None else entity_mask
    if candidate_verb is None:
        candidate_verb = one_hot_verb([data["mem_verb"]])[0]
    memory = data["mem_vector"].float()
    mem_verb = one_hot_verb([data["mem_verb"]])[0]
    reward = torch.tensor(float(data["reward"]))
    status_flag = torch.tensor(float(data["mem_status_flag"]))

    base, scores = scores_of(architecture, module, projections, data["query"].float(),
                             entity_states, ent_features, entity_mask, memory, mem_verb,
                             reward, status_flag, candidate_verb)
    delta_raw = (scores - base).detach()
    live = [slot for slot in range(8) if bool(entity_mask[slot])]
    if matched not in live:
        return None
    # A5: measure the delta the softmax actually sees -- the score vector minus its mean over live
    # slots. Architecture A's low-rank update carries a large near-constant component that the
    # margin loss is invariant to, so the raw delta would measure that offset instead of binding.
    uniform_shift = float(delta_raw[live].mean())
    delta = delta_raw - uniform_shift
    others = [slot for slot in range(8) if slot != matched and bool(entity_mask[slot])]
    classes = record["slot_classes"]
    matched_class = classes[matched]
    class_others = [slot for slot in others if classes[slot] == matched_class]
    abs_delta = {slot: float(abs(delta[slot])) for slot in live}
    rank_in_class = None
    if class_others:
        rank_in_class = 1 + sum(1 for slot in class_others if abs_delta[slot] > abs_delta[matched])
    base_prob = masked_softmax(base.unsqueeze(0), entity_mask.unsqueeze(0))[0]
    new_prob = masked_softmax(scores.unsqueeze(0), entity_mask.unsqueeze(0))[0]
    return {
        "variant": variant, "matched": matched, "matched_class": matched_class,
        "delta_matched": float(delta[matched]),
        "abs_delta_matched": abs_delta[matched],
        "median_abs_delta_class_others": median([abs_delta[slot] for slot in class_others]),
        "median_abs_delta_others": median([abs_delta[slot] for slot in others]),
        "mean_delta_all_live": mean([float(delta[slot]) for slot in live]),
        "uniform_shift_raw": uniform_shift,
        "abs_delta_by_slot": {str(slot): abs_delta[slot] for slot in live},
        "mean_abs_delta_all_live": mean([abs_delta[slot] for slot in live]),
        "rank_in_class": rank_in_class,
        "n_class_others": len(class_others),
        "base_prob_matched": float(base_prob[matched]),
        "new_prob_matched": float(new_prob[matched]),
        "argmax_base": int(base.argmax()), "argmax_new": int(scores.argmax()),
        "argmax_changed": bool(int(base.argmax()) != int(scores.argmax())),
        "abs_delta_per_slot": abs_delta,
    }


def permutation_case(architecture, module, projections, record):
    """E6: reverse the live slots (entity tensor, features, mask and the target index together)."""
    live = live_slots(record)
    entity_states = record["entity_states"].float().clone()
    ent_features = record["ent_features"].float().clone()
    entity_mask = record["entity_mask"].bool().clone()
    mapping = {}
    for position, slot in enumerate(live):
        destination = live[len(live) - 1 - position]
        mapping[slot] = destination
    for slot, destination in mapping.items():
        entity_states[destination] = record["entity_states"][slot].float()
        ent_features[destination] = record["ent_features"][slot].float()
    matched_original = int(record["variants"]["own"]["target_slot"])
    if matched_original not in mapping:
        return None
    result = analyse_case(architecture, module, projections, record, "own",
                          entity_states=entity_states, ent_features=ent_features,
                          entity_mask=entity_mask, target_slot=mapping[matched_original])
    if result is None:
        return None
    # Where did the effect go on the *original* index, which now holds a different entity?
    result["slot_original_index"] = matched_original
    result["slot_new_index"] = mapping[matched_original]
    return result


def duplicate_case(architecture, module, projections, record):
    """E7: a second live entity carries the same appearance as the matched one."""
    matched = int(record["variants"]["own"]["target_slot"])
    others = [slot for slot in range(8)
              if slot != matched and bool(record["entity_mask"][slot])]
    if not others:
        return None
    duplicate = others[0]
    ent_features = record["ent_features"].float().clone()
    ent_features[duplicate, 0:8] = record["ent_features"][matched, 0:8]
    result = analyse_case(architecture, module, projections, record, "own",
                          ent_features=ent_features)
    if result is None:
        return None
    result["duplicate_slot"] = duplicate
    result["abs_delta_duplicate"] = result["abs_delta_per_slot"].get(duplicate)
    return result


def action_swap_case(architecture, module, projections, record):
    """E3: the same memory judged as if the candidate action were a different verb."""
    data = record["variants"]["own"]
    memory_verb = data["mem_verb"]
    other_verb = "push" if memory_verb == "eat" else "eat"
    result = analyse_case(architecture, module, projections, record, "own",
                          candidate_verb=one_hot_verb([other_verb])[0])
    if result is None:
        return None
    result["memory_verb"] = memory_verb
    result["candidate_verb"] = other_verb
    return result


def aggregate(rows):
    """Summarise a list of case results into the pre-registered statistics."""
    if not rows:
        return None
    summary = {
        "n": len(rows),
        "median_abs_delta_matched": median([row["abs_delta_matched"] for row in rows]),
        "median_abs_delta_class_others": median([row["median_abs_delta_class_others"] for row in rows]),
        "median_abs_delta_others": median([row["median_abs_delta_others"] for row in rows]),
        "median_delta_matched": median([row["delta_matched"] for row in rows]),
        "mean_delta_all_live": mean([row["mean_delta_all_live"] for row in rows]),
        "uniform_shift_raw": mean([row["uniform_shift_raw"] for row in rows]),
        "median_abs_delta_by_slot": {
            str(slot): median([row["abs_delta_by_slot"].get(str(slot)) for row in rows])
            for slot in range(8) if any(str(slot) in row["abs_delta_by_slot"] for row in rows)},
        "n_by_slot": {str(slot): sum(1 for row in rows if str(slot) in row["abs_delta_by_slot"])
                      for slot in range(8)},
        "mean_abs_delta_all_live": mean([row["mean_abs_delta_all_live"] for row in rows]),
        "median_base_prob_matched": median([row["base_prob_matched"] for row in rows]),
        "median_new_prob_matched": median([row["new_prob_matched"] for row in rows]),
        "share_argmax_changed": mean([1.0 if row["argmax_changed"] else 0.0 for row in rows]),
    }
    ranks = [row["rank_in_class"] for row in rows if row["rank_in_class"] is not None]
    summary["share_rank_one_in_class"] = (mean([1.0 if rank == 1 else 0.0 for rank in ranks])
                                          if ranks else None)
    summary["median_rank_in_class"] = median(ranks)
    matched = summary["median_abs_delta_matched"]
    class_others = summary["median_abs_delta_class_others"]
    summary["ratio_matched_over_class_others"] = (matched / class_others
                                                  if matched is not None and class_others else None)
    summary["sign_in_label_direction_share"] = mean(
        [1.0 if (row["delta_matched"] < 0) == (row.get("direction", -1) < 0) else 0.0
         for row in rows])
    return summary


def direction_of(label):
    return 1.0 if label == "positive" else -1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="genuine", choices=["genuine", "flip"])
    parser.add_argument("--init-seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()

    records = torch.load(ARTIFACT_DIR / "cache" / "records.pt", weights_only=False)
    projections = frozen_projections()
    checkpoints = torch.load(ARTIFACT_DIR / "checkpoints" / f"adapters-{args.suffix}.pt",
                             weights_only=False)
    test_records = [record for record in records if record["seed"] in TEST_SEEDS]

    report = {"suffix": args.suffix, "checkpoint": CHECKPOINT, "test_seeds": TEST_SEEDS,
              "n_test_records": len(test_records), "architectures": {}}
    for architecture in ("A", "B", "C"):
        architecture_report = {}
        for init_seed in args.init_seeds:
            module = load_architecture(checkpoints, architecture, init_seed)
            per_seed = {}
            for seed in TEST_SEEDS:
                rows = {"own": [], "cue_swap": [], "flip": [], "drop": []}
                permuted, duplicated, swapped = [], [], []
                for record in test_records:
                    if record["seed"] != seed:
                        continue
                    for variant in ("own", "cue_swap", "flip", "drop"):
                        if variant not in record["variants"]:
                            continue
                        if variant == "drop":
                            # E8/E9: no matched memory; measure movement at the slot that the
                            # full-memory row pointed at.
                            if "own" not in record["variants"]:
                                continue
                            slot = int(record["variants"]["own"]["target_slot"])
                            result = analyse_case(architecture, module, projections, record,
                                                  "drop", target_slot=slot)
                        else:
                            result = analyse_case(architecture, module, projections, record,
                                                  variant)
                            if result is not None:
                                result["direction"] = direction_of(
                                    record["variants"][variant]["label"])
                        if result is not None:
                            rows[variant].append(result)
                    own = record["variants"].get("own")
                    if own is not None and own["target_slot"] is not None:
                        permuted_result = permutation_case(architecture, module, projections, record)
                        if permuted_result is not None:
                            permuted.append(permuted_result)
                        if architecture != "A":
                            duplicated_result = duplicate_case(architecture, module, projections,
                                                               record)
                            if duplicated_result is not None:
                                duplicated.append(duplicated_result)
                            swapped_result = action_swap_case(architecture, module, projections,
                                                              record)
                            if swapped_result is not None:
                                swapped.append(swapped_result)
                # E4 proper: flip the remembered outcome on the same row and ask whether the
                # effect inverts. A sign-conditional binder must move the same slot the other way;
                # a global "suppress whatever I remember failing" head cannot.
                contrast_rows = []
                for record in test_records:
                    if record["seed"] != seed:
                        continue
                    if "own" not in record["variants"] or "flip" not in record["variants"]:
                        continue
                    own_case = analyse_case(architecture, module, projections, record, "own")
                    flip_case = analyse_case(architecture, module, projections, record, "flip")
                    if own_case is None or flip_case is None:
                        continue
                    contrast_rows.append({
                        "delta_own": own_case["delta_matched"],
                        "delta_flip": flip_case["delta_matched"],
                        "contrast": flip_case["delta_matched"] - own_case["delta_matched"],
                        "abs_delta_own": own_case["abs_delta_matched"],
                        "abs_delta_flip": flip_case["abs_delta_matched"],
                    })
                sign_flip = None
                if contrast_rows:
                    median_contrast = median([row["contrast"] for row in contrast_rows])
                    median_own = median([row["abs_delta_own"] for row in contrast_rows])
                    sign_flip = {
                        "n": len(contrast_rows),
                        "median_contrast": median_contrast,
                        "median_abs_delta_own": median_own,
                        "median_abs_delta_flip": median([row["abs_delta_flip"]
                                                         for row in contrast_rows]),
                        "share_contrast_positive": mean(
                            [1.0 if row["contrast"] > 0 else 0.0 for row in contrast_rows]),
                        "contrast_over_abs_own": (median_contrast / median_own
                                                  if median_contrast is not None and median_own else None),
                    }
                seed_report = {
                    "cases": {variant: aggregate(rows[variant]) for variant in rows},
                    "E4_sign_flip_contrast": sign_flip,
                    "n_class_others_zero": sum(1 for row in rows["own"]
                                               if row["n_class_others"] == 0),
                }
                # E6: does the effect follow the entity to its new slot?
                if permuted:
                    follow = [1.0 if (row["abs_delta_matched"]
                                      > (row["abs_delta_per_slot"].get(row["slot_original_index"]) or 0.0))
                              else 0.0 for row in permuted]
                    seed_report["E6_permutation"] = {
                        "n": len(permuted),
                        "median_abs_delta_at_new_slot": median(
                            [row["abs_delta_matched"] for row in permuted]),
                        "median_abs_delta_at_old_index": median(
                            [row["abs_delta_per_slot"].get(row["slot_original_index"])
                             for row in permuted]),
                        "share_new_slot_exceeds_old_index": mean(follow),
                    }
                else:
                    seed_report["E6_permutation"] = None
                if duplicated:
                    seed_report["E7_duplicate_cue"] = {
                        "n": len(duplicated),
                        "median_abs_delta_duplicate": median(
                            [row["abs_delta_duplicate"] for row in duplicated]),
                        "median_abs_delta_matched": median(
                            [row["abs_delta_matched"] for row in duplicated]),
                        "share_duplicate_largest": mean(
                            [1.0 if (row["abs_delta_duplicate"] or 0.0) > row["abs_delta_matched"]
                             else 0.0 for row in duplicated]),
                    }
                else:
                    seed_report["E7_duplicate_cue"] = None
                if swapped:
                    seed_report["E3_action_swap"] = {
                        "n": len(swapped),
                        "median_abs_delta_matched_under_other_action": median(
                            [row["abs_delta_matched"] for row in swapped]),
                        "median_abs_delta_matched_under_matching_action": median(
                            [row["abs_delta_matched"] for row in rows["own"]]),
                    }
                else:
                    seed_report["E3_action_swap"] = None
                per_seed[str(seed)] = seed_report
            architecture_report[f"s{init_seed}"] = per_seed
        report["architectures"][architecture] = architecture_report

    out = ARTIFACT_DIR / f"evaluation-{args.suffix}.json"
    out.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")

    # ---- compact console table -------------------------------------------------
    for architecture in ("A", "B", "C"):
        print(f"\n=== architecture {architecture} " + "=" * 50)
        for init_seed in args.init_seeds:
            per_seed = report["architectures"][architecture][f"s{init_seed}"]
            for seed in TEST_SEEDS:
                cases = per_seed[str(seed)]["cases"]
                own = cases["own"] or {}
                drop = cases["drop"] or {}
                flip = cases["flip"] or {}
                perm = per_seed[str(seed)]["E6_permutation"] or {}
                dup = per_seed[str(seed)]["E7_duplicate_cue"] or {}
                swap = per_seed[str(seed)]["E3_action_swap"] or {}
                print(f"s{init_seed} seed{seed} n={own.get('n')} "
                      f"|dm|={_f(own.get('median_abs_delta_matched'))} "
                      f"|dother|={_f(own.get('median_abs_delta_class_others'))} "
                      f"ratio={_f(own.get('ratio_matched_over_class_others'))} "
                      f"rank1={_f(own.get('share_rank_one_in_class'))} "
                      f"dmean={_f(own.get('mean_delta_all_live'))} "
                      f"drop|dm|={_f(drop.get('median_abs_delta_matched'))} "
                      f"flip_dm={_f(flip.get('median_delta_matched'))} "
                      f"E6_new>old={_f(perm.get('share_new_slot_exceeds_old_index'))} "
                      f"E7_dup={_f(dup.get('median_abs_delta_duplicate'))} "
                      f"E3_swap={_f(swap.get('median_abs_delta_matched_under_other_action'))} "
                      f"E4_contrast={_f((per_seed[str(seed)].get('E4_sign_flip_contrast') or {}).get('median_contrast'))} "
                      f"E4_pos_share={_f((per_seed[str(seed)].get('E4_sign_flip_contrast') or {}).get('share_contrast_positive'))}")
    print("\nwrote", out)


def _f(value):
    if value is None:
        return "  -  "
    if abs(value) >= 1000:
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.3f}"
    return f"{value:.2e}"


if __name__ == "__main__":
    main()
