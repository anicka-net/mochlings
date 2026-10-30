"""Mechanism of architecture A: what did the trained query update actually learn?

The pre-registered mechanism question (protocol §8) for A is whether the trained low-rank update
makes the query move *away from the remembered cue's key* (content-addressable suppression) or
whether it learned something else -- for example one fixed direction in key space that happens to
suppress whatever is nearest.

Measured, per test row:
  * |dq| and its cosine with the matched key, with same-class other keys, with all other keys
  * how much of |dq| is the *same* across rows: ||mean(dq)|| / mean(||dq||)  (1.0 means every row
    receives exactly the same query perturbation -- a constant direction, not a memory-conditional one)
  * the same statistic for own-memory rows versus memory-removed (drop) rows, which is the
    query-side analogue of the E9 ablation

Usage: python mechanism_query.py [--suffix genuine|flip]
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

from models import QueryLowRank, base_scores, one_hot_verb  # noqa: E402

CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
TEST_SEEDS = [167, 168]


def median(values):
    values = [value for value in values if value is not None and math.isfinite(value)]
    return float(statistics.median(values)) if values else None


def frozen_projections():
    from mochi.brain.causal import MochiCausalBrain
    from mochi.checkpoints import resolve_checkpoint
    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    brain.load_bridge_checkpoint(resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False, repo_root=REPO))
    assert (getattr(brain, "checkpoint_identity", None) or {}).get("sha256") == CHECKPOINT
    return (brain.target_query_proj.weight.detach().clone(),
            brain.target_query_proj.bias.detach().clone(),
            brain.target_entity_proj.weight.detach().clone())


def analyse_row(module, projections, record, variant, matched_override=None):
    query_weight, query_bias, entity_weight = projections
    data = record["variants"][variant]
    query = data["query"].float()
    entity_states = record["entity_states"].float()
    entity_mask = record["entity_mask"].bool()
    matched = data["target_slot"] if matched_override is None else matched_override
    if matched is None:
        return None
    q_base = F.linear(query.unsqueeze(0), query_weight, query_bias)[0]
    q_new = module(query.unsqueeze(0))[0]
    dq = q_new - q_base
    keys = F.linear(entity_states, entity_weight)
    def cosine(vector, key):
        return float(torch.dot(vector, key) / (vector.norm() * key.norm() + 1e-12))
    live = [slot for slot in range(8) if bool(entity_mask[slot])]
    if matched not in live:
        return None
    classes = record["slot_classes"]
    class_others = [slot for slot in live if slot != matched
                    and classes[slot] == classes[matched]]
    others = [slot for slot in live if slot != matched]
    base_scores_row = base_scores(query.unsqueeze(0), entity_states.unsqueeze(0),
                                  query_weight, query_bias, entity_weight)[0]
    return {
        "dq_norm": float(dq.norm()),
        "dq": dq,
        "cos_matched": cosine(dq, keys[matched]),
        "cos_class_others": median([cosine(dq, keys[slot]) for slot in class_others]),
        "cos_others": median([cosine(dq, keys[slot]) for slot in others]),
        "cos_base_matched": cosine(q_base, keys[matched]),
        "base_score_matched": float(base_scores_row[matched]),
        "base_prob_matched": float(F.softmax(base_scores_row.masked_fill(~entity_mask, -1e9), -1)[matched]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="genuine", choices=["genuine", "flip"])
    args = parser.parse_args()

    records = torch.load(ARTIFACT_DIR / "cache" / "records.pt", weights_only=False)
    checkpoints = torch.load(ARTIFACT_DIR / "checkpoints" / f"adapters-{args.suffix}.pt",
                             weights_only=False)
    projections = frozen_projections()
    test_records = [record for record in records if record["seed"] in TEST_SEEDS]

    report = {"suffix": args.suffix, "checkpoint": CHECKPOINT, "architectures": {}}
    for init_seed in (0, 1, 2):
        module = QueryLowRank(torch.zeros(512, 512), torch.zeros(512), rank=8, init_seed=init_seed)
        module.load_state_dict(checkpoints[f"A-s{init_seed}"])
        module.eval()
        report["architectures"].setdefault(f"s{init_seed}", {})
        for seed in TEST_SEEDS:
            own_rows, drop_rows = [], []
            for record in test_records:
                if record["seed"] != seed:
                    continue
                result = analyse_row(module, projections, record, "own")
                if result is not None:
                    own_rows.append(result)
                if "drop" in record["variants"] and record["variants"]["own"]["target_slot"] is not None:
                    drop_result = analyse_row(module, projections, record, "drop",
                                              matched_override=record["variants"]["own"]["target_slot"])
                    if drop_result is not None:
                        drop_rows.append(drop_result)
            if not own_rows:
                continue
            dq_stack = torch.stack([row["dq"] for row in own_rows])
            mean_dq = dq_stack.mean(dim=0)
            per_row_norm = dq_stack.norm(dim=1)
            invariant_share = float(mean_dq.norm() / per_row_norm.mean())
            own_cos = torch.stack([row["dq"] for row in own_rows])
            drop_mean_norm = (torch.stack([row["dq"] for row in drop_rows]).mean(dim=0).norm()
                              if drop_rows else None)
            report["architectures"][f"s{init_seed}"][str(seed)] = {
                "n": len(own_rows),
                "median_dq_norm": median([row["dq_norm"] for row in own_rows]),
                "median_dq_norm_drop_rows": median([row["dq_norm"] for row in drop_rows]),
                "share_of_dq_that_is_row_invariant": invariant_share,
                "cos_dq_with_mean_dq": float(
                    torch.nn.functional.cosine_similarity(
                        dq_stack, mean_dq.unsqueeze(0).expand_as(dq_stack), dim=1).median()),
                "median_cos_matched": median([row["cos_matched"] for row in own_rows]),
                "median_cos_class_others": median([row["cos_class_others"] for row in own_rows]),
                "median_cos_others": median([row["cos_others"] for row in own_rows]),
                "share_cos_matched_more_negative_than_class_others": median(
                    [1.0 if row["cos_matched"] < (row["cos_class_others"] or 0.0) else 0.0
                     for row in own_rows]),
                "median_base_prob_matched": median([row["base_prob_matched"] for row in own_rows]),
                "median_base_score_matched": median([row["base_score_matched"] for row in own_rows]),
                "drop_mean_dq_norm": float(drop_mean_norm) if drop_mean_norm is not None else None,
                "cos_between_own_mean_dq_and_drop_mean_dq": (
                    float(F.cosine_similarity(mean_dq.unsqueeze(0),
                                              torch.stack([row["dq"] for row in drop_rows]).mean(dim=0).unsqueeze(0)))
                    if drop_rows else None),
            }

    out = ARTIFACT_DIR / f"mechanism-query-{args.suffix}.json"
    out.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
    for init_seed in (0, 1, 2):
        for seed in TEST_SEEDS:
            entry = report["architectures"][f"s{init_seed}"][str(seed)]
            print(f"A-s{init_seed} seed{seed}: |dq|={entry['median_dq_norm']:.3f} "
                  f"row-invariant share={entry['share_of_dq_that_is_row_invariant']:.3f} "
                  f"cos(dq,mean dq)={entry['cos_dq_with_mean_dq']:.3f} "
                  f"cos_matched={entry['median_cos_matched']:.3f} "
                  f"cos_class_others={entry['median_cos_class_others']:.3f} "
                  f"share_matched_more_negative={entry['share_cos_matched_more_negative_than_class_others']:.2f} "
                  f"base_prob_matched={entry['median_base_prob_matched']:.4f} "
                  f"own-vs-drop cos={entry['cos_between_own_mean_dq_and_drop_mean_dq']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
