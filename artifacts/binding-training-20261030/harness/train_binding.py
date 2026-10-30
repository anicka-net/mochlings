"""Train architectures A, B and C on the cached frozen activations (protocol 2026-10-30).

Fixed budget, declared schedule, no search. Three initialisation seeds per architecture. Writes
checkpoints (small), a training log and a parameter-count table.

Usage:
    python train_binding.py [--steps 1200] [--variants own cue_swap] [--include-flip]
"""

from __future__ import annotations

import argparse
import json
import math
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

from models import (BindingAdapter, QueryLowRank, VERB_DIM, VERB_NAMES, base_scores,
                    margin_loss, one_hot_verb)  # noqa: E402

CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
SPLITS = {"train": [161, 162, 163, 164, 165], "val": [166], "test": [167, 168]}


def load_cache():
    records = torch.load(ARTIFACT_DIR / "cache" / "records.pt", weights_only=False)
    manifest = json.loads((ARTIFACT_DIR / "cache-manifest.json").read_text())
    assert manifest["checkpoint"]["sha256"] == CHECKPOINT, manifest["checkpoint"]
    return records, manifest


def frozen_projections():
    """The two frozen matrices the pointer uses, taken from the checkpoint itself."""
    from mochi.brain.causal import MochiCausalBrain
    from mochi.checkpoints import resolve_checkpoint
    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    brain.load_bridge_checkpoint(resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False, repo_root=REPO))
    identity = getattr(brain, "checkpoint_identity", None) or {}
    assert identity.get("sha256") == CHECKPOINT, identity
    return (brain.target_query_proj.weight.detach().clone(),
            brain.target_query_proj.bias.detach().clone(),
            brain.target_entity_proj.weight.detach().clone())


def build_examples(records, seeds, variants):
    """Flatten the cache into training examples.

    Each example: the row's frozen entity states and one memory variant's frozen query state,
    plus the matched slot and the label direction (+1 prefer / -1 suppress).
    """
    examples = []
    for record in records:
        if record["seed"] not in seeds:
            continue
        entity_states = record["entity_states"].float()
        entity_mask = record["entity_mask"].bool()
        ent_features = record["ent_features"].float()
        for variant in variants:
            if variant not in record["variants"]:
                continue
            data = record["variants"][variant]
            if data["target_slot"] is None:
                continue
            label = data["label"]
            if label == "neutral":
                continue
            direction = 1.0 if label == "positive" else -1.0
            examples.append({
                "row_key": f"{record['seed']}-{record['actor']}-{record['tick']}",
                "seed": record["seed"], "actor": record["actor"], "variant": variant,
                "query": data["query"].float(),
                "entity_states": entity_states,
                "entity_mask": entity_mask,
                "ent_features": ent_features,
                "memory": data["mem_vector"].float(),
                "mem_verb": data["mem_verb"],
                "reward": float(data["reward"]),
                "status_flag": float(data["mem_status_flag"]),
                "target_slot": int(data["target_slot"]),
                "direction": direction,
                "label": label,
            })
    return examples


def stack(examples):
    """Collapse a list of examples into batched tensors."""
    return {
        "query": torch.stack([example["query"] for example in examples]),
        "entity_states": torch.stack([example["entity_states"] for example in examples]),
        "entity_mask": torch.stack([example["entity_mask"] for example in examples]),
        "ent_features": torch.stack([example["ent_features"] for example in examples]),
        "memory": torch.stack([example["memory"] for example in examples]),
        "mem_verb": one_hot_verb([example["mem_verb"] for example in examples]),
        "reward": torch.tensor([example["reward"] for example in examples]),
        "status_flag": torch.tensor([example["status_flag"] for example in examples]),
        "target_slot": torch.tensor([example["target_slot"] for example in examples]),
        "direction": torch.tensor([example["direction"] for example in examples]),
        "candidate_verb": one_hot_verb([example["mem_verb"] for example in examples]),
    }


def scores_for(architecture, module, batch, projections, candidate_verb=None):
    query_weight, query_bias, entity_weight = projections
    if architecture == "A":
        q = module(batch["query"])
        k = F.linear(batch["entity_states"], entity_weight)
        scores = torch.sum(q.unsqueeze(1) * k, dim=-1) / math.sqrt(512)
    else:
        scores = base_scores(batch["query"], batch["entity_states"],
                             query_weight, query_bias, entity_weight)
        action = batch["candidate_verb"] if candidate_verb is None else candidate_verb
        binding = module(batch["memory"], batch["ent_features"], action,
                         batch["mem_verb"], batch["reward"], batch["status_flag"],
                         batch["entity_mask"])
        scores = scores + binding
    return scores


def evaluate_loss(architecture, module, examples, projections):
    if not examples:
        return None
    batch = stack(examples)
    with torch.no_grad():
        scores = scores_for(architecture, module, batch, projections)
        return float(margin_loss(scores, batch))


def train_one(architecture, examples_train, examples_val, projections, steps, seed, include_flip):
    if architecture == "A":
        query_weight, query_bias, _ = projections
        module = QueryLowRank(query_weight, query_bias, rank=8, init_seed=seed)
        params = [module.U, module.V]
    else:
        module = BindingAdapter(rank=64, use_memory=(architecture != "C"), init_seed=seed)
        params = list(module.parameters())
    optimiser = torch.optim.Adam(params, lr=3e-3, weight_decay=0.0)
    batch_size = 64
    order = list(range(len(examples_train)))
    generator = torch.Generator().manual_seed(seed)
    history = []
    for step in range(steps):
        if step % len(examples_train) == 0:
            permutation = torch.randperm(len(order), generator=generator).tolist()
        chunk = [examples_train[order[index]]
                 for index in permutation[(step * batch_size) % len(order):
                                          (step * batch_size) % len(order) + batch_size]]
        if len(chunk) < 2:
            chunk = [examples_train[order[index]] for index in permutation[:batch_size]]
        batch = stack(chunk)
        scores = scores_for(architecture, module, batch, projections)
        loss = margin_loss(scores, batch)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimiser.step()
        if step % 100 == 0 or step == steps - 1:
            history.append({"step": step, "train_loss": round(float(loss), 5),
                            "val_loss": evaluate_loss(architecture, module, examples_val, projections)})
    return module, history


def parameter_count(architecture, module):
    if architecture == "A":
        return int(module.U.numel() + module.V.numel())
    return int(sum(p.numel() for p in module.parameters()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--variants", nargs="+", default=["own", "cue_swap"])
    parser.add_argument("--include-flip", action="store_true",
                        help="include the synthetic positive class (declared separately)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()

    records, manifest = load_cache()
    projections = frozen_projections()
    variants = list(args.variants) + (["flip"] if args.include_flip else [])

    train_examples = build_examples(records, SPLITS["train"], variants)
    val_examples = build_examples(records, SPLITS["val"], variants)
    print(f"examples: train {len(train_examples)}, val {len(val_examples)}, variants {variants}")

    log = {"steps": args.steps, "variants": variants, "include_flip": args.include_flip,
           "splits": SPLITS, "checkpoint": manifest["checkpoint"],
           "cache_sha256": manifest["cache_sha256_records"], "runs": {}}
    checkpoints = {}
    for architecture in ("A", "B", "C"):
        for seed in args.seeds:
            module, history = train_one(architecture, train_examples, val_examples,
                                        projections, args.steps, seed, args.include_flip)
            key = f"{architecture}-s{seed}"
            log["runs"][key] = {
                "parameter_count": parameter_count(architecture, module),
                "history": history,
                "final_train_loss": history[-1]["train_loss"],
                "final_val_loss": history[-1]["val_loss"],
                "delta_weight_norm": (module.delta_norm() if architecture == "A"
                                      else module.binding_norm()),
            }
            checkpoints[key] = {name: value.detach().clone()
                                for name, value in module.state_dict().items()}
            print(f"{key}: params={log['runs'][key]['parameter_count']} "
                  f"train={history[-1]['train_loss']} val={history[-1]['val_loss']}")

    out_dir = ARTIFACT_DIR / "checkpoints"
    out_dir.mkdir(exist_ok=True)
    suffix = "flip" if args.include_flip else "genuine"
    torch.save(checkpoints, out_dir / f"adapters-{suffix}.pt")
    (ARTIFACT_DIR / f"train-log-{suffix}.json").write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")
    print("wrote", out_dir / f"adapters-{suffix}.pt", "and", ARTIFACT_DIR / f"train-log-{suffix}.json")


if __name__ == "__main__":
    main()
