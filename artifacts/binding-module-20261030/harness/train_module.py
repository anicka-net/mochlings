"""Train the bounded binding module, its control C, and baseline A on the same rows and labels.

Protocol: docs/BINDING-MODULE-PROTOCOL-20261030.md (§4 splits, §5 labels and loss). Fixed budget,
no search, three initialisation seeds. Labels come from recorded outcomes plus observable appearance
matches -- never from simulator truth, and never from `target_id`.

Two evidence variants are trained, as declared:
  reward  the outcome sign comes from `reward` alone (what the 24-dim vector carries)
  status  additionally reads the recorded status flag (the bit the previous study's B was given)

Usage: python train_module.py [--steps 1200] [--seeds 0 1 2]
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

from models_module import (BoundedBindingModule, LowRankQuery, base_scores, masked_softmax,
                           one_hot_verbs, pairwise_margin_loss, VERB_NAMES)  # noqa: E402

CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
SPLITS = {"train": [161, 162, 163, 164, 165], "val": [166], "test": [167, 168]}
MAX_MEM = 4
OPPOSITE = {"eat": "push", "push": "eat"}


def repo_root() -> Path:
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "mochi").is_dir():
            return candidate
    raise RuntimeError("repository root not found")


REPO = repo_root()


def frozen_projections():
    sys.path.insert(0, str(REPO))
    from mochi.brain.causal import MochiCausalBrain
    from mochi.checkpoints import resolve_checkpoint
    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    brain.load_bridge_checkpoint(resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False,
                                                    repo_root=REPO))
    assert (getattr(brain, "checkpoint_identity", None) or {}).get("sha256") == CHECKPOINT
    return (brain.target_query_proj.weight.detach().clone(),
            brain.target_query_proj.bias.detach().clone(),
            brain.target_entity_proj.weight.detach().clone())


def memory_tensors(record):
    memories = record["memories"][:MAX_MEM]
    count = len(memories)
    vectors = torch.zeros(MAX_MEM, 24)
    verbs = ["wait"] * MAX_MEM
    rewards = torch.zeros(MAX_MEM)
    status = torch.zeros(MAX_MEM)
    valid = torch.zeros(MAX_MEM, dtype=torch.bool)
    for index, entry in enumerate(memories):
        vectors[index] = entry["vector"].float()
        verbs[index] = entry["verb"]
        rewards[index] = float(entry["reward"])
        status_text = entry["status"]
        status[index] = 1.0 if status_text == "success" else (-1.0 if status_text.startswith("rejected") else 0.0)
        valid[index] = True
    return vectors, verbs, rewards, status, valid


def appearance_matches(record):
    """[8, M] exact observable appearance match, from the encoder's cue and the memory vector."""
    ent_cue = record["ent_features"][:, :8]
    matches = torch.zeros(8, MAX_MEM, dtype=torch.bool)
    for index, entry in enumerate(record["memories"][:MAX_MEM]):
        cue = entry["cue"]
        for slot in range(8):
            if ent_cue[slot, :4].argmax().item() == cue[0] and ent_cue[slot, 4:8].argmax().item() == cue[1]:
                if bool(record["entity_mask"][slot]):
                    matches[slot, index] = True
    return matches


def slot_labels(record, evidence, candidate_verb):
    """Labels per slot for one candidate action.

    +1  appearance matches an outcome memory recorded with the *same* action
    -1  appearance matches a rejection recorded with the same action (status evidence only)
     0  no match, or a match recorded with a *different* action (the action-congruence condition)
    """
    matches = appearance_matches(record)
    vectors, verbs, rewards, status, valid = memory_tensors(record)
    labels = torch.zeros(8)
    excluded = torch.zeros(8, dtype=torch.bool)
    memory_verbs = list(verbs)
    for slot in range(8):
        matched = [index for index in range(MAX_MEM)
                   if bool(matches[slot, index]) and bool(valid[index])]
        if not matched:
            continue
        signs = []
        for index in matched:
            if evidence == "reward":
                signs.append(1 if float(rewards[index]) > 0 else 0)
            else:
                signs.append(int(status[index].item()))
        if 1 in signs and -1 in signs:
            excluded[slot] = True           # conflicting evidence: abstain population
            continue
        congruent = [index for index in matched if memory_verbs[index] == candidate_verb]
        if not congruent:
            continue                        # matched appearance, wrong action: neutral
        congruent_signs = [signs[matched.index(index)] for index in congruent]
        if 1 in congruent_signs:
            labels[slot] = 1.0
        elif -1 in congruent_signs:
            labels[slot] = -1.0
    return labels, excluded


def candidate_verbs_for(record):
    """The remembered verbs present in this row, plus one deliberately mismatched verb."""
    verbs = {entry["verb"] for entry in record["memories"][:MAX_MEM] if entry["verb"] in VERB_NAMES}
    actions = set(verbs)
    for verb in verbs:
        if verb in OPPOSITE:
            actions.add(OPPOSITE[verb])
    return sorted(actions)


def build_examples(records, seeds, evidence):
    examples = []
    for record in records:
        if record["seed"] not in seeds:
            continue
        vectors, verbs, rewards, status, valid = memory_tensors(record)
        for candidate in candidate_verbs_for(record):
            labels, excluded = slot_labels(record, evidence, candidate)
            examples.append({
                "seed": record["seed"],
                "query": record["query_state"].float(),
                "entity_states": record["entity_states"].float(),
                "ent_features": record["ent_features"].float(),
                "entity_mask": record["entity_mask"].bool(),
                "memories": vectors, "mem_verbs": one_hot_verbs(verbs),
                "mem_rewards": rewards, "mem_status": status, "mem_valid": valid,
                "candidate_verb": one_hot_verbs([candidate])[0],
                "labels": labels, "excluded": excluded,
            })
    return examples


def stack(examples):
    keys = ("query", "entity_states", "ent_features", "entity_mask", "memories", "mem_verbs",
            "mem_rewards", "mem_status", "mem_valid", "candidate_verb", "labels", "excluded")
    return {key: torch.stack([example[key] for example in examples]) for key in keys}


def module_scores(module, batch, projections):
    """Total decision score and the module's own bounded contribution."""
    query_weight, query_bias, entity_weight = projections
    base = base_scores(batch["query"], batch["entity_states"], query_weight, query_bias, entity_weight)
    out = module(batch["memories"], batch["mem_verbs"], batch["mem_rewards"], batch["mem_status"],
                 batch["candidate_verb"], batch["ent_features"], batch["entity_mask"],
                 batch["mem_valid"])
    return base + out["binding"], out["binding"]


def query_scores(module, batch, projections):
    import math
    from torch.nn import functional as F
    query_weight, query_bias, entity_weight = projections
    q = module(batch["query"])
    k = F.linear(batch["entity_states"], entity_weight)
    return torch.sum(q.unsqueeze(1) * k, dim=-1) / math.sqrt(512)


def gradient_examples(examples):
    """How many examples actually carry a ranking pair (i.e. can teach anything)."""
    count = 0
    for example in examples:
        labels = example["labels"]
        high = any(labels == 1.0) or any(labels == -1.0)
        has_neutral = any((labels == 0.0) & (~example["excluded"]) & example["entity_mask"])
        if high and has_neutral:
            count += 1
    return count


def train_one(kind, examples_train, examples_val, projections, steps, init_seed, evidence,
              penalty=0.05):
    if kind == "A":
        query_weight, query_bias, _ = projections
        module = LowRankQuery(query_weight, query_bias, rank=8, init_seed=init_seed)
        params = [module.U, module.V]
    else:
        module = BoundedBindingModule(rank=64, use_memory=(kind != "C"), evidence=evidence,
                                      init_seed=init_seed)
        params = list(module.parameters())
    optimiser = torch.optim.Adam(params, lr=3e-3, weight_decay=0.0)
    batch_size, history = 64, []
    generator = torch.Generator().manual_seed(init_seed)
    order = torch.randperm(len(examples_train), generator=generator).tolist()
    for step in range(steps):
        start = (step * batch_size) % len(order)
        chunk = [examples_train[order[(start + offset) % len(order)]]
                 for offset in range(batch_size)]
        batch = stack(chunk)
        if kind == "A":
            scores, binding = query_scores(module, batch, projections), None
        else:
            scores, binding = module_scores(module, batch, projections)
        loss = pairwise_margin_loss(scores, batch["labels"], batch["entity_mask"], batch["excluded"])
        if binding is not None and penalty:
            # A2: discourage saturation inside the cap. Architecture A's delta is unbounded by
            # construction and is not regularised.
            loss = loss + penalty * (binding ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimiser.step()
        if step % 200 == 0 or step == steps - 1:
            with torch.no_grad():
                val_batch = stack(examples_val) if len(examples_val) <= 512 else None
                val_loss = None
                if val_batch is not None:
                    if kind == "A":
                        val_scores = query_scores(module, val_batch, projections)
                    else:
                        val_scores = module_scores(module, val_batch, projections)[0]
                    val_loss = float(pairwise_margin_loss(val_scores, val_batch["labels"],
                                                          val_batch["entity_mask"],
                                                          val_batch["excluded"]))
            history.append({"step": step, "train_loss": round(float(loss.detach()), 5),
                            "val_loss": None if val_loss is None else round(val_loss, 5)})
    return module, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--penalty", type=float, default=0.05)
    parser.add_argument("--suffix", default="regularised")
    args = parser.parse_args()

    records = torch.load(ARTIFACT_DIR / "cache" / "records.pt", weights_only=False)
    manifest = json.loads((ARTIFACT_DIR / "cache-manifest.json").read_text())
    projections = frozen_projections()

    log = {"steps": args.steps, "penalty": args.penalty, "suffix": args.suffix,
           "checkpoint": manifest["checkpoint"],
           "cache_sha256_records": manifest["cache_sha256_records"],
           "splits": SPLITS, "runs": {}}
    checkpoints = {}
    for evidence in ("reward", "status"):
        train_examples = build_examples(records, SPLITS["train"], evidence)
        val_examples = build_examples(records, SPLITS["val"], evidence)
        log.setdefault("data", {})[evidence] = {
            "train_examples": len(train_examples), "val_examples": len(val_examples),
            "train_examples_with_gradient": gradient_examples(train_examples),
            "val_examples_with_gradient": gradient_examples(val_examples),
            "train_positive_slots": sum(int((example["labels"] == 1.0).sum())
                                       for example in train_examples),
            "train_negative_slots": sum(int((example["labels"] == -1.0).sum())
                                       for example in train_examples),
            "train_excluded_slots": sum(int(example["excluded"].sum()) for example in train_examples),
        }
        print("data", evidence, json.dumps(log["data"][evidence]))
        for kind in ("B", "C", "A"):
            for init_seed in args.seeds:
                module, history = train_one(kind, train_examples, val_examples, projections,
                                            args.steps, init_seed, evidence, args.penalty)
                key = f"{evidence}-{kind}-s{init_seed}"
                log["runs"][key] = {
                    "kind": kind, "evidence": evidence, "init_seed": init_seed,
                    "parameter_count": int(sum(p.numel() for p in module.parameters())),
                    "history": history,
                    "final_train_loss": history[-1]["train_loss"],
                    "final_val_loss": history[-1]["val_loss"],
                }
                checkpoints[key] = {name: value.detach().clone()
                                    for name, value in module.state_dict().items()}
                print(f"{key}: params={log['runs'][key]['parameter_count']} "
                      f"train={history[-1]['train_loss']} val={history[-1]['val_loss']}")

    out_dir = ARTIFACT_DIR / "checkpoints"
    out_dir.mkdir(exist_ok=True)
    torch.save(checkpoints, out_dir / f"modules-{args.suffix}.pt")
    (ARTIFACT_DIR / f"train-log-{args.suffix}.json").write_text(
        json.dumps(log, indent=1, sort_keys=True) + "\n")
    print("wrote", out_dir / f"modules-{args.suffix}.pt")


if __name__ == "__main__":
    main()
