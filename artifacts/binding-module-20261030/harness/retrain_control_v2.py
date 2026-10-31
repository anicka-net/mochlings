"""Retrain control C only, after the PR #37 review correction (2026-10-31).

Why a separate script rather than re-running `train_module.py`:

  * The correction changed control C's implementation and *nothing else*. B's forward pass, A's
    construction, the data, the splits, the labels, the loss, the optimiser and the 1,200-step budget
    are untouched. Re-training B would replace a valid result with a new sample and make the
    comparison against the original run impossible.
  * So B's and A's weights are copied byte-for-byte from the original checkpoint file, and only C is
    trained. The provenance section records the original file's sha256 and a per-key tensor hash so
    that "B was reused, not retrained" is checkable rather than asserted.

Identical preregistered settings are used: 1,200 steps, Adam 3e-3, batch 64, clip 1.0, init seeds
0/1/2, and the same penalty the original run used for that suffix. No tuning, no seed replacement.

Usage: python retrain_control_v2.py [--suffix regularised] [--penalty 0.05] [--steps 1200]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))

from models_module import BoundedBindingModule  # noqa: E402
from train_module import (SPLITS, build_examples, frozen_projections, gradient_examples,  # noqa: E402
                          train_one)


def tensor_digests(state_dict) -> dict:
    """Per-key hash of every tensor, so reuse of B and A is auditable."""
    digests = {}
    for key in sorted(state_dict):
        value = state_dict[key]
        if isinstance(value, dict):
            nested = tensor_digests(value)
            digest = hashlib.sha256(json.dumps(nested, sort_keys=True).encode()).hexdigest()[:16]
        else:
            digest = hashlib.sha256(
                value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
        digests[key] = digest
    return digests


def parameter_count(module) -> int:
    return sum(int(tensor.numel()) for tensor in module.parameters())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--penalty", type=float, default=0.05)
    parser.add_argument("--suffix", default="regularised")
    args = parser.parse_args()

    records = torch.load(ARTIFACT_DIR / "cache" / "records.pt", weights_only=False)
    manifest = json.loads((ARTIFACT_DIR / "cache-manifest.json").read_text())
    projections = frozen_projections()

    source = ARTIFACT_DIR / "checkpoints" / f"modules-{args.suffix}.pt"
    source_bytes = source.read_bytes()
    original = torch.load(source, weights_only=False)

    log = {
        "purpose": "retrain control C after the 2026-10-31 review correction; reuse B and A verbatim",
        "steps": args.steps, "penalty": args.penalty, "suffix": args.suffix,
        "checkpoint": manifest["checkpoint"],
        "cache_sha256_records": manifest["cache_sha256_records"],
        "splits": SPLITS,
        "source_checkpoint": source.name,
        "source_checkpoint_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_tensor_digests": tensor_digests(original),
        "correction": "control C no longer receives mem_verbs, mem_rewards or mem_status, and does not "
                      "depend on n_mem or mem_valid",
        "runs": {},
    }

    new_checkpoints = {}
    for evidence in ("reward", "status"):
        train_examples = build_examples(records, SPLITS["train"], evidence)
        val_examples = build_examples(records, SPLITS["val"], evidence)
        log.setdefault("data", {})[evidence] = {
            "train_examples": len(train_examples),
            "train_examples_with_gradient": gradient_examples(train_examples),
        }
        for init_seed in args.seeds:
            key = f"{evidence}-C-s{init_seed}"
            module, history = train_one("C", train_examples, val_examples, projections, args.steps,
                                        init_seed, evidence, penalty=args.penalty)
            new_checkpoints[key] = module.state_dict()
            log["runs"][key] = {
                "parameters": parameter_count(module),
                "has_memory_parameters": [name for name in ("W_m", "W_ra", "w_R", "w_S")
                                          if hasattr(module, name)],
                "history_tail": history[-3:],
            }
            print(f"{key}: {parameter_count(module)} params, "
                  f"final train loss {history[-1]['train_loss']}, val {history[-1]['val_loss']}")

    reused = {}
    for key in sorted(original):
        if key.endswith("-C-s0") or key.endswith("-C-s1") or key.endswith("-C-s2"):
            continue
        new_checkpoints[key] = {name: tensor.clone() for name, tensor in original[key].items()}
        reused[key] = "copied from original checkpoint"
    log["reused_keys"] = reused
    log["retrained_keys"] = sorted(key for key in new_checkpoints if key not in reused)

    out = ARTIFACT_DIR / "checkpoints" / f"modules-v2-{args.suffix}.pt"
    torch.save(new_checkpoints, out)
    log["output_checkpoint"] = out.name
    log["output_checkpoint_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    log["output_tensor_digests"] = {key: tensor_digests(state)
                                    for key, state in new_checkpoints.items()}
    (ARTIFACT_DIR / f"train-log-v2-{args.suffix}.json").write_text(
        json.dumps(log, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out.name} and train-log-v2-{args.suffix}.json")


if __name__ == "__main__":
    main()
