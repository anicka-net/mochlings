#!/usr/bin/env python3
"""Re-run MVP-0.7a/0.7b evaluations under the fixed metric semantics.

Loads the existing trained bridge checkpoints (no retraining) and recomputes:
- MVP-0.7b: offline holdouts, 10-seed closed-loop comparison, acceptance trace.
- MVP-0.7a: offline holdouts (incl. random controls), 10-seed closed-loop.

Existing result JSONs are overwritten with provenance-stamped versions.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from transformers import GPT2Config

from mochi.brain.causal import MochiCausalBrain, load_historical_bridge_checkpoint
from mochi.experiments.learned_mochling_acceptance import (
    run_closed_loop_evaluations,
    run_holdout_evaluations,
)
from mochi.experiments.mvp07b_pipeline import (
    evaluate_closed_loop_comparison,
    evaluate_offline_holdouts,
    run_canonical_acceptance_trace,
)
from mochi.grounding.baselines import SimpleMLPController
from mochi.grounding.dataset import ProceduralDatasetGenerator

CKPT = Path("checkpoints/grounding")

# Modules the current bridge defines; historical checkpoints may lack newer ones.
BRIDGE_MODULES = (
    "body_projector", "entity_projector", "caretaker_projector", "working_projector",
    "memory_projector", "verb_head", "target_query_proj", "target_entity_proj",
)


def load_suite() -> dict:
    data = Path("data/grounding")
    return {
        "val": ProceduralDatasetGenerator.load_jsonl(data / "val.jsonl"),
        "test": ProceduralDatasetGenerator.load_jsonl(data / "test.jsonl"),
        "compositional_test": ProceduralDatasetGenerator.load_jsonl(data / "compositional_test.jsonl"),
        "counterfactual_test": ProceduralDatasetGenerator.load_jsonl(data / "counterfactual_test.jsonl"),
    }


def main() -> None:
    only = os.environ.get("RERUN_ONLY", "all")
    t0 = time.time()
    suite = load_suite()
    print(f"Suite sizes: { {k: len(v) for k, v in suite.items()} }", flush=True)

    if only in ("all", "07b"):
        rerun_07b(suite)
    if only in ("all", "07a"):
        rerun_07a(suite)
    print(f"\nALL RE-RUNS COMPLETE in {time.time() - t0:.1f}s", flush=True)


def rerun_07b(suite) -> None:
    print("\n=== Loading MVP-0.7b models ===", flush=True)
    childes = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu")
    childes.load_bridge_checkpoint(CKPT / "childes_mvp07b_bridge.pt")

    baseline = MochiCausalBrain("qyxu1994/instanton-baseline", device="cpu")
    load_historical_bridge_checkpoint(baseline, CKPT / "baseline_mvp07b_bridge.pt")

    mlp = SimpleMLPController(device="cpu")
    mlp.load_legacy_checkpoint(CKPT / "simple_mlp_mvp07b.pt")

    models = {"childes": childes, "baseline": baseline, "simple_mlp": mlp}

    print("\n=== MVP-0.7b offline holdouts (recompute) ===", flush=True)
    evaluate_offline_holdouts(models, suite, force_recompute=True)

    print("\n=== MVP-0.7b closed-loop comparison (recompute) ===", flush=True)
    evaluate_closed_loop_comparison(models, force_recompute=True)

    print("\n=== MVP-0.7b acceptance trace (recompute) ===", flush=True)
    report = run_canonical_acceptance_trace(childes)
    print(f"Gate: {'PASSED' if report['gate_passed'] else 'FAILED'}", flush=True)
    print(f"Criteria: {report['criteria']}", flush=True)


def rerun_07a(suite) -> None:
    print("\n=== Loading MVP-0.7a models ===", flush=True)
    a_childes = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu")
    load_historical_bridge_checkpoint(a_childes, CKPT / "childes_mvp07a_bridge.pt")

    a_baseline = MochiCausalBrain("qyxu1994/instanton-baseline", device="cpu")
    load_historical_bridge_checkpoint(a_baseline, CKPT / "baseline_mvp07a_bridge.pt")

    a_mlp = SimpleMLPController(device="cpu")
    a_mlp.load_legacy_checkpoint(CKPT / "simple_mlp_mvp07a.pt")

    rand_config = GPT2Config(vocab_size=50257, n_positions=512, n_embd=512, n_layer=6, n_head=8)
    random_controls = []
    for s in (42, 123, 456):
        r_path = CKPT / f"random_control_seed{s}_bridge.pt"
        if not r_path.exists():
            print(f"SKIP missing random control {r_path}", flush=True)
            continue
        rand_brain = MochiCausalBrain(config=rand_config, device="cpu", seed=s)
        load_historical_bridge_checkpoint(rand_brain, r_path)
        random_controls.append((s, rand_brain))

    a_models = {
        "childes": a_childes,
        "baseline": a_baseline,
        "simple_mlp": a_mlp,
        "random_controls": random_controls,
    }

    print("\n=== MVP-0.7a holdout evaluations (recompute) ===", flush=True)
    run_holdout_evaluations(a_models, suite, force_recompute=True)

    print("\n=== MVP-0.7a closed-loop evaluations (recompute) ===", flush=True)
    run_closed_loop_evaluations(a_models, force_recompute=True)


if __name__ == "__main__":
    main()
