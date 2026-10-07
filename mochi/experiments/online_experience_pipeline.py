"""MVP-0.7 Online Experience Pipeline: boundary generation, DAgger rollouts, retraining, and holdout evaluation."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import GPT2Config

from mochi.actions.schema import ActionVerb
from mochi.brain.causal import MochiCausalBrain, load_historical_bridge_checkpoint
from mochi.grounding.baselines import SimpleMLPController
from mochi.grounding.closed_loop import ClosedLoopEvaluator
from mochi.grounding.dataset import GroundingSample, ProceduralDatasetGenerator
from mochi.grounding.evaluation import GroundingEvaluator
from mochi.grounding.rollout import BoundaryStateGenerator, RolloutCollector
from mochi.grounding.teacher import InformationLimitedTeacherBrain
from mochi.grounding.trainer import SensorimotorTrainer


def set_seed(seed: int = 42) -> None:
    """Seed all random sources for a reproducible pipeline execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_mvp_07_pipeline(
    data_dir: str | Path = "data/grounding",
    results_dir: str | Path = "research/results/mvp-0.7",
    checkpoints_dir: str | Path = "checkpoints/grounding",
    device: str = "cpu",
) -> Dict[str, Any]:
    """Execute the complete MVP-0.7 iterative online experience protocol."""
    data_path = Path(data_dir)
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(checkpoints_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)

    # Reproducible execution: every downstream construction and shuffle is
    # seeded from this point on.
    set_seed(42)

    # 1. Load untouched offline holdout splits
    print("Loading untouched holdout splits...")
    train_orig = ProceduralDatasetGenerator.load_jsonl(data_path / "train.jsonl")
    val_orig = ProceduralDatasetGenerator.load_jsonl(data_path / "val.jsonl")
    suite = {
        "val": val_orig,
        "test": ProceduralDatasetGenerator.load_jsonl(data_path / "test.jsonl"),
        "compositional_test": ProceduralDatasetGenerator.load_jsonl(data_path / "compositional_test.jsonl"),
        "counterfactual_test": ProceduralDatasetGenerator.load_jsonl(data_path / "counterfactual_test.jsonl"),
    }

    evaluator = GroundingEvaluator(device=device)
    closed_loop_eval = ClosedLoopEvaluator(episodes=5, max_steps_per_episode=50, base_seed=100)

    # =========================================================================
    # ROUND 0: Existing Checkpoints Evaluation
    # =========================================================================
    print("\n=== ROUND 0: Evaluating Existing Checkpoints ===")
    # Round-0 checkpoints are pre-caretaker/pre-working-state era artifacts;
    # they are loaded through the documented historical loader (see its
    # docstring for the positional-layout caveat) and serve only as rollout
    # policies for on-policy data collection.
    mlp_r0 = SimpleMLPController(device=device)
    mlp_r0.load_legacy_checkpoint(ckpt_path / "simple_mlp_bridge.pt")

    childes_r0 = MochiCausalBrain(model_name_or_path="qyxu1994/instanton-childes-heavy", device=device)
    load_historical_bridge_checkpoint(childes_r0, ckpt_path / "qyxu1994_instanton-childes-heavy_bridge.pt")

    baseline_r0 = MochiCausalBrain(model_name_or_path="qyxu1994/instanton-baseline", device=device)
    load_historical_bridge_checkpoint(baseline_r0, ckpt_path / "qyxu1994_instanton-baseline_bridge.pt")

    r0_closed_loop = {
        "mlp": closed_loop_eval.evaluate_controller(mlp_r0, "SimpleMLP_R0", attach_memory_bank=True),
        "childes": closed_loop_eval.evaluate_controller(childes_r0, "Childes_R0", attach_memory_bank=True),
        "baseline": closed_loop_eval.evaluate_controller(baseline_r0, "Baseline_R0", attach_memory_bank=True),
    }

    # =========================================================================
    # ROUND 1: Boundary State Generation + Initial Policy Rollouts
    # =========================================================================
    print("\n=== ROUND 1: Generating Boundary States & Policy Rollouts ===")
    boundary_gen = BoundaryStateGenerator(seed=1042)
    boundary_samples = boundary_gen.generate_boundary_samples(num_samples=120)
    print(f"Generated {len(boundary_samples)} boundary samples (zero distance & collision boundaries).")

    collector = RolloutCollector(base_seed=500)
    mlp_rollout_r1, mlp_r1_stats = collector.collect_rollout_states(mlp_r0, episodes=4, max_steps=40)
    childes_rollout_r1, childes_r1_stats = collector.collect_rollout_states(childes_r0, episodes=4, max_steps=40)

    print(f"MLP Rollout R1: {mlp_r1_stats}")
    print(f"Childes Rollout R1: {childes_r1_stats}")

    # Combine into Round 1 training set
    train_r1: List[GroundingSample] = list(train_orig) + boundary_samples + mlp_rollout_r1 + childes_rollout_r1
    random.Random(42).shuffle(train_r1)
    print(f"Total Round 1 Training Set Size: {len(train_r1)} samples (original {len(train_orig)} + boundary {len(boundary_samples)} + rollout {len(mlp_rollout_r1)+len(childes_rollout_r1)})")

    # Retrain controllers on Round 1 dataset from clean initialization
    print("\nTraining SimpleMLPController (Round 1)...")
    mlp_r1 = SimpleMLPController(device=device, seed=42)
    mlp_r1.train_epochs(train_r1, val_samples=val_orig, epochs=5, batch_size=16, shuffle_seed=42)
    mlp_r1.save_checkpoint(ckpt_path / "simple_mlp_round1.pt")

    print("\nTraining MochiCausalBrain (childes-heavy, Round 1)...")
    childes_r1 = MochiCausalBrain(model_name_or_path="qyxu1994/instanton-childes-heavy", device=device, seed=42)
    trainer_childes_r1 = SensorimotorTrainer(childes_r1, lr=1e-3)
    trainer_childes_r1.train_epochs(train_r1, val_samples=val_orig, epochs=5, batch_size=16, shuffle_seed=42)
    childes_r1.save_weights(ckpt_path / "childes_round1.pt")

    print("\nTraining MochiCausalBrain (baseline, Round 1)...")
    baseline_r1 = MochiCausalBrain(model_name_or_path="qyxu1994/instanton-baseline", device=device, seed=42)
    trainer_baseline_r1 = SensorimotorTrainer(baseline_r1, lr=1e-3)
    trainer_baseline_r1.train_epochs(train_r1, val_samples=val_orig, epochs=5, batch_size=16, shuffle_seed=42)
    baseline_r1.save_weights(ckpt_path / "baseline_round1.pt")

    # =========================================================================
    # ROUND 2: Second Rollout Collection & Final Aggregation
    # =========================================================================
    print("\n=== ROUND 2: Second Rollout Collection with Refined Policies ===")
    collector_r2 = RolloutCollector(base_seed=600)
    mlp_rollout_r2, mlp_r2_stats = collector_r2.collect_rollout_states(mlp_r1, episodes=4, max_steps=40)
    childes_rollout_r2, childes_r2_stats = collector_r2.collect_rollout_states(childes_r1, episodes=4, max_steps=40)

    print(f"MLP Rollout R2: {mlp_r2_stats}")
    print(f"Childes Rollout R2: {childes_r2_stats}")

    train_r2: List[GroundingSample] = list(train_r1) + mlp_rollout_r2 + childes_rollout_r2
    random.Random(84).shuffle(train_r2)
    print(f"Total Round 2 Final Training Set Size: {len(train_r2)} samples")

    print("\nRetraining SimpleMLPController (Round 2)...")
    mlp_final = SimpleMLPController(device=device, seed=42)
    mlp_final.train_epochs(train_r2, val_samples=val_orig, epochs=5, batch_size=16, shuffle_seed=42)
    mlp_final.save_checkpoint(ckpt_path / "simple_mlp_online_final.pt")

    print("\nRetraining MochiCausalBrain (childes-heavy, Round 2)...")
    childes_final = MochiCausalBrain(model_name_or_path="qyxu1994/instanton-childes-heavy", device=device, seed=42)
    trainer_childes_f = SensorimotorTrainer(childes_final, lr=1e-3)
    trainer_childes_f.train_epochs(train_r2, val_samples=val_orig, epochs=5, batch_size=16, shuffle_seed=42)
    childes_final.save_weights(ckpt_path / "childes_online_final.pt")

    print("\nRetraining MochiCausalBrain (baseline, Round 2)...")
    baseline_final = MochiCausalBrain(model_name_or_path="qyxu1994/instanton-baseline", device=device, seed=42)
    trainer_baseline_f = SensorimotorTrainer(baseline_final, lr=1e-3)
    trainer_baseline_f.train_epochs(train_r2, val_samples=val_orig, epochs=5, batch_size=16, shuffle_seed=42)
    baseline_final.save_weights(ckpt_path / "baseline_online_final.pt")

    # Train Random Frozen Transformer Control on the SAME final dataset as the
    # other finals, removing the training-set confound. Remaining differences
    # vs. the pretrained finals (bridge init seed 123 vs. 42, ancestor
    # vocabulary, one run per condition) mean any gap is an observed
    # single-run comparison, not an identified causal effect of the random
    # backbone.
    print("\nTraining Random Frozen Transformer Control (Round 2, final dataset)...")
    rand_config = GPT2Config(vocab_size=50257, n_positions=512, n_embd=512, n_layer=6, n_head=8)
    random_brain = MochiCausalBrain(config=rand_config, device=device, seed=123)
    trainer_random = SensorimotorTrainer(random_brain, lr=1e-3)
    trainer_random.train_epochs(train_r2, val_samples=val_orig, epochs=5, batch_size=16, shuffle_seed=42)
    random_brain.save_weights(ckpt_path / "random_transformer_control.pt")

    # =========================================================================
    # COMPREHENSIVE EVALUATION ON UNTOUCHED HOLDOUTS & CLOSED LOOP
    # =========================================================================
    print("\n=== Comprehensive Evaluation on Untouched Holdouts ===")
    models = {
        "mlp_final": (mlp_final, "SimpleMLPController (Online)"),
        "childes_final": (childes_final, "MochiCausalBrain (childes-heavy, Online)"),
        "baseline_final": (baseline_final, "MochiCausalBrain (baseline, Online)"),
        "random_control": (random_brain, "MochiCausalBrain (random-frozen-control)"),
    }

    holdout_reports = {}
    for key, (mod, name) in models.items():
        print(f"Evaluating holdouts for {name}...")
        report = evaluator.run_comprehensive_evaluation(mod, suite, model_name=name)
        holdout_reports[key] = report
        with open(res_path / f"{key}_metrics.json", "w") as f:
            json.dump(report, f, indent=2)

    print("\n=== Evaluating Closed-Loop Performance (5 ep x 50 steps) ===")
    closed_loop_reports = {}
    for key, (mod, name) in models.items():
        print(f"Evaluating closed-loop for {name}...")
        cl_rep = closed_loop_eval.evaluate_controller(mod, name, attach_memory_bank=True)
        closed_loop_reports[key] = cl_rep

    # Also evaluate teacher closed loop for comparison
    teacher_brain = InformationLimitedTeacherBrain()
    teacher_cl = closed_loop_eval.evaluate_controller(teacher_brain, "InformationLimitedTeacherBrain", attach_memory_bank=True)
    closed_loop_reports["teacher"] = teacher_cl

    with open(res_path / "closed_loop_comparison.json", "w") as f:
        json.dump(closed_loop_reports, f, indent=2)

    # Compile Summary
    summary = {
        "round0_closed_loop": r0_closed_loop,
        "round1_stats": {
            "boundary_samples": len(boundary_samples),
            "mlp_rollout": mlp_r1_stats,
            "childes_rollout": childes_r1_stats,
            "train_r1_total": len(train_r1),
        },
        "round2_stats": {
            "mlp_rollout": mlp_r2_stats,
            "childes_rollout": childes_r2_stats,
            "train_r2_total": len(train_r2),
        },
        "final_holdout_comparison": {
            k: {
                "test_action_acc": v["splits"]["test"]["action_acc"],
                "test_verb_acc": v["splits"]["test"]["verb_acc"],
                "test_target_acc": v["splits"]["test"]["target_acc"],
                "comp_action_acc": v["splits"]["compositional_test"]["action_acc"],
                "counterfactual_action_acc": v["splits"]["counterfactual_test"]["action_acc"],
                "delta_ablation": v["memory_sensitivity"]["delta_ablation"],
                "multi_entity_target_acc": v["pointer_evaluation"]["multi_entity_target_acc"],
            }
            for k, v in holdout_reports.items()
        },
        "final_closed_loop_comparison": closed_loop_reports,
    }

    with open(res_path / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nMVP-0.7 PIPELINE COMPLETE!")
    return summary


if __name__ == "__main__":
    run_mvp_07_pipeline()
