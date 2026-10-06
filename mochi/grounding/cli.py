"""CLI commands for Project Mochi sensorimotor grounding."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch

from mochi.brain.causal import MochiCausalBrain
from mochi.brain.heuristic import HeuristicBrain
from mochi.grounding.baselines import SimpleMLPController
from mochi.grounding.closed_loop import ClosedLoopEvaluator
from mochi.grounding.dataset import (
    GroundingSample,
    ProceduralDatasetGenerator,
    compute_dataset_statistics,
)
from mochi.grounding.evaluation import GroundingEvaluator
from mochi.grounding.trainer import SensorimotorTrainer


def dataset_main() -> None:
    parser = argparse.ArgumentParser(description="Generate procedural grounding dataset suite")
    parser.add_argument("--output-dir", type=str, default="data/grounding", help="Output directory")
    parser.add_argument("--num-train", type=int, default=600, help="Number of training samples")
    parser.add_argument("--num-eval", type=int, default=150, help="Number of eval samples per split")
    args = parser.parse_args()

    # Split seeds are fixed (10001..50001) so the benchmark suite is a canonical,
    # comparable dataset across regenerations.
    generator = ProceduralDatasetGenerator(seed=42)
    paths = generator.generate_benchmark_suite(
        output_dir=args.output_dir,
        num_train=args.num_train,
        num_eval=args.num_eval,
    )

    print(f"Successfully generated grounding benchmark suite in {args.output_dir}:")
    for name, p in paths.items():
        data = generator.load_jsonl(p)
        stats = compute_dataset_statistics(data)
        print(f"  - {name}: {len(data)} samples (verbs: {list(stats['verb_distribution'].keys())})")


def inspect_dataset_main() -> None:
    parser = argparse.ArgumentParser(description="Inspect dataset statistics")
    parser.add_argument("data_path", type=str, help="Path to .jsonl dataset file")
    args = parser.parse_args()

    data = ProceduralDatasetGenerator.load_jsonl(args.data_path)
    stats = compute_dataset_statistics(data)
    print(json.dumps(stats, indent=2))


def train_main() -> None:
    parser = argparse.ArgumentParser(description="Train sensorimotor interface on frozen ancestor")
    parser.add_argument("--ancestor", type=str, default="qyxu1994/instanton-childes-heavy", help="Pretrained model checkpoint")
    parser.add_argument("--data-dir", type=str, default="data/grounding", help="Directory with train.jsonl and val.jsonl")
    parser.add_argument("--output-dir", type=str, default="checkpoints/grounding", help="Directory to save bridge weights")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Training seed")
    parser.add_argument("--mlp-baseline", action="store_true", help="Train SimpleMLPController instead")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train_samples = ProceduralDatasetGenerator.load_jsonl(data_dir / "train.jsonl")
    val_samples = ProceduralDatasetGenerator.load_jsonl(data_dir / "val.jsonl")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mlp_baseline:
        print(f"--- Training SimpleMLPController Baseline ({len(train_samples)} train, {len(val_samples)} val) ---")
        mlp = SimpleMLPController(device="cpu", seed=args.seed)
        print(f"Trainable parameters: {mlp.parameter_count():,}")
        history = mlp.train_epochs(
            train_samples=train_samples,
            val_samples=val_samples,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        ckpt_path = out_dir / "simple_mlp_bridge.pt"
        mlp.save_checkpoint(ckpt_path)
        print(f"Saved MLP checkpoint to {ckpt_path}")
    else:
        print(f"--- Loading Frozen Ancestor '{args.ancestor}' ---")
        brain = MochiCausalBrain(model_name_or_path=args.ancestor, device="cpu", seed=args.seed)
        trainer = SensorimotorTrainer(brain=brain, lr=args.lr)

        print(f"Ancestral model total parameters: {trainer.total_parameter_count():,} (ALL FROZEN)")
        print(f"Trainable sensorimotor bridge parameters: {trainer.trainable_parameter_count():,}")

        print(f"--- Training Bridge ({args.epochs} epochs, batch size {args.batch_size}) ---")
        history = trainer.train_epochs(
            train_samples=train_samples,
            val_samples=val_samples,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )

        # Confirm frozen weights unchanged
        trainer.verify_backbone_unchanged()
        print("CONFIRMED: Ancestral backbone weights remained 100% bit-identical.")

        ckpt_name = args.ancestor.replace('/', '_') + "_bridge.pt"
        ckpt_path = out_dir / ckpt_name
        trainer.save_bridge_checkpoint(ckpt_path, extra_meta={"training_history": history})
        print(f"Saved bridge checkpoint to {ckpt_path}")

    for h in history:
        print(f"  Epoch {h['epoch']}: Train Loss = {h['train_loss']}, Train Acc = {h['train_action_acc']}, Val Acc = {h.get('val_action_acc', 'N/A')}")


def eval_main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained sensorimotor checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to bridge .pt file")
    parser.add_argument("--ancestor", type=str, default="qyxu1994/instanton-childes-heavy", help="Ancestral model name")
    parser.add_argument("--data-dir", type=str, default="data/grounding", help="Data directory")
    parser.add_argument("--mlp", action="store_true", help="Checkpoint is SimpleMLPController")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    suite = {
        "val": ProceduralDatasetGenerator.load_jsonl(data_dir / "val.jsonl"),
        "test": ProceduralDatasetGenerator.load_jsonl(data_dir / "test.jsonl"),
        "compositional_test": ProceduralDatasetGenerator.load_jsonl(data_dir / "compositional_test.jsonl"),
        "counterfactual_test": ProceduralDatasetGenerator.load_jsonl(data_dir / "counterfactual_test.jsonl"),
    }

    evaluator = GroundingEvaluator(device="cpu")

    if args.mlp:
        controller = SimpleMLPController(device="cpu")
        controller.load_checkpoint(args.checkpoint)
        name = "SimpleMLPController"
    else:
        brain = MochiCausalBrain(model_name_or_path=args.ancestor, device="cpu")
        trainer = SensorimotorTrainer(brain=brain)
        trainer.load_bridge_checkpoint(args.checkpoint)
        controller = brain
        name = f"MochiCausalBrain({args.ancestor})"

    report = evaluator.run_comprehensive_evaluation(controller, suite, model_name=name)
    print(json.dumps(report, indent=2))


def compare_main() -> None:
    parser = argparse.ArgumentParser(description="Compare childes-heavy, baseline ancestor, and MLP baseline")
    parser.add_argument("--data-dir", type=str, default="data/grounding", help="Grounding dataset directory")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not (data_dir / "train.jsonl").exists():
        print(f"Dataset not found in {data_dir}. Generating fresh benchmark dataset...")
        gen = ProceduralDatasetGenerator(seed=42)
        gen.generate_benchmark_suite(data_dir, num_train=600, num_eval=150)

    train_samples = ProceduralDatasetGenerator.load_jsonl(data_dir / "train.jsonl")
    val_samples = ProceduralDatasetGenerator.load_jsonl(data_dir / "val.jsonl")
    test_samples = ProceduralDatasetGenerator.load_jsonl(data_dir / "test.jsonl")
    comp_samples = ProceduralDatasetGenerator.load_jsonl(data_dir / "compositional_test.jsonl")
    cf_samples = ProceduralDatasetGenerator.load_jsonl(data_dir / "counterfactual_test.jsonl")

    suite = {
        "val": val_samples,
        "test": test_samples,
        "compositional_test": comp_samples,
        "counterfactual_test": cf_samples,
    }
    evaluator = GroundingEvaluator(device="cpu")

    models_to_test = [
        ("qyxu1994/instanton-childes-heavy", False, "MochiCausalBrain (childes-heavy)"),
        ("qyxu1994/instanton-baseline", False, "MochiCausalBrain (baseline)"),
        ("mlp", True, "SimpleMLPController (shallow baseline)"),
    ]

    results = {}
    for model_id, is_mlp, display_name in models_to_test:
        print("\n" + "=" * 65)
        print(f"Evaluating {display_name}...")
        print("=" * 65)

        if is_mlp:
            controller = SimpleMLPController(device="cpu", seed=42)
            controller.train_epochs(
                train_samples, val_samples=val_samples, epochs=args.epochs, batch_size=args.batch_size
            )
            report = evaluator.run_comprehensive_evaluation(controller, suite, model_name=display_name)
        else:
            brain = MochiCausalBrain(model_name_or_path=model_id, device="cpu", seed=42)
            trainer = SensorimotorTrainer(brain=brain)
            trainer.train_epochs(
                train_samples, val_samples=val_samples, epochs=args.epochs, batch_size=args.batch_size
            )
            trainer.verify_backbone_unchanged()
            report = evaluator.run_comprehensive_evaluation(brain, suite, model_name=display_name)

        results[display_name] = report

    print("\n" + "=" * 19 + " SUMMARY COMPARISON " + "=" * 19)
    print(f"{'Model':<35} | {'Test Acc':<9} | {'Comp Acc':<9} | {'Mem Delta':<9} | {'CF Shift':<9}")
    print("-" * 78)
    for name, r in results.items():
        t_acc = r["splits"]["test"]["action_acc"]
        c_acc = r["splits"]["compositional_test"]["action_acc"]
        m_delta = r["memory_sensitivity"]["delta_ablation"]
        cf_shift = r["memory_sensitivity"]["counterfactual_shift_rate"]
        print(f"{name:<35} | {t_acc:<9.3f} | {c_acc:<9.3f} | {m_delta:<9.3f} | {cf_shift:<9.3f}")

    summary_path = Path("benchmark_grounding_comparison.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full comparative results to {summary_path}")


def closed_loop_main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop simulation benchmark")
    parser.add_argument("--checkpoint", type=str, default="", help="Trained checkpoint to evaluate")
    parser.add_argument("--ancestor", type=str, default="qyxu1994/instanton-childes-heavy", help="Ancestor model")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes")
    parser.add_argument("--steps", type=int, default=50, help="Steps per episode")
    parser.add_argument("--mlp", action="store_true", help="Evaluate SimpleMLPController")
    args = parser.parse_args()

    evaluator = ClosedLoopEvaluator(episodes=args.episodes, max_steps_per_episode=args.steps)

    if args.mlp:
        controller = SimpleMLPController(device="cpu")
        if args.checkpoint:
            controller.load_checkpoint(args.checkpoint)
        name = "SimpleMLPController"
    elif args.checkpoint:
        brain = MochiCausalBrain(model_name_or_path=args.ancestor, device="cpu")
        trainer = SensorimotorTrainer(brain=brain)
        trainer.load_bridge_checkpoint(args.checkpoint)
        controller = brain
        name = f"MochiCausalBrain({args.ancestor})"
    else:
        # Untrained / random bridge
        brain = MochiCausalBrain(model_name_or_path=args.ancestor, device="cpu")
        controller = brain
        name = f"Untrained MochiCausalBrain({args.ancestor})"

    metrics = evaluator.evaluate_controller(controller, controller_name=name)
    print(json.dumps(metrics, indent=2))
