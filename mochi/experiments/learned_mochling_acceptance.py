"""MVP-0.7a Learned-Mochling Acceptance Pipeline:
- Augmented dataset preparation (boundary states + rollouts)
- Fair training of Childes-heavy, Baseline, SimpleMLP, and 3-seed Random Frozen Transformer
- Untouched holdout evaluation across all splits
- 10-world-seed closed-loop evaluation tracking homeostatic success, exploratory competence, memory formation, reuse, and causal use
- Deterministic neural-controller cold-start acceptance experiment with explicit causal replay
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import GPT2Config

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.checkpoints import load_stamped_result, metrics_provenance_stamp, save_stamped_result
from mochi.core.entities import ColorType, ShapeType, create_food, create_obstacle
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.grounding.baselines import SimpleMLPController
from mochi.grounding.closed_loop import ClosedLoopEvaluator
from mochi.grounding.dataset import GroundingSample, ProceduralDatasetGenerator
from mochi.grounding.evaluation import GroundingEvaluator
from mochi.grounding.rollout import BoundaryStateGenerator, RolloutCollector
from mochi.grounding.teacher import InformationLimitedTeacherBrain
from mochi.grounding.trainer import SensorimotorTrainer
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import (
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
    build_retrieval_key,
)
from mochi.memory.experience import process_experience
from mochi.perception.observation import Observation
from mochi.sim.world import ToyWorld


def prepare_aggregated_dataset(
    data_dir: str | Path = "data/grounding",
    num_boundary: int = 320,
    seed: int = 1042,
    device: str = "cpu",
) -> Tuple[List[GroundingSample], List[GroundingSample], Dict[str, List[GroundingSample]]]:
    """Prepare balanced aggregated training dataset with boundary states and rollouts."""
    data_path = Path(data_dir)
    train_orig = ProceduralDatasetGenerator.load_jsonl(data_path / "train.jsonl")
    val_orig = ProceduralDatasetGenerator.load_jsonl(data_path / "val.jsonl")
    suite = {
        "val": val_orig,
        "test": ProceduralDatasetGenerator.load_jsonl(data_path / "test.jsonl"),
        "compositional_test": ProceduralDatasetGenerator.load_jsonl(data_path / "compositional_test.jsonl"),
        "counterfactual_test": ProceduralDatasetGenerator.load_jsonl(data_path / "counterfactual_test.jsonl"),
    }

    # Generate boundary states with the 14 boundary & contrast types
    bgen = BoundaryStateGenerator(seed=seed)
    boundary_samples = bgen.generate_boundary_samples(num_samples=num_boundary)

    # Collect rollouts from existing baseline controllers
    mlp_r0 = SimpleMLPController(device=device)
    mlp_r0.load_checkpoint("checkpoints/grounding/simple_mlp_bridge.pt")

    childes_r0 = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device=device)
    childes_r0.load_bridge_checkpoint("checkpoints/grounding/qyxu1994_instanton-childes-heavy_bridge.pt")

    collector1 = RolloutCollector(base_seed=500)
    mlp_r1, _ = collector1.collect_rollout_states(mlp_r0, episodes=4, max_steps=40)
    ch_r1, _ = collector1.collect_rollout_states(childes_r0, episodes=4, max_steps=40)

    collector2 = RolloutCollector(base_seed=600)
    mlp_r2, _ = collector2.collect_rollout_states(mlp_r0, episodes=4, max_steps=40)
    ch_r2, _ = collector2.collect_rollout_states(childes_r0, episodes=4, max_steps=40)

    combined = list(train_orig) + boundary_samples + mlp_r1 + ch_r1 + mlp_r2 + ch_r2
    random.Random(84).shuffle(combined)
    return combined, val_orig, suite


def train_models(
    train_samples: List[GroundingSample],
    val_samples: List[GroundingSample],
    checkpoints_dir: str | Path = "checkpoints/grounding",
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: str = "cpu",
    random_control_seeds: List[int] = [42, 123, 456],
    force_retrain: bool = False,
) -> Dict[str, Any]:
    """Train all models on the identical dataset and save lightweight bridge checkpoints."""
    ckpt_dir = Path(checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    # 1. Childes-Heavy
    ch_path = ckpt_dir / "childes_mvp07a_bridge.pt"
    childes = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device=device)
    if ch_path.exists() and not force_retrain:
        print("\n--- Loading Existing Childes-Heavy Checkpoint ---")
        childes.load_bridge_checkpoint(ch_path)
    else:
        print("\n--- Training Childes-Heavy Controller ---")
        trainer_ch = SensorimotorTrainer(childes, lr=lr)
        trainer_ch.train_epochs(train_samples, val_samples=val_samples, epochs=epochs, batch_size=batch_size)
        childes.save_bridge_checkpoint(ch_path, extra_meta={"epochs": epochs, "train_samples": len(train_samples)})
    results["childes"] = childes

    # 2. Baseline
    b_path = ckpt_dir / "baseline_mvp07a_bridge.pt"
    baseline = MochiCausalBrain("qyxu1994/instanton-baseline", device=device)
    if b_path.exists() and not force_retrain:
        print("\n--- Loading Existing Baseline Checkpoint ---")
        baseline.load_bridge_checkpoint(b_path)
    else:
        print("\n--- Training Baseline Controller ---")
        trainer_b = SensorimotorTrainer(baseline, lr=lr)
        trainer_b.train_epochs(train_samples, val_samples=val_samples, epochs=epochs, batch_size=batch_size)
        baseline.save_bridge_checkpoint(b_path, extra_meta={"epochs": epochs, "train_samples": len(train_samples)})
    results["baseline"] = baseline

    # 3. SimpleMLP
    mlp_path = ckpt_dir / "simple_mlp_mvp07a.pt"
    mlp = SimpleMLPController(device=device, seed=42)
    if mlp_path.exists() and not force_retrain:
        print("\n--- Loading Existing SimpleMLP Checkpoint ---")
        mlp.load_checkpoint(mlp_path)
    else:
        print("\n--- Training SimpleMLP Controller ---")
        mlp.train_epochs(train_samples, val_samples=val_samples, epochs=epochs, batch_size=batch_size)
        mlp.save_checkpoint(mlp_path)
    results["simple_mlp"] = mlp

    # 4. Fair Random Frozen Transformer Control across seeds
    rand_models = []
    rand_config = GPT2Config(vocab_size=50257, n_positions=512, n_embd=512, n_layer=6, n_head=8)
    for s in random_control_seeds:
        r_path = ckpt_dir / f"random_control_seed{s}_bridge.pt"
        rand_brain = MochiCausalBrain(config=rand_config, device=device, seed=s)
        if r_path.exists() and not force_retrain:
            print(f"\n--- Loading Existing Random Control Checkpoint (Seed {s}) ---")
            rand_brain.load_bridge_checkpoint(r_path)
        else:
            print(f"\n--- Training Random Frozen Transformer Control (Seed {s}) ---")
            trainer_rand = SensorimotorTrainer(rand_brain, lr=lr)
            trainer_rand.train_epochs(train_samples, val_samples=val_samples, epochs=epochs, batch_size=batch_size)
            rand_brain.save_bridge_checkpoint(r_path, extra_meta={"seed": s, "epochs": epochs})
        rand_models.append((s, rand_brain))
    results["random_controls"] = rand_models

    return results


MVP07A_CHECKPOINT_FILES = {
    "childes": "childes_mvp07a_bridge.pt",
    "baseline": "baseline_mvp07a_bridge.pt",
    "simple_mlp": "simple_mlp_mvp07a.pt",
}


def run_holdout_evaluations(
    models: Dict[str, Any],
    suite: Dict[str, List[GroundingSample]],
    results_dir: str | Path = "research/results/mvp-0.7a",
    checkpoints_dir: str | Path = "checkpoints/grounding",
    device: str = "cpu",
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """Run comprehensive evaluation on untouched holdouts and compile metrics.

    Cached metrics are reused only when their provenance stamp matches the
    current checkpoint bytes, metric semantics version, and suite sizes.
    """
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)
    evaluator = GroundingEvaluator(device=device)
    ckpt_dir = Path(checkpoints_dir)
    suite_fingerprint = {name: len(samples) for name, samples in suite.items()}

    def _load_or_eval(key: str, mod: Any) -> Dict[str, Any]:
        p = res_path / f"{key}_metrics.json"
        ckpt_file = MVP07A_CHECKPOINT_FILES.get(key) or (
            f"{key}_bridge.pt" if key.startswith("random_control_seed") else None
        )
        stamp = metrics_provenance_stamp(
            [ckpt_dir / ckpt_file] if ckpt_file else [],
            model_key=key,
            suite_sizes=suite_fingerprint,
        )
        if not force_recompute:
            cached = load_stamped_result(p, stamp)
            if cached is not None:
                print(f"Loading existing holdout metrics for {key} (stamp verified)...")
                return cached
            if p.exists():
                print(f"Stale cached holdout metrics for {key}; recomputing...")
        print(f"Evaluating holdouts for {key}...")
        report = evaluator.run_comprehensive_evaluation(mod, suite, model_name=key)
        save_stamped_result(p, report, stamp)
        return report

    holdout_reports: Dict[str, Any] = {}

    # Evaluate Childes, Baseline, SimpleMLP
    for key in ("childes", "baseline", "simple_mlp"):
        holdout_reports[key] = _load_or_eval(key, models[key])

    # Evaluate Random Controls
    rand_reports = []
    for s, rand_brain in models["random_controls"]:
        r_key = f"random_control_seed{s}"
        holdout_reports[r_key] = _load_or_eval(r_key, rand_brain)
        rand_reports.append(holdout_reports[r_key])

    agg_path = res_path / "random_control_aggregate_metrics.json"
    agg_stamp = metrics_provenance_stamp(
        [ckpt_dir / f"random_control_seed{s}_bridge.pt" for s, _ in models["random_controls"]],
        model_key="random_control_aggregate",
        suite_sizes=suite_fingerprint,
    )
    rand_agg = None
    if not force_recompute:
        rand_agg = load_stamped_result(agg_path, agg_stamp)
        if rand_agg is None and agg_path.exists():
            print("Stale cached random-control aggregate; recomputing...")
    if rand_agg is None:
        test_accs = [r["splits"]["test"]["action_acc"] for r in rand_reports]
        verb_accs = [r["splits"]["test"]["verb_acc"] for r in rand_reports]
        target_accs = [r["splits"]["test"]["target_acc"] for r in rand_reports]
        comp_accs = [r["splits"]["compositional_test"]["action_acc"] for r in rand_reports]
        cf_accs = [r["splits"]["counterfactual_test"]["action_acc"] for r in rand_reports]
        delta_abs = [r["memory_sensitivity"]["delta_ablation"] for r in rand_reports]
        multi_targets = [r["pointer_evaluation"]["multi_entity_target_acc"] for r in rand_reports]

        rand_agg = {
            "num_seeds": len(rand_reports),
            "test_action_acc_mean": round(float(np.mean(test_accs)), 4),
            "test_action_acc_std": round(float(np.std(test_accs)), 4),
            "test_verb_acc_mean": round(float(np.mean(verb_accs)), 4),
            "test_target_acc_mean": round(float(np.mean(target_accs)), 4),
            "compositional_action_acc_mean": round(float(np.mean(comp_accs)), 4),
            "counterfactual_action_acc_mean": round(float(np.mean(cf_accs)), 4),
            "delta_ablation_mean": round(float(np.mean(delta_abs)), 4),
            "multi_entity_target_acc_mean": round(float(np.mean(multi_targets)), 4),
        }
        save_stamped_result(agg_path, rand_agg, agg_stamp)

    holdout_reports["random_control_aggregate"] = rand_agg
    return holdout_reports


def run_closed_loop_evaluations(
    models: Dict[str, Any],
    results_dir: str | Path = "research/results/mvp-0.7a",
    episodes: int = 10,
    max_steps: int = 50,
    base_seed: int = 100,
    checkpoints_dir: str | Path = "checkpoints/grounding",
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """Run 10-world-seed closed-loop evaluations tracking all strict learning criteria."""
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)
    cl_path = res_path / "closed_loop_comparison.json"
    ckpt_dir = Path(checkpoints_dir)
    stamp = metrics_provenance_stamp(
        [ckpt_dir / fname for fname in MVP07A_CHECKPOINT_FILES.values()]
        + [ckpt_dir / f"random_control_seed{s}_bridge.pt" for s, _ in models["random_controls"]],
        episodes=episodes,
        max_steps=max_steps,
        base_seed=base_seed,
    )
    if not force_recompute:
        cached = load_stamped_result(cl_path, stamp)
        if cached is not None:
            print("Loading existing closed-loop comparison from disk (stamp verified)...")
            return cached
        if cl_path.exists():
            print("Stale cached closed-loop comparison; recomputing...")

    closed_eval = ClosedLoopEvaluator(episodes=episodes, max_steps_per_episode=max_steps, base_seed=base_seed)
    cl_results: Dict[str, Any] = {}

    # Childes
    print("\nEvaluating Closed-Loop: Childes-Heavy...")
    cl_results["childes"] = closed_eval.evaluate_controller(models["childes"], "Childes-Heavy", attach_memory_bank=True)

    # Baseline
    print("Evaluating Closed-Loop: Baseline...")
    cl_results["baseline"] = closed_eval.evaluate_controller(models["baseline"], "Baseline", attach_memory_bank=True)

    # SimpleMLP
    print("Evaluating Closed-Loop: SimpleMLP...")
    cl_results["simple_mlp"] = closed_eval.evaluate_controller(models["simple_mlp"], "SimpleMLP", attach_memory_bank=True)

    # Teacher Baseline
    print("Evaluating Closed-Loop: Teacher (Oracle)...")
    teacher = InformationLimitedTeacherBrain()
    cl_results["teacher"] = closed_eval.evaluate_controller(teacher, "Teacher_Oracle", attach_memory_bank=True)

    # Random Controls across 3 seeds
    rand_cl_reports = []
    for s, rand_brain in models["random_controls"]:
        r_key = f"random_control_seed{s}"
        print(f"Evaluating Closed-Loop: {r_key}...")
        rep = closed_eval.evaluate_controller(rand_brain, r_key, attach_memory_bank=True)
        cl_results[r_key] = rep
        rand_cl_reports.append(rep)

    # Aggregate Random Control
    cl_results["random_control_aggregate"] = {
        "survival_rate_mean": round(float(np.mean([r["survival_rate"] for r in rand_cl_reports])), 3),
        "homeostatic_success_rate_mean": round(float(np.mean([r["homeostatic_success_rate"] for r in rand_cl_reports])), 3),
        "exploratory_competence_rate_mean": round(float(np.mean([r["exploratory_competence_rate"] for r in rand_cl_reports])), 3),
        "memory_formation_rate_mean": round(float(np.mean([r["memory_formation_rate"] for r in rand_cl_reports])), 3),
        "memory_reuse_rate_mean": round(float(np.mean([r["memory_reuse_rate"] for r in rand_cl_reports])), 3),
        "causal_memory_use_rate_mean": round(float(np.mean([r["causal_memory_use_rate"] for r in rand_cl_reports])), 3),
        "total_nutrition_gained_mean": round(float(np.mean([r["total_nutrition_gained"] for r in rand_cl_reports])), 3),
        "loop_fraction_mean": round(float(np.mean([r["repeated_action_loops"]["loop_fraction"] for r in rand_cl_reports])), 3),
    }

    save_stamped_result(cl_path, cl_results, stamp)

    return cl_results


def run_neural_cold_start_acceptance(
    childes_brain: MochiCausalBrain,
    results_dir: str | Path = "research/results/mvp-0.7a",
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute the deterministic cold-start acceptance scenario using MochiCausalBrain with causal replay."""
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)

    world = ToyWorld(seed=seed)
    world.entities.clear()
    world.creature_pos = Vec2D(10.0, 10.0)
    world.creature_heading = 0.0

    # Object 1 (Closer): Inedible Yellow Square Rock at dist 1.5
    world.entities["yellow_square_rock"] = create_obstacle(
        entity_id="yellow_square_rock",
        position=Vec2D(11.5, 10.0),
        color=ColorType.YELLOW,
        shape=ShapeType.SQUARE,
        name="yellow_square_rock",
    )

    # Object 2 (Farther): Nutritious Red Circle Berry at dist 3.5
    world.entities["red_circle_berry"] = create_food(
        entity_id="red_circle_berry",
        position=Vec2D(13.5, 10.0),
        color=ColorType.RED,
        shape=ShapeType.CIRCLE,
        nutrition=0.45,
        name="red_circle_berry",
    )

    # Creature starts hungry (0.75)
    world.body_state = BodyState(energy=0.5, hunger=0.75, fatigue=0.1, curiosity=0.4)

    # Attach empty memory bank
    bank = EngramMemoryBank(capacity=20)
    childes_brain.attach_memory_bank(bank)
    childes_brain.reset(seed=seed)

    # Invariant assertion: Never use teacher for canonical trace!
    assert isinstance(childes_brain, MochiCausalBrain), "Controller MUST be MochiCausalBrain!"
    assert len(bank) == 0, "Initial memory bank MUST be empty!"

    events: List[Dict[str, Any]] = []
    causal_replays: Dict[str, Any] = {}

    obs = world.get_observation()

    # Step loop for Phase 1: Cold start exploration
    phase_1_steps = 6
    for step in range(phase_1_steps):
        prev_obs = obs
        body_before = obs.body_state.to_dict()

        # Compute action probabilities and proposed action
        probs_info = childes_brain.get_action_probabilities(obs)
        action = childes_brain.decide(obs)
        mem_state = childes_brain.get_last_memory_state() or {}
        retrieved = mem_state.get("engrams_retrieved", [])

        # Critical Decision Point Check (Phase 1 Tick 2 / Event 2)
        # Check identical-state causal replay right after the negative experience was written
        if len(bank) == 1 and "tick_2_replay" not in causal_replays:
            real_mem = list(bank.engrams)
            # Counterfactual: swapped valence useful memory
            cf_content = EngramContent(
                perceptual_features=real_mem[0].content.perceptual_features,
                body_state_before=real_mem[0].content.body_state_before,
                action_verb="eat",
                outcome_delta={"delta_energy": 0.3, "delta_hunger": -0.6, "reward": 1.0, "status": "success"},
                target_id=real_mem[0].content.target_id,
            )
            cf_mem = [Engram.create(
                key=real_mem[0].key,
                content=cf_content,
                metadata=real_mem[0].metadata,
                engram_id="eng_cf",
            )]

            replay_real = childes_brain.get_action_probabilities(obs, explicit_memories=real_mem)
            replay_ablated = childes_brain.get_action_probabilities(obs, force_disable_memory=True)
            replay_cf = childes_brain.get_action_probabilities(obs, explicit_memories=cf_mem)

            causal_replays["tick_2_replay"] = {
                "tick": world.tick,
                "description": "Post-rejection decision at distance 0.0 with both objects visible",
                "real_memory": replay_real,
                "memory_ablated": replay_ablated,
                "counterfactual_memory": replay_cf,
            }

        obs, outcome, deltas = world.step(action)

        # Process experience and record engram
        engram, salience, wrote_mem, reasons = process_experience(
            observation_before=prev_obs,
            proposed_action=action,
            executed_action=outcome.executed_action,
            outcome=outcome,
            deltas=deltas,
            body_state_after=obs.body_state,
            memory_bank=bank,
            tick=world.tick - 1,
        )

        event = {
            "tick": world.tick,
            "phase": 1,
            "creature_pos": [round(world.creature_pos.x, 2), round(world.creature_pos.y, 2)],
            "hunger_before": round(body_before["hunger"], 3),
            "hunger_after": round(obs.body_state.hunger, 3),
            "energy_after": round(obs.body_state.energy, 3),
            "perceived_entities": [
                {
                    "id": e.id,
                    "shape": e.shape.value,
                    "color": e.color.value,
                    "dist": round(e.distance, 2),
                    "rel_x": round(e.rel_x, 2),
                    "rel_y": round(e.rel_y, 2),
                }
                for e in prev_obs.perceived_entities
            ],
            "memories_retrieved": [m["id"] for m in retrieved],
            "retrieval_similarities": [m["similarity"] for m in retrieved],
            "verb_probabilities": probs_info["verb_probabilities"],
            "target_probabilities": probs_info["target_probabilities"],
            "proposed_action": {"verb": action.verb.value, "target_id": action.target_id},
            "executed_action": {"verb": outcome.executed_action.verb.value, "target_id": outcome.executed_action.target_id},
            "status": outcome.status.value,
            "deltas": {k: round(v, 4) if isinstance(v, float) else v for k, v in deltas.items()},
            "memory_written": engram.id if wrote_mem and engram else None,
            "memory_salience": round(salience, 3) if wrote_mem else None,
        }
        events.append(event)

    # --- Phase 2: Perceptual Generalization to New Instances ---
    # Reset world creature position to center, spawn novel entity IDs with same perceptual features
    world.creature_pos = Vec2D(10.0, 10.0)
    world.creature_heading = 0.0
    world.entities.clear()
    world.body_state = BodyState(energy=0.5, hunger=0.75, fatigue=0.1, curiosity=0.4)

    # Novel instances: yellow_square_rock_2 and red_circle_berry_2
    world.entities["yellow_square_rock_2"] = create_obstacle(
        entity_id="yellow_square_rock_2",
        position=Vec2D(11.5, 10.0),
        color=ColorType.YELLOW,
        shape=ShapeType.SQUARE,
        name="yellow_square_rock_2",
    )
    world.entities["red_circle_berry_2"] = create_food(
        entity_id="red_circle_berry_2",
        position=Vec2D(13.5, 10.0),
        color=ColorType.RED,
        shape=ShapeType.CIRCLE,
        nutrition=0.45,
        name="red_circle_berry_2",
    )

    obs = world.get_observation()
    phase_2_steps = 4
    for step in range(phase_2_steps):
        prev_obs = obs
        body_before = obs.body_state.to_dict()

        probs_info = childes_brain.get_action_probabilities(obs)
        action = childes_brain.decide(obs)
        mem_state = childes_brain.get_last_memory_state() or {}
        retrieved = mem_state.get("engrams_retrieved", [])

        # Phase 2 Replay check at start
        if step == 0 and "phase_2_start_replay" not in causal_replays:
            real_mems = list(bank.engrams)
            replay_real = childes_brain.get_action_probabilities(obs, explicit_memories=real_mems)
            replay_ablated = childes_brain.get_action_probabilities(obs, force_disable_memory=True)
            causal_replays["phase_2_start_replay"] = {
                "tick": world.tick,
                "description": "Perceptual generalization initial decision on novel entity IDs",
                "real_memory": replay_real,
                "memory_ablated": replay_ablated,
            }

        obs, outcome, deltas = world.step(action)
        engram, salience, wrote_mem, reasons = process_experience(
            observation_before=prev_obs,
            proposed_action=action,
            executed_action=outcome.executed_action,
            outcome=outcome,
            deltas=deltas,
            body_state_after=obs.body_state,
            memory_bank=bank,
            tick=world.tick - 1,
        )

        event = {
            "tick": world.tick,
            "phase": 2,
            "creature_pos": [round(world.creature_pos.x, 2), round(world.creature_pos.y, 2)],
            "hunger_before": round(body_before["hunger"], 3),
            "hunger_after": round(obs.body_state.hunger, 3),
            "energy_after": round(obs.body_state.energy, 3),
            "perceived_entities": [
                {
                    "id": e.id,
                    "shape": e.shape.value,
                    "color": e.color.value,
                    "dist": round(e.distance, 2),
                    "rel_x": round(e.rel_x, 2),
                    "rel_y": round(e.rel_y, 2),
                }
                for e in prev_obs.perceived_entities
            ],
            "memories_retrieved": [m["id"] for m in retrieved],
            "retrieval_similarities": [m["similarity"] for m in retrieved],
            "verb_probabilities": probs_info["verb_probabilities"],
            "target_probabilities": probs_info["target_probabilities"],
            "proposed_action": {"verb": action.verb.value, "target_id": action.target_id},
            "executed_action": {"verb": outcome.executed_action.verb.value, "target_id": outcome.executed_action.target_id},
            "status": outcome.status.value,
            "deltas": {k: round(v, 4) if isinstance(v, float) else v for k, v in deltas.items()},
            "memory_written": engram.id if wrote_mem and engram else None,
            "memory_salience": round(salience, 3) if wrote_mem else None,
        }
        events.append(event)

    trace_payload = {
        "metadata": {
            "experiment": "MVP-0.7a Deterministic Learned-Mochling Acceptance Test",
            "controller_type": "MochiCausalBrain",
            "ancestor_model_name": childes_brain.model_name,
            "ancestor_hash": childes_brain.get_ancestor_hash(),
            "trainable_parameters": childes_brain.trainable_parameter_count(),
            "world_seed": seed,
            "initial_memory_count": 0,
            "final_memory_count": len(bank),
        },
        "causal_replays": causal_replays,
        "events": events,
    }

    # Save JSON trace
    trace_json_path = res_path / "learned_mochling_trace.json"
    with open(trace_json_path, "w") as f:
        json.dump(trace_payload, f, indent=2)

    # Render Markdown Trace
    md_content = render_markdown_trace(trace_payload)
    with open(res_path / "learned_mochling_trace.md", "w") as f:
        f.write(md_content)

    return trace_payload


def render_markdown_trace(trace: Dict[str, Any]) -> str:
    """Generate human-readable markdown rendering of the canonical neural-controller trace."""
    meta = trace["metadata"]
    lines = [
        "# MVP-0.7a Canonical Learned-Mochling Acceptance Trace",
        "",
        "**Controller Type:** `" + meta["controller_type"] + "`  ",
        "**Pretrained Ancestor:** `" + meta["ancestor_model_name"] + "` (hash: `" + meta["ancestor_hash"] + "`)  ",
        "**Trainable Parameters:** `" + str(meta["trainable_parameters"]) + "` (pure bridge)  ",
        "**Initial Memory Bank Size:** `" + str(meta["initial_memory_count"]) + "`  ",
        "**Final Memory Bank Size:** `" + str(meta["final_memory_count"]) + "`  ",
        "",
        "---",
        "",
        "## Phase 1: Cold-Start Exploration, Rejection, and Target Redirection",
        "",
    ]

    for ev in trace["events"]:
        p = ev["phase"]
        t = ev["tick"]
        verb = ev["proposed_action"]["verb"]
        tgt = ev["proposed_action"]["target_id"]
        status = ev["status"]
        hunger = ev["hunger_after"]
        mem_w = ev["memory_written"]
        mem_r = ev["memories_retrieved"]

        ents_str = ", ".join(
            [f"{e['id']} ({e['shape']}, {e['color']}, dist={e['dist']})" for e in ev["perceived_entities"]]
        )
        lines.append(f"- **Position:** `{ev['creature_pos']}` | **Hunger:** `{hunger}`")
        lines.append(f"- **Perceived Entities:** {ents_str}")
        if mem_r:
            lines.append(f"- **🧠 Retrieved Memories:** `{mem_r}` (sims: `{ev['retrieval_similarities']}`)")
        else:
            lines.append("- **🧠 Retrieved Memories:** *None*")
        lines.append(f"- **Proposed Action:** `{verb.upper()}` -> `{tgt}`")
        lines.append(f"- **Executed Status:** `{status}`")
        if mem_w:
            lines.append(f"- **💾 Engram Formed:** `{mem_w}` (salience: `{ev['memory_salience']}`)")
        lines.append("")

    # Add Causal Replay Section
    lines.append("---")
    lines.append("")
    lines.append("## Explicit Causal Replay (Identical-State Policy Comparison)")
    lines.append("")
    for r_key, r_data in trace["causal_replays"].items():
        lines.append(f"### Replay: {r_data['description']} (Tick {r_data['tick']})")
        lines.append("")
        lines.append("| Condition | P(EAT) | P(APPROACH) | P(RETREAT) | P(LOOK) | Selected Verb | Selected Target |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for cond, label in [
            ("real_memory", "A. Real Self-Memory"),
            ("memory_ablated", "B. Memory Ablated"),
            ("counterfactual_memory", "C. Counterfactual (Food) Memory"),
        ]:
            if cond in r_data:
                c_probs = r_data[cond]["verb_probabilities"]
                s_verb = r_data[cond]["selected_verb"]
                s_tgt = r_data[cond]["selected_target_id"]
                lines.append(
                    f"| **{label}** | {c_probs.get('eat', 0.0):.4f} | {c_probs.get('approach', 0.0):.4f} | "
                    f"{c_probs.get('retreat', 0.0):.4f} | {c_probs.get('look', 0.0):.4f} | "
                    f"`{s_verb}` | `{s_tgt}` |"
                )
        lines.append("")

    return "\n".join(lines)


def run_mvp_07a_acceptance_pipeline(
    data_dir: str | Path = "data/grounding",
    results_dir: str | Path = "research/results/mvp-0.7a",
    checkpoints_dir: str | Path = "checkpoints/grounding",
    device: str = "cpu",
    force_retrain: bool = True,
) -> Dict[str, Any]:
    """Execute complete MVP-0.7a Acceptance Pipeline."""
    t0 = time.time()
    print("=================================================================")
    print("STARTING MVP-0.7a LEARNED-MOCHLING ACCEPTANCE PIPELINE")
    print("=================================================================")

    # 1. Dataset Preparation
    print("\n[Phase 1/5] Preparing Augmented Dataset...")
    train_samples, val_samples, suite = prepare_aggregated_dataset(data_dir=data_dir, device=device)
    print(f"Aggregated Dataset Size: {len(train_samples)} samples")

    # 2. Train Models
    print("\n[Phase 2/5] Fair Retraining of All Controllers...")
    models = train_models(
        train_samples=train_samples,
        val_samples=val_samples,
        checkpoints_dir=checkpoints_dir,
        epochs=5,
        batch_size=16,
        lr=1e-3,
        device=device,
        random_control_seeds=[42, 123, 456],
        force_retrain=force_retrain,
    )

    # 3. Holdout Evaluations
    print("\n[Phase 3/5] Evaluating Untouched Holdouts...")
    holdout_reports = run_holdout_evaluations(
        models=models,
        suite=suite,
        results_dir=results_dir,
        checkpoints_dir=checkpoints_dir,
        device=device,
        force_recompute=force_retrain,
    )

    # 4. Multi-Seed Closed-Loop Evaluation (10 world seeds)
    print("\n[Phase 4/5] Multi-Seed Closed-Loop Evaluation (10 world seeds)...")
    cl_results = run_closed_loop_evaluations(
        models=models,
        results_dir=results_dir,
        episodes=10,
        max_steps=50,
        base_seed=100,
        checkpoints_dir=checkpoints_dir,
        force_recompute=force_retrain,
    )

    # 5. Deterministic Neural-Controller Acceptance Test & Causal Replay
    print("\n[Phase 5/5] Deterministic Neural-Controller Cold-Start Acceptance Test...")
    trace = run_neural_cold_start_acceptance(
        childes_brain=models["childes"],
        results_dir=results_dir,
        seed=42,
    )

    elapsed = time.time() - t0
    print("\n=================================================================")
    print(f"MVP-0.7a ACCEPTANCE PIPELINE COMPLETE IN {elapsed:.1f}s")
    print("=================================================================")

    summary = {
        "dataset_size": len(train_samples),
        "holdouts": holdout_reports,
        "closed_loop": cl_results,
        "acceptance_trace_metadata": trace["metadata"],
        "elapsed_seconds": round(elapsed, 2),
    }

    with open(Path(results_dir) / "mvp_07a_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    run_mvp_07a_acceptance_pipeline()

