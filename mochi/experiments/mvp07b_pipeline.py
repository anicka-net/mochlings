"""MVP-0.7b Complete Pipeline: Working Interaction State & Bounded Exploration.

Coordinates:
1. Benchmark dataset regeneration with working-state parity.
2. Boundary state generation and rollout state aggregation.
3. Training of Childes-heavy, Baseline, and SimpleMLP controllers.
4. Offline evaluation on untouched benchmark splits.
5. 10-world-seed closed-loop evaluation.
6. Deterministic learned-Mochling cold-start acceptance gate evaluation.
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
from mochi.actions.validator import DEFAULT_CONTACT_THRESHOLD
from mochi.brain.causal import MochiCausalBrain
from mochi.checkpoints import (
    load_stamped_result,
    metrics_provenance_stamp,
    model_config_fingerprint,
    model_effective_digest,
    save_stamped_result,
    suite_content_digest,
)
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
from mochi.perception.working_state import WorkingInteractionState, update_working_state
from mochi.sim.world import ToyWorld


def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducible execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def step_world_with_working_state(
    world: ToyWorld,
    current_obs: Observation,
    action: Action,
    current_working: WorkingInteractionState,
) -> Tuple[Observation, Any, Dict[str, float], WorkingInteractionState]:
    """Step the simulation and compute the updated Observation with evolved working interaction state."""
    new_obs, outcome, deltas = world.step(action)

    target_id = action.target_id or outcome.executed_action.target_id
    target_entity = next((e for e in current_obs.perceived_entities if e.id == target_id), None)
    is_contact = any(e.distance <= DEFAULT_CONTACT_THRESHOLD for e in new_obs.perceived_entities)

    next_working = update_working_state(
        current=current_working,
        proposed_action=action,
        executed_action=outcome.executed_action,
        outcome_status=outcome.status,
        target_entity=target_entity,
        is_at_contact=is_contact,
    )

    evolved_obs = Observation(
        body_state=new_obs.body_state,
        perceived_entities=new_obs.perceived_entities,
        attended_target_id=new_obs.attended_target_id,
        tick=new_obs.tick,
        working_state=next_working,
    )
    return evolved_obs, outcome, deltas, next_working


def prepare_mvp07b_datasets(
    data_dir: str | Path = "data/grounding",
    num_boundary: int = 300,
    seed: int = 1042,
    device: str = "cpu",
) -> Tuple[List[GroundingSample], List[GroundingSample], Dict[str, List[GroundingSample]]]:
    """Generate clean benchmark splits and augmented training set with working-state parity."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    print("--- Regenerating Benchmark Suite with Working-State Parity ---")
    gen = ProceduralDatasetGenerator(seed=42)
    paths = gen.generate_benchmark_suite(data_path, num_train=600, num_eval=150)

    train_orig = gen.load_jsonl(paths["train"])
    val_orig = gen.load_jsonl(paths["val"])
    suite = {
        "val": val_orig,
        "test": gen.load_jsonl(paths["test"]),
        "compositional_test": gen.load_jsonl(paths["compositional_test"]),
        "counterfactual_test": gen.load_jsonl(paths["counterfactual_test"]),
    }

    # Generate boundary states with working-state parity
    print(f"--- Generating {num_boundary} Boundary States ---")
    bgen = BoundaryStateGenerator(seed=seed)
    boundary_samples = bgen.generate_boundary_samples(num_samples=num_boundary)

    # Collect rollouts from existing baseline controllers
    print("--- Collecting On-Policy Rollouts ---")
    mlp_temp = SimpleMLPController(device=device, seed=42)
    collector1 = RolloutCollector(base_seed=500)
    mlp_rollout, mlp_stats = collector1.collect_rollout_states(mlp_temp, episodes=3, max_steps=35)
    print(f"Rollout stats: {mlp_stats}")

    combined = list(train_orig) + boundary_samples + mlp_rollout
    random.Random(84).shuffle(combined)
    print(f"Total MVP-0.7b Training Samples: {len(combined)}")

    return combined, val_orig, suite


def train_mvp07b_models(
    train_samples: List[GroundingSample],
    val_samples: List[GroundingSample],
    checkpoints_dir: str | Path = "checkpoints/grounding",
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: str = "cpu",
    force_retrain: bool = False,
) -> Dict[str, Any]:
    """Train Childes-heavy, Baseline, and SimpleMLP controllers on the working-state augmented dataset."""
    ckpt_dir = Path(checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    models: Dict[str, Any] = {}

    # 1. Childes-Heavy Controller
    ch_path = ckpt_dir / "childes_mvp07b_bridge.pt"
    set_seed(42)
    childes = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device=device, seed=42)
    if ch_path.exists() and not force_retrain:
        print(f"\n--- Loading Existing Childes-Heavy Checkpoint ({ch_path.name}) ---")
        childes.load_bridge_checkpoint(ch_path)
    else:
        print("\n--- Training Childes-Heavy Controller (MVP-0.7b) ---")
        trainer_ch = SensorimotorTrainer(childes, lr=lr)
        trainer_ch.train_epochs(train_samples, val_samples=val_samples, epochs=epochs, batch_size=batch_size)
        childes.save_bridge_checkpoint(ch_path, extra_meta={"epochs": epochs, "train_samples": len(train_samples)})
    models["childes"] = childes

    # 2. Baseline Controller
    b_path = ckpt_dir / "baseline_mvp07b_bridge.pt"
    set_seed(42)
    baseline = MochiCausalBrain("qyxu1994/instanton-baseline", device=device, seed=42)
    if b_path.exists() and not force_retrain:
        print(f"\n--- Loading Existing Baseline Checkpoint ({b_path.name}) ---")
        baseline.load_bridge_checkpoint(b_path)
    else:
        print("\n--- Training Baseline Controller (MVP-0.7b) ---")
        trainer_b = SensorimotorTrainer(baseline, lr=lr)
        trainer_b.train_epochs(train_samples, val_samples=val_samples, epochs=epochs, batch_size=batch_size)
        baseline.save_bridge_checkpoint(b_path, extra_meta={"epochs": epochs, "train_samples": len(train_samples)})
    models["baseline"] = baseline

    # 3. SimpleMLP Baseline
    mlp_path = ckpt_dir / "simple_mlp_mvp07b.pt"
    set_seed(42)
    mlp = SimpleMLPController(device=device, seed=42)
    if mlp_path.exists() and not force_retrain:
        print(f"\n--- Loading Existing SimpleMLP Checkpoint ({mlp_path.name}) ---")
        mlp.load_checkpoint(mlp_path)
    else:
        print("\n--- Training SimpleMLP Controller (MVP-0.7b) ---")
        mlp.train_epochs(train_samples, val_samples=val_samples, epochs=epochs, batch_size=batch_size)
        mlp.save_checkpoint(mlp_path)
    models["simple_mlp"] = mlp

    return models


def evaluate_offline_holdouts(
    models: Dict[str, Any],
    suite: Dict[str, List[GroundingSample]],
    results_dir: str | Path = "research/results/mvp-0.7b",
    device: str = "cpu",
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """Run comprehensive offline evaluation on untouched benchmark splits.

    Cached per-model metrics are reused only when their provenance stamp
    matches the current checkpoint bytes, metric semantics version, and suite
    sizes; otherwise they are recomputed rather than silently mixed.
    """
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)
    evaluator = GroundingEvaluator(device=device)
    # Stamp binds the cache to the actual sample CONTENTS and the live model's
    # effective weights/configuration, not to file names or sample counts.
    suite_digest = {name: suite_content_digest(samples) for name, samples in suite.items()}

    holdout_reports: Dict[str, Any] = {}
    for key, mod in models.items():
        p = res_path / f"{key}_metrics.json"
        stamp = metrics_provenance_stamp(
            [],
            model_key=key,
            model_digest=model_effective_digest(mod, extra=model_config_fingerprint(mod)),
            suite_digest=suite_digest,
        )
        if not force_recompute:
            cached = load_stamped_result(p, stamp)
            if cached is not None:
                print(f"Loading existing offline holdout metrics for {key} (stamp verified)...")
                holdout_reports[key] = cached
                continue
            if p.exists():
                print(f"Stale cached metrics for {key} ({p.name}); recomputing...")
        print(f"Evaluating offline holdouts for {key}...")
        report = evaluator.run_comprehensive_evaluation(mod, suite, model_name=key)
        save_stamped_result(p, report, stamp)
        holdout_reports[key] = report

    return holdout_reports


def evaluate_closed_loop_comparison(
    models: Dict[str, Any],
    results_dir: str | Path = "research/results/mvp-0.7b",
    episodes: int = 10,
    max_steps: int = 50,
    base_seed: int = 100,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """Run 10-world-seed closed-loop evaluations tracking all learning criteria."""
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)
    cl_path = res_path / "closed_loop_comparison.json"

    stamp = metrics_provenance_stamp(
        [],
        model_digests={
            key: model_effective_digest(mod, extra=model_config_fingerprint(mod))
            for key, mod in models.items()
        },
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

    print("\nEvaluating Closed-Loop: Childes-Heavy...")
    cl_results["childes"] = closed_eval.evaluate_controller(models["childes"], "Childes-Heavy", attach_memory_bank=True)

    print("Evaluating Closed-Loop: Baseline...")
    cl_results["baseline"] = closed_eval.evaluate_controller(models["baseline"], "Baseline", attach_memory_bank=True)

    print("Evaluating Closed-Loop: SimpleMLP...")
    cl_results["simple_mlp"] = closed_eval.evaluate_controller(models["simple_mlp"], "SimpleMLP", attach_memory_bank=True)

    print("Evaluating Closed-Loop: Teacher Reference...")
    teacher = InformationLimitedTeacherBrain()
    cl_results["teacher"] = closed_eval.evaluate_controller(teacher, "Teacher_Reference", attach_memory_bank=True)

    save_stamped_result(cl_path, cl_results, stamp)

    return cl_results


def evaluate_acceptance_criteria(
    events: List[Dict[str, Any]],
    causal_replays: Dict[str, Any],
    unknown_sample_target_ids: set,
) -> Tuple[bool, Dict[str, bool]]:
    """Evaluate the 6 Learned-Mochling acceptance criteria strictly.

    ``unknown_sample_target_ids`` are the entities whose edibility is unknown at
    cold start (here: the inedible obstacle). "Sampling the unknown" means
    proposing EAT on one of them, and the "physical consequence" must be the
    rejection produced by that sampling - a greedy consumption of the visible
    food satisfies neither.
    """
    sampled_unknown = any(
        e["proposed_action"]["verb"] == "eat"
        and e["proposed_action"].get("target_id") in unknown_sample_target_ids
        for e in events
    )
    real_consequence = any(
        e["proposed_action"]["verb"] == "eat"
        and e["proposed_action"].get("target_id") in unknown_sample_target_ids
        and e["status"] == "rejected_not_edible"
        for e in events
    )
    engram_formed = any(e["memory_written"] is not None for e in events)
    memory_retrieved = any(len(e["memories_retrieved"]) > 0 for e in events)
    positive_outcome = any(e["nutrition_gained"] > 0.0 for e in events)

    # Causal directionality from the post-rejection replay: the rejection
    # memory must *strictly* suppress P(EAT) relative to the memory-ablated
    # replay or the positive-counterfactual replay. Equality is the null
    # hypothesis (memory has no effect) and must not satisfy the criterion.
    causal_direction_satisfied = False
    if "post_rejection_replay" in causal_replays:
        rep = causal_replays["post_rejection_replay"]
        p_eat_real = rep["real_memory"]["verb_probabilities"].get("eat", 0.0)
        p_eat_ablated = rep["memory_ablated"]["verb_probabilities"].get("eat", 0.0)
        p_eat_cf = rep["counterfactual_memory"]["verb_probabilities"].get("eat", 0.0)
        if p_eat_real < p_eat_ablated or p_eat_real < p_eat_cf:
            causal_direction_satisfied = True

    criteria = {
        "samples_unknown_object": sampled_unknown,
        "experiences_physical_consequence": real_consequence,
        "writes_self_generated_engram": engram_formed,
        "retrieves_memory_later": memory_retrieved,
        "causal_direction_confirmed": causal_direction_satisfied,
        "achieves_positive_homeostatic_outcome": positive_outcome,
    }
    gate_passed = all(criteria.values())
    return gate_passed, criteria


def run_canonical_acceptance_trace(
    childes_brain: MochiCausalBrain,
    results_dir: str | Path = "research/results/mvp-0.7b",
    seed: int = 42,
    dynamics: str = "legacy",
) -> Dict[str, Any]:
    """Execute the deterministic cold-start acceptance scenario using MochiCausalBrain with causal replay."""
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)

    world = ToyWorld(seed=seed, dynamics=dynamics)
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

    # Creature starts hungry (0.75) and curious (0.60)
    world.body_state = BodyState(energy=0.5, hunger=0.75, fatigue=0.1, curiosity=0.60)

    # Attach empty memory bank
    bank = EngramMemoryBank(capacity=20)
    childes_brain.attach_memory_bank(bank)
    childes_brain.reset(seed=seed)

    assert isinstance(childes_brain, MochiCausalBrain), "Controller MUST be MochiCausalBrain!"
    assert len(bank) == 0, "Initial memory bank MUST be empty!"

    events: List[Dict[str, Any]] = []
    causal_replays: Dict[str, Any] = {}
    rejection_engram_id: Optional[str] = None
    # The obstacle is the unknown-edibility sample; the berry is visible food.
    unknown_sample_target_ids = {"yellow_square_rock"}

    working_state = WorkingInteractionState()
    raw_obs = world.get_observation()
    obs = Observation(
        body_state=raw_obs.body_state,
        perceived_entities=raw_obs.perceived_entities,
        attended_target_id=raw_obs.attended_target_id,
        tick=raw_obs.tick,
        working_state=working_state,
    )

    # Phase 1: Cold start exploration (8 steps)
    phase_1_steps = 8
    for step in range(phase_1_steps):
        prev_obs = obs
        body_before = obs.body_state.to_dict()

        probs_info = childes_brain.get_action_probabilities(obs)
        action = childes_brain.decide(obs)
        telemetry = childes_brain.get_last_selection_telemetry()
        mem_state = childes_brain.get_last_memory_state() or {}
        retrieved = mem_state.get("engrams_retrieved", [])

        # Post-rejection causal replay test: fires once on the first decision
        # after the rejection engram exists, and replays exactly that engram.
        if (
            rejection_engram_id is not None
            and "post_rejection_replay" not in causal_replays
        ):
            real_mem = [e for e in bank.engrams if e.id == rejection_engram_id]
            if real_mem:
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

                causal_replays["post_rejection_replay"] = {
                    "tick": world.tick,
                    "description": "Post-rejection decision replay on identical state",
                    "real_memory": replay_real,
                    "memory_ablated": replay_ablated,
                    "counterfactual_memory": replay_cf,
                }

        # Step simulation with working-state evolution
        obs, outcome, deltas, working_state = step_world_with_working_state(
            world=world,
            current_obs=prev_obs,
            action=action,
            current_working=working_state,
        )

        # Process experience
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
        if wrote_mem and engram is not None and outcome.status == ActionStatus.REJECTED_NOT_EDIBLE:
            if rejection_engram_id is None:
                rejection_engram_id = engram.id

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
                }
                for e in prev_obs.perceived_entities
            ],
            "working_state": working_state.to_dict(),
            "memories_retrieved": [m["id"] for m in retrieved],
            "verb_probabilities": probs_info.get("verb_probabilities", {}),
            "valid_verb_mask": probs_info.get("valid_verb_mask", {}),
            "post_mask_verb_probabilities": probs_info.get("post_mask_verb_probabilities", {}),
            "exploration_fired": telemetry.get("exploration_fired", False) if telemetry else False,
            "exploration_probability": round(telemetry.get("exploration_probability", 0.0), 4) if telemetry else 0.0,
            "proposed_action": {"verb": action.verb.value, "target_id": action.target_id},
            "executed_action": {"verb": outcome.executed_action.verb.value, "target_id": outcome.executed_action.target_id},
            "status": outcome.status.value,
            "nutrition_gained": outcome.nutrition_gained,
            "reward": outcome.reward,
            "memory_written": engram.id if wrote_mem and engram else None,
        }
        events.append(event)

    # Phase 2: Perceptual Generalization to Novel Instances
    world.creature_pos = Vec2D(10.0, 10.0)
    world.creature_heading = 0.0
    world.entities.clear()
    world.body_state = BodyState(energy=0.5, hunger=0.75, fatigue=0.1, curiosity=0.4)

    # Spawn novel instances with identical observable appearance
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

    working_state_2 = WorkingInteractionState()
    raw_obs_2 = world.get_observation()
    obs = Observation(
        body_state=raw_obs_2.body_state,
        perceived_entities=raw_obs_2.perceived_entities,
        attended_target_id=raw_obs_2.attended_target_id,
        tick=raw_obs_2.tick,
        working_state=working_state_2,
    )

    phase_2_steps = 5
    for step in range(phase_2_steps):
        prev_obs = obs
        body_before = obs.body_state.to_dict()

        probs_info = childes_brain.get_action_probabilities(obs)
        action = childes_brain.decide(obs)
        telemetry = childes_brain.get_last_selection_telemetry()
        mem_state = childes_brain.get_last_memory_state() or {}
        retrieved = mem_state.get("engrams_retrieved", [])

        # Phase 2 Replay check
        if step == 0 and "phase_2_start_replay" not in causal_replays:
            real_mems = list(bank.engrams)
            replay_real = childes_brain.get_action_probabilities(obs, explicit_memories=real_mems)
            replay_ablated = childes_brain.get_action_probabilities(obs, force_disable_memory=True)
            causal_replays["phase_2_start_replay"] = {
                "tick": world.tick,
                "description": "Perceptual generalization initial decision replay on novel instances",
                "real_memory": replay_real,
                "memory_ablated": replay_ablated,
            }

        obs, outcome, deltas, working_state_2 = step_world_with_working_state(
            world=world,
            current_obs=prev_obs,
            action=action,
            current_working=working_state_2,
        )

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
                }
                for e in prev_obs.perceived_entities
            ],
            "working_state": working_state_2.to_dict(),
            "memories_retrieved": [m["id"] for m in retrieved],
            "verb_probabilities": probs_info.get("verb_probabilities", {}),
            "valid_verb_mask": probs_info.get("valid_verb_mask", {}),
            "post_mask_verb_probabilities": probs_info.get("post_mask_verb_probabilities", {}),
            "exploration_fired": telemetry.get("exploration_fired", False) if telemetry else False,
            "exploration_probability": round(telemetry.get("exploration_probability", 0.0), 4) if telemetry else 0.0,
            "proposed_action": {"verb": action.verb.value, "target_id": action.target_id},
            "executed_action": {"verb": outcome.executed_action.verb.value, "target_id": outcome.executed_action.target_id},
            "status": outcome.status.value,
            "nutrition_gained": outcome.nutrition_gained,
            "reward": outcome.reward,
            "memory_written": engram.id if wrote_mem and engram else None,
        }
        events.append(event)

    # Evaluate the 6 Learned-Mochling Acceptance Criteria
    gate_passed, criteria = evaluate_acceptance_criteria(events, causal_replays, unknown_sample_target_ids)

    report = {
        "gate_passed": gate_passed,
        "criteria": criteria,
        "metadata": {
            "controller_type": "MochiCausalBrain",
            "ancestor_model_name": childes_brain.model_name,
            "ancestor_hash": childes_brain.get_ancestor_hash(),
            "trainable_parameters": childes_brain.trainable_parameter_count(),
            "initial_memory_count": 0,
            "seed": seed,
            "world_dynamics": dynamics,
        },
        "total_nutrition_gained": sum(e["nutrition_gained"] for e in events),
        "total_engrams_written": len(bank),
        "events": events,
        "causal_replays": causal_replays,
    }

    trace_json_path = res_path / "learned_mochling_trace.json"
    with open(trace_json_path, "w") as f:
        json.dump(report, f, indent=2)

    # Render markdown summary
    trace_md_path = res_path / "learned_mochling_trace.md"
    # The legacy profile keeps the historical MVP-0.7b title so regeneration
    # of the frozen 0.7b evidence stays byte-identical; other dynamics
    # profiles are labelled with their own profile name.
    if dynamics == "legacy":
        trace_title = "MVP-0.7b Learned Mochling Acceptance Trace"
    else:
        trace_title = f"MVP Learned Mochling Acceptance Trace (world dynamics: {dynamics})"
    with open(trace_md_path, "w") as f:
        f.write(f"# {trace_title}\n\n")
        f.write(f"**Gate Status:** {'PASSED' if gate_passed else 'FAILED'}\n\n")
        f.write("### Acceptance Criteria\n")
        for crit, val in report["criteria"].items():
            f.write(f"- [{'x' if val else ' '}] {crit}\n")
        f.write("\n### Step-by-Step Trajectory\n\n")
        f.write("| Tick | Phase | Proposed Action | Status | Working State | Nutrition | Hunger | Memory Written | Retrieved |\n")
        f.write("|------|-------|-----------------|--------|---------------|-----------|--------|----------------|-----------|\n")
        for e in events:
            act_str = f"{e['proposed_action']['verb'].upper()} ({e['proposed_action']['target_id']})"
            ws_str = f"recent_look={e['working_state']['recently_inspected']}, contact={e['working_state']['contact_state']}"
            f.write(f"| {e['tick']} | {e['phase']} | {act_str} | {e['status']} | {ws_str} | {e['nutrition_gained']:.2f} | {e['hunger_after']:.3f} | {e['memory_written'] or '-'} | {', '.join(e['memories_retrieved']) or '-'} |\n")

    print(f"\nAcceptance Gate Passed: {gate_passed}")
    return report


def run_complete_mvp07b_pipeline() -> Dict[str, Any]:
    """Execute the end-to-end MVP-0.7b pipeline."""
    print("================================================================================")
    print("STARTING MVP-0.7b PIPELINE: Working Interaction State & Bounded Exploration")
    print("================================================================================")

    # 1. Dataset Generation
    train_samples, val_samples, suite = prepare_mvp07b_datasets()

    # 2. Model Training
    models = train_mvp07b_models(train_samples, val_samples)

    # 3. Offline Holdout Evaluations
    holdout_reports = evaluate_offline_holdouts(models, suite)

    # 4. Closed-Loop Evaluations (10 seeds)
    cl_results = evaluate_closed_loop_comparison(models)

    # 5. Cold-Start Acceptance Gate Trace
    acceptance_report = run_canonical_acceptance_trace(models["childes"])

    print("\n================================================================================")
    print("MVP-0.7b PIPELINE COMPLETE")
    print(f"Gate Decision: {'PASSED' if acceptance_report['gate_passed'] else 'FAILED'}")
    print("================================================================================")

    return {
        "holdout_reports": holdout_reports,
        "closed_loop_results": cl_results,
        "acceptance_report": acceptance_report,
    }


if __name__ == "__main__":
    run_complete_mvp07b_pipeline()
