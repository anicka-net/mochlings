"""Unit and integration tests for MVP-0.6 sensorimotor grounding."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import GPT2Config

from mochi.actions.schema import ActionStatus, ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.grounding.baselines import SimpleMLPController
from mochi.grounding.closed_loop import ClosedLoopEvaluator
from mochi.grounding.dataset import (
    GroundingSample,
    ProceduralDatasetGenerator,
    compute_dataset_statistics,
)
from mochi.grounding.evaluation import GroundingEvaluator, evaluate_pointer_baselines
from mochi.grounding.teacher import (
    InformationLimitedTeacher,
    InformationLimitedTeacherBrain,
)
from mochi.grounding.trainer import SensorimotorTrainer
from mochi.memory.bank import EngramMemoryBank
from mochi.perception.observation import Observation, PerceivedEntity


def get_tiny_test_brain(seed: int = 42) -> MochiCausalBrain:
    """Helper creating a lightweight 2-layer causal brain for instant CI testing."""
    cfg = GPT2Config(
        vocab_size=200,
        n_positions=128,
        n_embd=64,
        n_layer=2,
        n_head=2,
        bos_token_id=0,
        eos_token_id=0,
    )
    return MochiCausalBrain(config=cfg, max_entities=8, device="cpu", seed=seed)


def test_information_limited_teacher_policy():
    """Verify teacher policy acts appropriately on observable information and body state."""
    teacher = InformationLimitedTeacher(hunger_threshold=0.35, fatigue_threshold=0.85)

    generator = ProceduralDatasetGenerator(seed=42)
    ent_useful = generator._make_entity("berry_1", ShapeType.CIRCLE, ColorType.RED, 0.5, 0.0)
    mem_useful = generator._make_engram(ent_useful, "useful", "eng_1")

    # 1. Hungry + Known useful entity in reach -> EAT
    obs_hungry = Observation(
        body_state=BodyState(energy=0.3, hunger=0.9, fatigue=0.1),
        perceived_entities=[ent_useful],
    )
    action, _ = teacher.decide(obs_hungry, [mem_useful])
    assert action.verb == ActionVerb.EAT
    assert action.target_id == "berry_1"

    # 2. Hungry + Known useful entity far -> APPROACH
    ent_far = generator._make_entity("berry_far", ShapeType.CIRCLE, ColorType.RED, 2.5, 0.0)
    obs_hungry_far = Observation(
        body_state=BodyState(energy=0.3, hunger=0.9, fatigue=0.1),
        perceived_entities=[ent_far],
    )
    action, _ = teacher.decide(obs_hungry_far, [mem_useful])
    assert action.verb == ActionVerb.APPROACH
    assert action.target_id == "berry_far"

    # 3. Severe Fatigue -> WAIT regardless of hunger
    obs_fatigued = Observation(
        body_state=BodyState(energy=0.2, hunger=0.9, fatigue=0.95),
        perceived_entities=[ent_useful],
    )
    action, _ = teacher.decide(obs_fatigued, [mem_useful])
    assert action.verb == ActionVerb.WAIT
    assert action.target_id is None

    # 4. Hungry + Harmful entity only -> RETREAT
    ent_harm = generator._make_entity("poison_1", ShapeType.SQUARE, ColorType.GREEN, 0.8, 0.0)
    mem_harm = generator._make_engram(ent_harm, "harmful", "eng_harm")
    obs_harm = Observation(
        body_state=BodyState(energy=0.4, hunger=0.8, fatigue=0.1),
        perceived_entities=[ent_harm],
    )
    action, _ = teacher.decide(obs_harm, [mem_harm])
    assert action.verb == ActionVerb.RETREAT
    assert action.target_id == "poison_1"


def test_procedural_dataset_generation_and_statistics(tmp_path: Path):
    """Verify dataset suite generation, slot distance-sorting, and statistics."""
    generator = ProceduralDatasetGenerator(seed=123)
    paths = generator.generate_benchmark_suite(tmp_path, num_train=30, num_eval=12)

    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "val.jsonl").exists()
    assert (tmp_path / "test.jsonl").exists()
    assert (tmp_path / "manifest.json").exists()

    samples = generator.load_jsonl(paths["train"])
    assert len(samples) >= 30

    stats = compute_dataset_statistics(samples)
    assert stats["total_samples"] == len(samples)
    assert "verb_distribution" in stats
    assert "family_distribution" in stats

    # Verify that target_slot correctly maps to distance-sorted slot
    for s in samples:
        if s.target_id is not None:
            sorted_e = sorted(s.observation.perceived_entities, key=lambda e: e.distance)
            matching_idx = next(i for i, e in enumerate(sorted_e) if e.id == s.target_id)
            assert s.target_slot == matching_idx + 1
        else:
            assert s.target_slot == 0


@pytest.mark.parametrize("verb,status", [
    ("approach", "success"), ("look", "success"), ("eat", "rejected_out_of_range"),
])
def test_teacher_does_not_infer_edibility_from_non_consumption(verb, status):
    generator = ProceduralDatasetGenerator(seed=42)
    entity = generator._make_entity("candidate", ShapeType.CIRCLE, ColorType.RED, 0.5, 0.0)
    observation = Observation(
        body_state=BodyState(energy=0.4, hunger=0.8, fatigue=0.1),
        perceived_entities=[entity],
    )
    neutral = generator._make_engram(entity, "neutral", "neutral")
    neutral.content.action_verb = verb
    neutral.content.outcome_delta["status"] = status
    neutral.metadata.strength = 1.0
    useful = generator._make_engram(entity, "useful", "useful")
    teacher = InformationLimitedTeacher()

    unknown, _ = teacher.decide(observation, [neutral])
    assert unknown.verb == ActionVerb.APPROACH
    known, _ = teacher.decide(observation, [neutral, useful])
    assert known.verb == ActionVerb.EAT


def test_ancestor_freezing_and_bitwise_invariance():
    """CRITICAL INVARIANT TEST:
    Verify that 100% of ancestral causal Transformer parameters are frozen,
    and verify bitwise tensor equality before and after training step.
    """
    brain = get_tiny_test_brain(seed=42)
    trainer = SensorimotorTrainer(brain=brain, lr=1e-3)

    # 1. Assert requires_grad is False on all ancestral parameters
    for name, p in brain.model.named_parameters():
        assert not p.requires_grad, f"Parameter '{name}' should be frozen!"

    # 2. Assert bridge parameters have requires_grad == True
    for p in trainer.trainable_params:
        assert p.requires_grad

    # 3. Create dummy batch and run training step
    generator = ProceduralDatasetGenerator(seed=42)
    samples = generator.generate_curriculum_split(4, split_name="train", seed=42)
    step_metrics = trainer.train_step(samples)

    assert "loss" in step_metrics
    assert step_metrics["loss"] > 0.0

    # 4. Verify bitwise tensor invariance
    assert trainer.verify_backbone_unchanged() is True


def test_checkpoint_saving_and_mismatch_rejection(tmp_path: Path):
    """Verify lightweight bridge checkpointing and ancestor mismatch guards."""
    brain = get_tiny_test_brain(seed=42)
    trainer = SensorimotorTrainer(brain=brain)

    ckpt_file = tmp_path / "test_bridge.pt"
    trainer.save_bridge_checkpoint(ckpt_file, extra_meta={"run": "ci_test"})
    assert ckpt_file.exists()

    # File size should be small (bridge weights only, ~tens to hundreds of KB, not tens of MB)
    assert ckpt_file.stat().st_size < 1_000_000

    # Clean load into identical brain
    new_brain = get_tiny_test_brain(seed=99)
    new_trainer = SensorimotorTrainer(brain=new_brain)
    new_trainer.load_bridge_checkpoint(ckpt_file)

    # Mismatch guard: if checkpoint claims a different ancestor model, reject loudly
    saved_state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    saved_state["ancestor_model_name"] = "some-other-incompatible-model"
    corrupted_ckpt = tmp_path / "corrupted_bridge.pt"
    torch.save(saved_state, corrupted_ckpt)

    strict_brain = get_tiny_test_brain()
    strict_brain.model_name = "specific-ancestor-name"
    strict_trainer = SensorimotorTrainer(brain=strict_brain)
    with pytest.raises(ValueError, match="CRITICAL MISMATCH"):
        strict_trainer.load_bridge_checkpoint(corrupted_ckpt)


def test_simple_mlp_controller_baseline():
    """Verify SimpleMLPController trains, decides, and matches interface."""
    mlp = SimpleMLPController(max_entities=8, max_memories=4, hidden_dim=64, device="cpu", seed=42)
    assert mlp.parameter_count() > 1000

    generator = ProceduralDatasetGenerator(seed=42)
    samples = generator.generate_curriculum_split(12, split_name="train", seed=42)

    history = mlp.train_epochs(samples, epochs=2, batch_size=4)
    assert len(history) == 2

    eval_res = mlp.evaluate(samples)
    assert "action_acc" in eval_res
    assert 0.0 <= eval_res["action_acc"] <= 1.0

    action = mlp.decide(samples[0].observation)
    assert isinstance(action.verb, ActionVerb)


def test_speech_body_readout_checkpoint_migration_and_atomic_preflight(tmp_path):
    brain = get_tiny_test_brain()
    with torch.no_grad():
        brain.speech_body_query[2].weight.fill_(.1)
    path = tmp_path / "speech.pt"
    brain.save_bridge_checkpoint(path)
    loaded = get_tiny_test_brain()
    loaded.load_bridge_checkpoint(path)
    assert torch.equal(loaded.speech_body_query[2].weight, brain.speech_body_query[2].weight)
    state = torch.load(path, weights_only=True)
    state["speech_body_query"]["2.weight"] = torch.zeros(2, 2)
    bad = tmp_path / "bad.pt"
    torch.save(state, bad)
    before = {key: value.clone() for key, value in loaded.state_dict().items()}
    with pytest.raises(ValueError, match="speech_body_query"):
        loaded.load_bridge_checkpoint(bad)
    assert all(torch.equal(value, before[key]) for key, value in loaded.state_dict().items())
    state.pop("speech_body_query")
    legacy = tmp_path / "legacy.pt"
    torch.save(state, legacy)
    loaded.load_bridge_checkpoint(legacy)
    assert torch.count_nonzero(loaded.speech_body_query[2].weight) == 0
    matrix = torch.randn(brain.d_model, 4)
    state["speech_body_query"] = {"weight": matrix}
    torch.save(state, legacy)
    loaded.load_bridge_checkpoint(legacy)
    body = torch.tensor([[.2, .8, .1, .5]])
    assert torch.allclose(loaded.speech_body_query(body), body @ matrix.T, atol=1e-6)


def test_shortcut_and_leakage_invariance():
    """Verify evaluator detects that model is invariant to hidden simulator fields and entity order."""
    brain = get_tiny_test_brain(seed=42)
    evaluator = GroundingEvaluator(device="cpu")

    generator = ProceduralDatasetGenerator(seed=42)
    samples = generator.generate_curriculum_split(12, split_name="test", seed=42)

    inv = evaluator.evaluate_shortcut_invariance(brain, samples)
    # Simulator hidden affordances (is_edible, etc.) MUST have 100% invariance
    assert inv["hidden_affordance_invariance"] == 1.0


def test_closed_loop_evaluator_smoke():
    """Verify ClosedLoopEvaluator runs episodes in ToyWorld and computes metrics."""
    brain = get_tiny_test_brain(seed=42)
    evaluator = ClosedLoopEvaluator(episodes=2, max_steps_per_episode=10, base_seed=10)
    metrics = evaluator.evaluate_controller(brain, controller_name="TinyBrainSmoke")

    assert metrics["episodes_run"] == 2
    assert "survival_rate" in metrics
    assert "avg_reward_per_episode" in metrics
    assert "invalid_action_rate" in metrics
    assert "avg_cpu_decision_latency_ms" in metrics


def test_pointer_baselines_and_slot_imbalance():
    """Verify pointer baselines detect target slot imbalances and trivial floors."""
    generator = ProceduralDatasetGenerator(seed=42)
    samples = generator.generate_curriculum_split(30, split_name="eval_test", seed=42)

    baselines = evaluate_pointer_baselines(samples)
    assert "always_slot_1" in baselines
    assert "nearest_entity" in baselines
    assert "null_aware_nearest" in baselines
    assert "slot_distribution" in baselines
    assert baselines["total_samples"] == 30
    assert 0.0 <= baselines["always_slot_1"] <= 1.0


def test_paired_memory_causality_analysis():
    """Verify paired memory evaluation executes 4 conditions and computes change rates."""
    brain = get_tiny_test_brain(seed=42)
    evaluator = GroundingEvaluator(device="cpu")

    generator = ProceduralDatasetGenerator(seed=42)
    samples = generator.generate_curriculum_split(18, split_name="mem_test", seed=42)

    res = evaluator.evaluate_paired_memory_causality(brain, samples)
    assert "all_memory_samples" in res
    assert "memory_conditioned_only" in res
    assert "counterfactual_only" in res

    all_mem = res["all_memory_samples"]
    if all_mem["sample_count"] > 0:
        assert "verb_change_rate_no_mem" in all_mem
        assert "verb_change_rate_inverted" in all_mem
        assert "probability_ordering_strict_rate" in all_mem
        assert "mean_p_target_verb_correct" in all_mem


def test_graded_body_sweeps():
    """Verify continuous fatigue and hunger sweeps execute properly on GroundingEvaluator."""
    brain = get_tiny_test_brain(seed=42)
    evaluator = GroundingEvaluator(device="cpu")

    generator = ProceduralDatasetGenerator(seed=42)
    samples = generator.generate_curriculum_split(18, split_name="sweep_test", seed=42)

    sweeps = evaluator.evaluate_graded_body_sweeps(brain, samples)
    assert "fatigue_sweep" in sweeps
    assert "hunger_sweep" in sweeps

    fatigue_res = sweeps["fatigue_sweep"]
    assert "0.0" in fatigue_res["sweep"]
    assert "0.95" in fatigue_res["sweep"]
    assert "mean_p_wait" in fatigue_res["sweep"]["0.95"]


def test_information_limited_teacher_exploratory_sampling():
    """Verify teacher uses bounded exploratory sampling (inspect -> sample) to break infinite LOOK loop."""
    teacher = InformationLimitedTeacher(hunger_threshold=0.35, eating_range=1.0)
    teacher.reset()

    # Create unknown entity at contact
    unknown_ent = PerceivedEntity(
        id="unknown_berry_1",
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        entity_type=EntityType.FOOD,
        rel_x=0.1,
        rel_y=0.0,
        distance=0.1,
        is_edible=True,
        is_movable=False,
        is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.4, hunger=0.8, fatigue=0.1),
        perceived_entities=[unknown_ent],
    )

    # Tick 1: Hungry + Unknown at contact + uninspected -> First encounter inspects (LOOK)
    action1, meta1 = teacher.decide(obs, memories=[])
    assert action1.verb == ActionVerb.LOOK
    assert action1.target_id == "unknown_berry_1"
    assert meta1["reason"] == "unknown_entity_inspect"

    # Tick 2: Hungry + Unknown at contact + recently inspected -> Takes cautious exploratory sample (EAT)
    from mochi.perception.working_state import update_working_state
    working = update_working_state(
        current=obs.working_state,
        proposed_action=action1,
        executed_action=action1,
        outcome_status=ActionStatus.SUCCESS,
        target_entity=unknown_ent,
        is_at_contact=True,
    )
    obs2 = Observation(
        body_state=BodyState(energy=0.4, hunger=0.8, fatigue=0.1),
        perceived_entities=[unknown_ent],
        working_state=working,
    )
    action2, meta2 = teacher.decide(obs2, memories=[])
    assert action2.verb == ActionVerb.EAT
    assert action2.target_id == "unknown_berry_1"
    assert meta2["reason"] == "exploratory_sample"


def test_closed_loop_memory_formation():
    """Verify ClosedLoopEvaluator writes engrams upon physiological deltas and tracks retrievals."""
    teacher_brain = InformationLimitedTeacherBrain()
    evaluator = ClosedLoopEvaluator(episodes=2, max_steps_per_episode=35, base_seed=42)
    metrics = evaluator.evaluate_controller(
        teacher_brain, controller_name="TeacherClosedLoop", attach_memory_bank=True
    )

    assert metrics["episodes_run"] == 2
    assert metrics["total_memories_written"] > 0
    assert metrics["avg_memories_formed"] > 0.0
    assert "total_memories_retrieved" in metrics

