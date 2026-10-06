"""Regression tests for the metric-honesty and code-integrity review fixes.

Covers:
- logging schema introspection (missing Optional import)
- transformer fallback target selection (nearest, not insertion order)
- shared contact-threshold constant across validator/selector
- boundary generator angle parameter honored
- rollout collection restores the brain's own memory bank
- closed-loop exploratory_competence is not vacuous (entity ids vs engram ids)
- closed-loop causal_memory_use requires a real vs ablated comparison
- MVP-0.7b acceptance gate rejects greedy-eater / null-memory shortcuts
- evaluation sweeps preserve working_state through body overrides
- SimpleMLP harmful-memory gate receives outcome data
- stamped result caches refuse stale entries
"""

from __future__ import annotations

import json
import math
import typing
from pathlib import Path

import pytest
import torch

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.actions.validator import (
    ActionValidator,
    DEFAULT_CONTACT_THRESHOLD,
)
from mochi.brain.base import BrainInterface
from mochi.brain.selection import OrganismActionSelector, compute_valid_action_mask
from mochi.brain.transformer import MochiTransformerBrain
from mochi.checkpoints import (
    load_stamped_result,
    metrics_provenance_stamp,
    save_stamped_result,
)
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.experiments.mvp07b_pipeline import evaluate_acceptance_criteria
from mochi.grounding.baselines import SimpleMLPController
from mochi.grounding.closed_loop import ClosedLoopEvaluator
from mochi.grounding.dataset import GroundingSample
from mochi.grounding.evaluation import GroundingEvaluator
from mochi.grounding.rollout import BoundaryStateGenerator, RolloutCollector
from mochi.logging.schema import StepRecord
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import (
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
)
from mochi.perception.observation import Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState
from mochi.sim.world import ToyWorld


# ---------------------------------------------------------------------------
# Phase 1: mechanical fixes
# ---------------------------------------------------------------------------


def test_step_record_type_hints_resolve():
    """Optional was used but never imported in logging/schema.py (PEP 563 hid it)."""
    hints = typing.get_type_hints(StepRecord)
    assert hints["memory_state"] == typing.Optional[typing.Dict[str, typing.Any]]


def test_transformer_fallback_targets_nearest_entity():
    """Fallback target for targeting verbs must be nearest, not insertion order."""
    brain = MochiTransformerBrain(seed=7)

    near = PerceivedEntity(
        id="near_obj", shape=ShapeType.CIRCLE, color=ColorType.RED,
        entity_type=EntityType.FOOD, rel_x=1.0, rel_y=0.0, distance=1.0,
        is_edible=True, is_movable=True, is_inspectable=True,
    )
    far = PerceivedEntity(
        id="far_obj", shape=ShapeType.STAR, color=ColorType.BLUE,
        entity_type=EntityType.TOY, rel_x=3.0, rel_y=0.0, distance=3.0,
        is_edible=False, is_movable=True, is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[far, near],  # nearest is second in the list
    )

    verb_logits = torch.zeros(1, len(brain.verb_list))
    verb_logits[0, brain.verb_list.index(ActionVerb.APPROACH)] = 10.0
    target_logits = torch.zeros(1, 1 + brain.max_entities)  # argmax -> null target

    captured = {}

    def fake_forward(batch):
        captured["slots"] = batch.slot_to_entity_id[0]
        return verb_logits, target_logits

    brain.forward = fake_forward  # type: ignore[method-assign]
    action = brain.decide(obs)

    assert action.verb == ActionVerb.APPROACH
    assert action.target_id == "near_obj"


def test_contact_threshold_constant_shared():
    """Validator, verb mask, and selector must agree on one contact threshold."""
    assert DEFAULT_CONTACT_THRESHOLD == 0.25

    import inspect

    validator_default = inspect.signature(ActionValidator.validate_and_clamp).parameters["contact_threshold"].default
    mask_default = inspect.signature(compute_valid_action_mask).parameters["contact_threshold"].default
    selector_default = inspect.signature(OrganismActionSelector.__init__).parameters["contact_threshold"].default

    assert validator_default is DEFAULT_CONTACT_THRESHOLD
    assert mask_default is DEFAULT_CONTACT_THRESHOLD
    assert selector_default is DEFAULT_CONTACT_THRESHOLD


def test_boundary_generator_honors_angle_parameter():
    gen = BoundaryStateGenerator(seed=1)
    ent = gen._make_perceived_entity("e1", ShapeType.CIRCLE, ColorType.RED, dist=2.0, angle=math.pi / 2)
    assert ent.rel_x == pytest.approx(0.0, abs=1e-3)
    assert ent.rel_y == pytest.approx(2.0, abs=1e-3)
    assert ent.distance == pytest.approx(2.0)


def test_rollout_collection_restores_prior_memory_bank():
    mlp = SimpleMLPController(device="cpu", seed=42)
    own_bank = EngramMemoryBank(capacity=7)
    mlp.attach_memory_bank(own_bank)

    collector = RolloutCollector(base_seed=987)
    collector.collect_rollout_states(mlp, episodes=1, max_steps=2)

    assert mlp.memory_bank is own_bank
    assert len(mlp.memory_bank) >= 0


# ---------------------------------------------------------------------------
# Closed-loop metric honesty
# ---------------------------------------------------------------------------


class ScriptedBrain(BrainInterface):
    """Deterministic scripted controller for closed-loop metric tests."""

    def __init__(self, actions):
        self.actions = list(actions)
        self._idx = 0
        self.memory_bank = None
        self._retrieved_state = None
        self._prob_real = None
        self._prob_abl = None

    def attach_memory_bank(self, bank):
        self.memory_bank = bank

    def set_memory_state(self, retrieved, prob_real=None, prob_abl=None):
        self._retrieved_state = retrieved
        self._prob_real = prob_real
        self._prob_abl = prob_abl

    def reset(self, seed=None):
        self._idx = 0

    def decide(self, observation):
        action = self.actions[min(self._idx, len(self.actions) - 1)]
        self._idx += 1
        return action

    def get_last_memory_state(self):
        return {"engrams_retrieved": list(self._retrieved_state)} if self._retrieved_state else {"engrams_retrieved": []}

    def get_action_probabilities(self, observation, explicit_memories=None, force_disable_memory=False, **kwargs):
        if force_disable_memory:
            return self._prob_abl
        return self._prob_real


def test_exploratory_competence_not_vacuous():
    """EAT/LOOK on an already-memorized target must NOT count as exploration.

    Sequence: PUSH the obstacle (rejected, writes an engram about it), then
    EAT the same obstacle. The EAT targets an entity with a written memory, so
    exploratory_competence must be 0.0 (the pre-fix code scored it 1.0 by
    comparing entity ids against engram ids).
    """
    brain = ScriptedBrain([
        Action(ActionVerb.PUSH, target_id="obs_1"),
        Action(ActionVerb.EAT, target_id="obs_1"),
        Action(ActionVerb.WAIT),
    ])
    evaluator = ClosedLoopEvaluator(episodes=1, max_steps_per_episode=3, base_seed=5)
    metrics = evaluator.evaluate_controller(brain, "scripted_memorized", attach_memory_bank=True)

    assert metrics["exploratory_competence_rate"] == 0.0

    # Positive control: acting on an un-memorized entity does count.
    brain2 = ScriptedBrain([
        Action(ActionVerb.EAT, target_id="food_1"),
        Action(ActionVerb.WAIT),
    ])
    metrics2 = ClosedLoopEvaluator(episodes=1, max_steps_per_episode=2, base_seed=5).evaluate_controller(
        brain2, "scripted_novel", attach_memory_bank=True
    )
    assert metrics2["exploratory_competence_rate"] == 1.0


def test_causal_memory_use_requires_ablated_comparison():
    """A memory-blind network must not score causal_memory_use.

    The retrieved self-generated memory is positive (nutrition > 0), and the
    real and ablated probability snapshots are identical. The pre-fix code
    counted this as directional whenever the real selected verb was eat.
    """
    prob = {
        "verb_probabilities": {"eat": 0.5, "approach": 0.1, "wait": 0.2, "look": 0.1, "retreat": 0.05, "push": 0.05},
        "post_mask_verb_probabilities": {"eat": 0.5, "approach": 0.1, "wait": 0.2, "look": 0.1, "retreat": 0.05, "push": 0.05},
        "selected_verb": "eat",
        "selected_target_id": "food_1",
        "target_probabilities": [0.1, 0.6, 0.3],
    }
    brain = ScriptedBrain([
        Action(ActionVerb.PUSH, target_id="obs_1"),  # writes eng_00000000
        Action(ActionVerb.WAIT),
        Action(ActionVerb.WAIT),
    ])
    brain.set_memory_state(
        retrieved=[{
            "id": "eng_00000000",
            "sim": 0.95,
            "outcome": {"nutrition_gained": 0.45, "reward": 1.9, "status": "success"},
        }],
        prob_real=prob,
        prob_abl=dict(prob),
    )

    evaluator = ClosedLoopEvaluator(episodes=1, max_steps_per_episode=3, base_seed=5)
    metrics = evaluator.evaluate_controller(brain, "null_memory_effect", attach_memory_bank=True)

    assert metrics["causal_memory_use_rate"] == 0.0

    # Positive control: a genuine probability rise over the ablated condition counts.
    prob_real = dict(prob)
    prob_real["verb_probabilities"] = dict(prob["verb_probabilities"])
    prob_real["verb_probabilities"]["eat"] = 0.6
    prob_real["post_mask_verb_probabilities"] = dict(prob_real["verb_probabilities"])

    brain2 = ScriptedBrain([
        Action(ActionVerb.PUSH, target_id="obs_1"),
        Action(ActionVerb.WAIT),
        Action(ActionVerb.WAIT),
    ])
    brain2.set_memory_state(
        retrieved=[{
            "id": "eng_00000000",
            "sim": 0.95,
            "outcome": {"nutrition_gained": 0.45, "reward": 1.9, "status": "success"},
        }],
        prob_real=prob_real,
        prob_abl=prob,
    )
    metrics2 = evaluator.evaluate_controller(brain2, "real_memory_effect", attach_memory_bank=True)
    assert metrics2["causal_memory_use_rate"] == 1.0


# ---------------------------------------------------------------------------
# MVP-0.7b acceptance gate
# ---------------------------------------------------------------------------


def _event(verb, target, status, nutrition=0.0, memory=None, retrieved=None):
    return {
        "proposed_action": {"verb": verb, "target_id": target},
        "status": status,
        "nutrition_gained": nutrition,
        "memory_written": memory,
        "memories_retrieved": retrieved or [],
    }


def test_gate_rejects_greedy_visible_food_eater():
    """Eating only the visible berry must fail sampling and consequence criteria."""
    events = [
        _event("approach", "red_circle_berry", "success"),
        _event("eat", "red_circle_berry", "success", nutrition=0.45, memory="eng_1"),
        _event("eat", "red_circle_berry", "success", nutrition=0.45, memory="eng_2", retrieved=["eng_1"]),
    ]
    replays = {}
    gate, crit = evaluate_acceptance_criteria(events, replays, {"yellow_square_rock"})
    assert crit["samples_unknown_object"] is False
    assert crit["experiences_physical_consequence"] is False
    assert gate is False


def test_gate_requires_rejection_on_unknown_sample():
    events = [
        _event("eat", "yellow_square_rock", "rejected_not_edible", memory="eng_0"),
        _event("eat", "red_circle_berry", "success", nutrition=0.45, memory="eng_1", retrieved=["eng_0"]),
    ]
    replays = {
        "post_rejection_replay": {
            "real_memory": {"verb_probabilities": {"eat": 0.02}},
            "memory_ablated": {"verb_probabilities": {"eat": 0.36}},
            "counterfactual_memory": {"verb_probabilities": {"eat": 0.76}},
        }
    }
    gate, crit = evaluate_acceptance_criteria(events, replays, {"yellow_square_rock"})
    assert crit["samples_unknown_object"] is True
    assert crit["experiences_physical_consequence"] is True
    assert crit["causal_direction_confirmed"] is True
    assert gate is True


def test_gate_causal_direction_rejects_equality_null():
    """Identical probabilities (memory has no effect) must not satisfy the gate."""
    events = [
        _event("eat", "yellow_square_rock", "rejected_not_edible", memory="eng_0"),
        _event("eat", "red_circle_berry", "success", nutrition=0.45, memory="eng_1", retrieved=["eng_0"]),
    ]
    replays = {
        "post_rejection_replay": {
            "real_memory": {"verb_probabilities": {"eat": 0.30}},
            "memory_ablated": {"verb_probabilities": {"eat": 0.30}},
            "counterfactual_memory": {"verb_probabilities": {"eat": 0.30}},
        }
    }
    gate, crit = evaluate_acceptance_criteria(events, replays, {"yellow_square_rock"})
    assert crit["causal_direction_confirmed"] is False
    assert gate is False


# ---------------------------------------------------------------------------
# Evaluation sweeps
# ---------------------------------------------------------------------------


def test_body_override_preserves_working_state():
    """Overriding body state must not silently reset the interaction history."""
    working = WorkingInteractionState(
        last_action=ActionVerb.LOOK,
        last_target_shape=ShapeType.STAR,
        last_target_color=ColorType.BLUE,
        last_outcome_status=ActionStatus.SUCCESS,
        ticks_since_action=1,
        recently_inspected=True,
        contact_state=True,
    )
    ent = PerceivedEntity(
        id="e1", shape=ShapeType.STAR, color=ColorType.BLUE,
        entity_type=EntityType.TOY, rel_x=0.5, rel_y=0.0, distance=0.5,
        is_edible=False, is_movable=True, is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[ent],
        working_state=working,
    )
    sample = GroundingSample(
        sample_id="s1", curriculum_family="body_conditioned", world_seed=1,
        observation=obs, retrieved_memories=[],
        target_verb=ActionVerb.EAT, target_slot=1, target_id="e1", teacher_reason="",
    )

    model = SimpleMLPController(device="cpu", seed=1)
    captured = {}
    original_forward = model.forward

    def capturing_forward(body_vec, entity_features, working_vec, memory_features):
        captured["working_vec"] = working_vec.clone()
        return original_forward(body_vec, entity_features, working_vec, memory_features)

    model.forward = capturing_forward  # type: ignore[method-assign]

    evaluator = GroundingEvaluator(device="cpu")
    evaluator._predict_single_with_probs(
        model, sample, override_body=BodyState(energy=0.15, hunger=0.2, fatigue=0.98, curiosity=0.05)
    )

    assert captured["working_vec"][0].tolist() == pytest.approx(working.to_vector())


def test_simple_mlp_memory_state_includes_outcome():
    """The MLP harmful-memory gate reads 'outcome'; retrieval state must carry it."""
    ent = PerceivedEntity(
        id="e1", shape=ShapeType.SQUARE, color=ColorType.YELLOW,
        entity_type=EntityType.OBSTACLE, rel_x=0.5, rel_y=0.0, distance=0.5,
        is_edible=False, is_movable=False, is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[ent],
    )
    from mochi.memory.engram import build_perceptual_features, build_retrieval_key

    content = EngramContent(
        perceptual_features=build_perceptual_features(ent),
        body_state_before={"energy": 0.5, "hunger": 0.8, "fatigue": 0.1, "curiosity": 0.5},
        action_verb="eat",
        outcome_delta={"delta_energy": 0.0, "delta_hunger": 0.0, "reward": 0.0, "status": "rejected_not_edible"},
        target_id="e1",
    )
    engram = Engram.create(
        key=build_retrieval_key(obs, target_entity=ent),
        content=content,
        metadata=EngramMetadata(timestamp=0, salience=0.9, strength=1.0),
        engram_id="eng_test",
    )
    bank = EngramMemoryBank(capacity=4)
    bank.insert(engram)

    mlp = SimpleMLPController(device="cpu", seed=3)
    mlp.attach_memory_bank(bank)
    mlp.decide(obs)

    entries = mlp.last_memory_state["engrams_retrieved"]
    assert len(entries) == 1
    assert entries[0]["id"] == "eng_test"
    assert "outcome" in entries[0]
    assert entries[0]["outcome"].get("status") == "rejected_not_edible"


# ---------------------------------------------------------------------------
# Stamped result caches
# ---------------------------------------------------------------------------


def test_stamped_result_cache_round_trip_and_staleness(tmp_path):
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"checkpoint-bytes-v1")

    stamp_v1 = metrics_provenance_stamp([ckpt], model_key="childes", suite_sizes={"test": 150})
    result_path = tmp_path / "metrics.json"
    save_stamped_result(result_path, {"action_acc": 0.9}, stamp_v1)

    loaded = load_stamped_result(result_path, stamp_v1)
    assert loaded is not None
    assert loaded["action_acc"] == 0.9
    assert loaded["provenance"] == stamp_v1

    # Same checkpoint, different suite size -> stale.
    stamp_suite = metrics_provenance_stamp([ckpt], model_key="childes", suite_sizes={"test": 200})
    assert load_stamped_result(result_path, stamp_suite) is None

    # Same config, changed checkpoint bytes -> stale.
    ckpt.write_bytes(b"checkpoint-bytes-v2")
    stamp_v2_same_inputs = metrics_provenance_stamp([ckpt], model_key="childes", suite_sizes={"test": 150})
    assert load_stamped_result(result_path, stamp_v2_same_inputs) is None

    # Unstamped legacy file -> refused.
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"action_acc": 0.8}))
    assert load_stamped_result(legacy, stamp_v1) is None

    # Corrupt file -> refused, not crashed.
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json")
    assert load_stamped_result(corrupt, stamp_v1) is None


# ---------------------------------------------------------------------------
# Historical checkpoint loaders
# ---------------------------------------------------------------------------


def _mlp_historical_state(model: SimpleMLPController, layout: str) -> dict:
    """Build a synthetic historical MLP state dict from a current-schema model.

    layout '205': 5 verbs, working block present (drop PUSH columns only).
    layout '184': 5 verbs, no working block (drop PUSH columns and working).
    """
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    w = sd["backbone.0.weight"]
    working_start = 4 + model.max_entities * 11

    if layout == "184":
        w = torch.cat([w[:, :working_start], w[:, working_start + model.working_dim :]], dim=1)

    # Drop the PUSH column of each 24-dim memory chunk (local index 19).
    chunks = []
    for c in range(model.max_memories):
        start = (w.shape[1] - model.max_memories * 24) + c * 24
        chunks.append(w[:, start:start + 19])
        chunks.append(w[:, start + 20:start + 24])
    prefix = w[:, : w.shape[1] - model.max_memories * 24]
    sd["backbone.0.weight"] = torch.cat([prefix] + chunks, dim=1)

    sd["verb_head.weight"] = torch.cat(
        [sd["verb_head.weight"][:4], sd["verb_head.weight"][5:]], dim=0
    )
    sd["verb_head.bias"] = torch.cat([sd["verb_head.bias"][:4], sd["verb_head.bias"][5:]], dim=0)
    return sd


@pytest.mark.parametrize("layout", ["205", "184"])
def test_mlp_legacy_loader_migrates_both_layouts(tmp_path, layout):
    """Migrated historical weights must reproduce the current model on PUSH-free inputs."""
    reference = SimpleMLPController(device="cpu", seed=11)
    ref_sd = {k: v.clone() for k, v in reference.state_dict().items()}

    hist_path = tmp_path / f"hist_{layout}.pt"
    torch.save({"state_dict": _mlp_historical_state(reference, layout)}, hist_path)

    loaded = SimpleMLPController(device="cpu", seed=99)
    loaded.load_legacy_checkpoint(hist_path)

    # PUSH is sentinel-suppressed after migration.
    ent = PerceivedEntity(
        id="e1", shape=ShapeType.STAR, color=ColorType.GREEN,
        entity_type=EntityType.TOY, rel_x=0.5, rel_y=0.0, distance=0.5,
        is_edible=False, is_movable=True, is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[ent],
    )
    batch = loaded.encoder.encode([obs])
    b, e, w, m = loaded._build_features_from_encoded(batch, None)
    vl_loaded, tl_loaded = loaded.forward(b, e, w, m)

    reference.load_state_dict(ref_sd)
    b2, e2, w2, m2 = reference._build_features_from_encoded(batch, None)
    vl_ref, tl_ref = reference.forward(b2, e2, w2, m2)

    assert torch.equal(vl_loaded[:, [0, 1, 2, 3, 5]], vl_ref[:, [0, 1, 2, 3, 5]])
    assert torch.equal(tl_loaded, tl_ref)
    assert vl_loaded[0, 4].item() == pytest.approx(-10000.0)
    assert float(torch.softmax(vl_loaded[0], dim=-1)[4]) == pytest.approx(0.0)

    # Unrecognized layout must raise.
    bad = SimpleMLPController(device="cpu", seed=3)
    bad_path = tmp_path / "bad.pt"
    sd_bad = _mlp_historical_state(bad, "205")
    sd_bad["backbone.0.weight"] = sd_bad["backbone.0.weight"][:, :-1]
    torch.save({"state_dict": sd_bad}, bad_path)
    with pytest.raises(ValueError):
        loaded.load_legacy_checkpoint(bad_path)


def test_causal_historical_loader_migrates_and_preserves_behavior(tmp_path):
    """Historical 5-verb bridge must load, drop PUSH, and match on PUSH-free memories."""
    from transformers import GPT2Config

    from mochi.brain.causal import MochiCausalBrain, load_historical_bridge_checkpoint

    config = GPT2Config(vocab_size=100, n_positions=64, n_embd=32, n_layer=2, n_head=4)
    reference = MochiCausalBrain(config=config, device="cpu", seed=7)
    ref_modules = {name: {k: v.clone() for k, v in getattr(reference, name).state_dict().items()}
                  for name in ("body_projector", "entity_projector", "memory_projector",
                               "verb_head", "target_query_proj", "target_entity_proj")}

    payload = dict(ref_modules)
    payload["action_query_embed"] = reference.action_query_embed.data.clone()
    payload["null_target_logit"] = reference.null_target_logit.data.clone()
    payload["ancestor_model_name"] = "custom-config"
    payload["ancestor_hash"] = "irrelevant-for-custom-config"

    # Historical memory projector consumed 23-dim content (drop the PUSH column).
    mp = payload["memory_projector"]
    payload["memory_projector"] = {
        "proj.weight": torch.cat([mp["proj.weight"][:, :19], mp["proj.weight"][:, 20:]], dim=1),
        "proj.bias": mp["proj.bias"],
        "norm.weight": mp["norm.weight"],
        "norm.bias": mp["norm.bias"],
        "memory_type_embed": mp["memory_type_embed"],
    }
    # Historical verb head had 5 rows (drop PUSH).
    vh = payload["verb_head"]
    payload["verb_head"] = {
        "weight": torch.cat([vh["weight"][:4], vh["weight"][5:]], dim=0),
        "bias": torch.cat([vh["bias"][:4], vh["bias"][5:]], dim=0),
    }
    hist_path = tmp_path / "hist_bridge.pt"
    torch.save(payload, hist_path)

    loaded = MochiCausalBrain(config=config, device="cpu", seed=7)
    load_historical_bridge_checkpoint(loaded, hist_path)

    assert ActionVerb.PUSH not in loaded.supported_verbs

    ent = PerceivedEntity(
        id="e1", shape=ShapeType.STAR, color=ColorType.GREEN,
        entity_type=EntityType.TOY, rel_x=0.5, rel_y=0.0, distance=0.5,
        is_edible=False, is_movable=True, is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[ent],
    )
    mem = Engram.create(
        key=[0.1] * 15,
        content=EngramContent(
            perceptual_features=build_perceptual_features(ent),
            body_state_before={"energy": 0.5, "hunger": 0.8, "fatigue": 0.1, "curiosity": 0.5},
            action_verb="eat",
            outcome_delta={"delta_energy": 0.3, "delta_hunger": -0.6, "reward": 1.0},
            target_id="e1",
        ),
        metadata=EngramMetadata(timestamp=0, salience=0.9, strength=1.0),
        engram_id="eng_t",
    )

    batch = loaded.encoder.encode([obs])
    mem_embeds, mem_mask = loaded.memory_projector.project_engrams([[mem]], max_memories=4, device="cpu")
    vl_loaded, tl_loaded, _ = loaded.forward_prefix_and_text(batch, memory_embeds=mem_embeds, memory_mask=mem_mask)

    for name, mod_sd in ref_modules.items():
        getattr(reference, name).load_state_dict(mod_sd)
    mem_embeds_r, mem_mask_r = reference.memory_projector.project_engrams([[mem]], max_memories=4, device="cpu")
    vl_ref, tl_ref, _ = reference.forward_prefix_and_text(batch, memory_embeds=mem_embeds_r, memory_mask=mem_mask_r)

    shared = [0, 1, 2, 3, 5]
    assert torch.allclose(vl_loaded[:, shared], vl_ref[:, shared], atol=1e-6)
    assert vl_loaded[0, 4].item() == pytest.approx(-10000.0)
    assert torch.allclose(tl_loaded, tl_ref, atol=1e-6)
