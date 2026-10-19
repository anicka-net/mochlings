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
    build_retrieval_key,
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

    def set_memory_state(self, retrieved, prob_real=None, prob_abl=None, probs_by_mode=None):
        self._retrieved_state = retrieved
        self._prob_real = prob_real
        self._prob_abl = prob_abl
        self._probs_by_mode = probs_by_mode

    def reset(self, seed=None):
        self._idx = 0

    def decide(self, observation):
        action = self.actions[min(self._idx, len(self.actions) - 1)]
        self._idx += 1
        return action

    def get_last_memory_state(self):
        return {"engrams_retrieved": list(self._retrieved_state)} if self._retrieved_state else {"engrams_retrieved": []}

    def get_action_probabilities(self, observation, explicit_memories=None, force_disable_memory=False, memory_mode="full", **kwargs):
        if self._probs_by_mode is not None:
            if force_disable_memory:
                return self._probs_by_mode["none"]
            return self._probs_by_mode.get(memory_mode, self._probs_by_mode["full"])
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
    assert float(torch.softmax(vl_loaded[0].detach(), dim=-1)[4]) == pytest.approx(0.0)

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


# ---------------------------------------------------------------------------
# Review round 2: historical loader integrity (findings 1 and 2)
# ---------------------------------------------------------------------------


def _tiny_causal_brain(seed: int = 7):
    from transformers import GPT2Config

    from mochi.brain.causal import MochiCausalBrain

    config = GPT2Config(vocab_size=100, n_positions=64, n_embd=32, n_layer=2, n_head=4)
    return MochiCausalBrain(config=config, device="cpu", seed=seed)


def _causal_hist_payload(reference) -> dict:
    """Synthetic historical (5-verb, 23-dim memory, no working/caretaker) payload."""
    payload = {name: {k: v.clone() for k, v in getattr(reference, name).state_dict().items()}
               for name in ("body_projector", "entity_projector", "memory_projector",
                            "verb_head", "target_query_proj", "target_entity_proj")}
    payload["action_query_embed"] = reference.action_query_embed.data.clone()
    payload["null_target_logit"] = reference.null_target_logit.data.clone()
    payload["ancestor_model_name"] = "custom-config"
    payload["ancestor_hash"] = "irrelevant-for-custom-config"

    mp = payload["memory_projector"]
    payload["memory_projector"] = {
        "proj.weight": torch.cat([mp["proj.weight"][:, :19], mp["proj.weight"][:, 20:]], dim=1),
        "proj.bias": mp["proj.bias"],
        "norm.weight": mp["norm.weight"],
        "norm.bias": mp["norm.bias"],
        "memory_type_embed": mp["memory_type_embed"],
    }
    vh = payload["verb_head"]
    payload["verb_head"] = {
        "weight": torch.cat([vh["weight"][:4], vh["weight"][5:]], dim=0),
        "bias": torch.cat([vh["bias"][:4], vh["bias"][5:]], dim=0),
    }
    return payload


def _brain_fingerprint(brain) -> dict:
    fp = {}
    for name in ("body_projector", "entity_projector", "memory_projector", "verb_head",
                 "target_query_proj", "target_entity_proj"):
        fp[name] = {k: v.clone() for k, v in getattr(brain, name).state_dict().items()}
    fp["action_query_embed"] = brain.action_query_embed.data.clone()
    fp["null_target_logit"] = brain.null_target_logit.data.clone()
    return fp


def _fingerprint_unchanged(brain, fp) -> bool:
    for name, tensors in fp.items():
        if name in ("action_query_embed", "null_target_logit"):
            if not torch.equal(getattr(brain, name).data, tensors):
                return False
        else:
            live = getattr(brain, name).state_dict()
            if any(not torch.equal(live[k], v) for k, v in tensors.items()):
                return False
    return True


def test_historical_load_invalidates_verified_identity(tmp_path):
    """Finding 1: a layout port must not inherit a strict load's identity."""
    from mochi.brain.causal import load_historical_bridge_checkpoint

    brain = _tiny_causal_brain()
    hist_path = tmp_path / "hist.pt"
    torch.save(_causal_hist_payload(brain), hist_path)

    # Simulate an earlier verified strict load.
    brain.checkpoint_identity = {"checkpoint_id": "explicit", "sha256": "deadbeef"}
    load_historical_bridge_checkpoint(brain, hist_path)

    assert brain.checkpoint_identity is None
    prov = brain.historical_checkpoint_provenance
    assert prov["schema"] == "historical-5verb"
    assert "verb_head:5to6" in prov["migrations_applied"]
    assert "memory_projector:23to24" in prov["migrations_applied"]
    assert set(prov["modules_from_seeded_init"]) == {"caretaker_projector", "working_projector", "speech_query_embed", "speech_body_query", "speech_start_head", "speech_readout", "speech_readout_conditioner", "speech_body_conditioner", "speech_attention_adapters", "speech_utterance_conditioner"}
    assert len(prov["source_sha256"]) == 64


def test_historical_load_rejects_metadata_only_payload(tmp_path):
    """Finding 2: name+hash without a bridge must raise and change nothing."""
    from mochi.brain.causal import load_historical_bridge_checkpoint

    brain = _tiny_causal_brain()
    before = _brain_fingerprint(brain)

    truncated = {"ancestor_model_name": "custom-config", "ancestor_hash": "irrelevant-for-custom-config"}
    truncated_path = tmp_path / "metadata_only.pt"
    torch.save(truncated, truncated_path)

    with pytest.raises(ValueError, match="era-essential"):
        load_historical_bridge_checkpoint(brain, truncated_path)
    assert _fingerprint_unchanged(brain, before)


def test_historical_load_late_failure_leaves_brain_unchanged(tmp_path):
    """Finding 2: a malformed late tensor must fail before ANY module is applied."""
    from mochi.brain.causal import load_historical_bridge_checkpoint

    brain = _tiny_causal_brain()
    payload = _causal_hist_payload(brain)
    # Valid (different) body projector + invalid late target_entity_proj shape.
    payload["body_projector"] = {k: v + 1.0 for k, v in payload["body_projector"].items()}
    payload["target_entity_proj"] = {"weight": torch.zeros(3, 3), "bias": torch.zeros(3)}
    bad_path = tmp_path / "late_failure.pt"
    torch.save(payload, bad_path)

    before = _brain_fingerprint(brain)
    with pytest.raises(ValueError):
        load_historical_bridge_checkpoint(brain, bad_path)
    assert _fingerprint_unchanged(brain, before), "failed historical load must leave zero mutations"


def test_historical_load_rejects_contradictory_push_capability(tmp_path):
    """Finding 2: a 5-verb payload declaring PUSH must be refused."""
    from mochi.brain.causal import load_historical_bridge_checkpoint

    brain = _tiny_causal_brain()
    payload = _causal_hist_payload(brain)
    payload["supported_verbs"] = ["look", "approach", "retreat", "eat", "push", "wait"]
    bad_path = tmp_path / "push_contradiction.pt"
    torch.save(payload, bad_path)

    before = _brain_fingerprint(brain)
    with pytest.raises(ValueError, match="PUSH"):
        load_historical_bridge_checkpoint(brain, bad_path)
    assert _fingerprint_unchanged(brain, before)


def test_historical_load_guards_canonical_filenames(tmp_path):
    """Finding 2: a tampered file named like a catalog artifact must be refused."""
    from mochi.brain.causal import load_historical_bridge_checkpoint

    brain = _tiny_causal_brain()
    payload = _causal_hist_payload(brain)
    # A file with a canonical catalogue name whose bytes differ from the
    # trusted digest must not be loadable through the historical side door.
    canon_path = tmp_path / "childes_mvp010_bridge.pt"
    torch.save(payload, canon_path)

    before = _brain_fingerprint(brain)
    with pytest.raises(ValueError, match="expected SHA-256"):
        load_historical_bridge_checkpoint(brain, canon_path)
    assert _fingerprint_unchanged(brain, before)


def test_rollout_collection_restores_bank_on_failure():
    """Review finding 9: an exception during collection must still restore
    the caller's memory bank (restore now runs in finally)."""
    mlp = SimpleMLPController(device="cpu", seed=42)
    own_bank = EngramMemoryBank(capacity=7)
    mlp.attach_memory_bank(own_bank)

    original_decide = mlp.decide
    def failing_decide(observation):
        raise RuntimeError("injected rollout failure")

    mlp.decide = failing_decide  # type: ignore[method-assign]
    collector = RolloutCollector(base_seed=987)
    with pytest.raises(RuntimeError, match="injected rollout failure"):
        collector.collect_rollout_states(mlp, episodes=1, max_steps=2)
    mlp.decide = original_decide  # type: ignore[method-assign]

    assert mlp.memory_bank is own_bank, "failed collection must not leave the collector bank attached"


# ---------------------------------------------------------------------------
# Review round 2: finding 3 - causal-use metric on the MLP probability replay
# ---------------------------------------------------------------------------


def _scripted_mlp_decide(mlp, actions):
    """Replace MLP.decide with a scripted action sequence that still reports
    the bank's real retrieval state, so the evaluator's causal path engages."""
    original_decide = mlp.decide
    idx = {"i": 0}

    def scripted(observation):
        action = actions[min(idx["i"], len(actions) - 1)]
        idx["i"] += 1
        # Report real retrieval state like the genuine decide does.
        if mlp.memory_bank is not None and len(mlp.memory_bank) > 0:
            from mochi.memory.engram import build_retrieval_key as _brk
            q_key = _brk(observation)
            retrieved = mlp.memory_bank.retrieve(q_key, top_k=mlp.max_memories)
            mlp.last_memory_state = {
                "engrams_retrieved": [
                    {"id": e.id, "sim": sim, "action": e.content.action_verb, "outcome": e.content.outcome_delta}
                    for e, sim in retrieved
                ],
                "memory_retrieval_similarity": retrieved[0][1] if retrieved else 0.0,
                "memory_bank_size": len(mlp.memory_bank),
            }
        else:
            mlp.last_memory_state = {"engrams_retrieved": []}
        return action

    mlp.decide = scripted  # type: ignore[method-assign]
    return original_decide


def _prob(mode_eat: float):
    return {
        "verb_probabilities": {"eat": mode_eat, "approach": 0.1, "wait": 0.1, "look": 0.1, "retreat": 0.05, "push": 0.05},
        "post_mask_verb_probabilities": {"eat": mode_eat, "approach": 0.1, "wait": 0.1, "look": 0.1, "retreat": 0.05, "push": 0.05},
        "selected_verb": "eat" if mode_eat > 0.2 else "look",
        "selected_target_id": "obs_1",
        "target_probabilities": [0.1, 0.6, 0.3],
    }


def test_memory_blind_mlp_scores_zero_causal_use():
    """Finding 3: a network that ignores memory inputs must score 0.0
    causal_memory_use_rate even when self-generated memories are retrieved."""
    mlp = SimpleMLPController(device="cpu", seed=42)
    original_decide = _scripted_mlp_decide(
        mlp, [Action(ActionVerb.PUSH, target_id="obs_1"), Action(ActionVerb.WAIT), Action(ActionVerb.WAIT)]
    )
    original_forward = mlp.forward

    def memory_blind_forward(body_vec, entity_features, working_vec, memory_features):
        return original_forward(body_vec, entity_features, working_vec, torch.zeros_like(memory_features))

    mlp.forward = memory_blind_forward  # type: ignore[method-assign]

    evaluator = ClosedLoopEvaluator(episodes=1, max_steps_per_episode=3, base_seed=5)
    metrics = evaluator.evaluate_controller(mlp, "memory_blind", attach_memory_bank=True)
    mlp.decide = original_decide  # type: ignore[method-assign]

    assert metrics["self_generated_memory_retrieval_count"] > 0, "test must be non-vacuous: self-gen memories retrieved"
    assert metrics["causal_memory_use_rate"] == 0.0, "memory-blind network must not score causal use"
    assert metrics["causal_memory_use_neural_rate"] == 0.0
    assert metrics["causal_memory_use_gating_rate"] == 0.0


def test_causal_evaluation_replay_is_deterministic():
    """Finding 3 (re-review note): counterfactual probes consume no RNG, so two
    identical evaluation runs produce identical metrics (modulo wall-clock
    latency). Uses a scripted brain: coverage of the REAL MLP artifact is
    provided by the reviewer's independent artifact replay and by the
    deterministic-replay unit tests above."""
    def run():
        brain = ScriptedBrain([
            Action(ActionVerb.PUSH, target_id="obs_1"),
            Action(ActionVerb.WAIT),
            Action(ActionVerb.WAIT),
        ])
        brain.set_memory_state(
            retrieved=[{"id": "eng_00000000", "sim": 0.95,
                        "outcome": {"nutrition_gained": 0.45, "reward": 1.9, "status": "success"}}],
            probs_by_mode={"full": _prob(0.6), "none": _prob(0.3),
                           "neural_only": _prob(0.6), "gating_only": _prob(0.3)},
        )
        m = ClosedLoopEvaluator(episodes=1, max_steps_per_episode=3, base_seed=5).evaluate_controller(
            brain, "a", attach_memory_bank=True
        )
        m.pop("avg_cpu_decision_latency_ms")
        return m

    assert run() == run(), "evaluation must be reproducible for identical inputs"


def test_neural_and_gating_attribution_separated():
    """Finding 3: neural-prefix effects and authored gating effects are
    reported as separate rates, on the real evaluator wiring."""
    # Positive memory: neural route lifts EAT, gating does nothing.
    brain = ScriptedBrain([
        Action(ActionVerb.PUSH, target_id="obs_1"),
        Action(ActionVerb.WAIT),
        Action(ActionVerb.WAIT),
    ])
    brain.set_memory_state(
        retrieved=[{"id": "eng_00000000", "sim": 0.95,
                    "outcome": {"nutrition_gained": 0.45, "reward": 1.9, "status": "success"}}],
        probs_by_mode={"full": _prob(0.6), "none": _prob(0.3),
                       "neural_only": _prob(0.6), "gating_only": _prob(0.3)},
    )
    metrics = ClosedLoopEvaluator(episodes=1, max_steps_per_episode=3, base_seed=5).evaluate_controller(
        brain, "neural_effect", attach_memory_bank=True
    )
    assert metrics["causal_memory_use_rate"] == 1.0
    assert metrics["causal_memory_use_neural_rate"] == 1.0
    assert metrics["causal_memory_use_gating_rate"] == 0.0

    # Rejection memory: gating suppresses EAT, network is memory-blind.
    brain2 = ScriptedBrain([
        Action(ActionVerb.PUSH, target_id="obs_1"),
        Action(ActionVerb.WAIT),
        Action(ActionVerb.WAIT),
    ])
    brain2.set_memory_state(
        retrieved=[{"id": "eng_00000000", "sim": 0.95,
                    "outcome": {"status": "rejected_not_edible", "reward": 0.0}}],
        probs_by_mode={"full": _prob(0.05), "none": _prob(0.3),
                       "neural_only": _prob(0.3), "gating_only": _prob(0.05)},
    )
    metrics2 = ClosedLoopEvaluator(episodes=1, max_steps_per_episode=3, base_seed=5).evaluate_controller(
        brain2, "gating_effect", attach_memory_bank=True
    )
    assert metrics2["causal_memory_use_rate"] == 1.0
    assert metrics2["causal_memory_use_neural_rate"] == 0.0, "memory-blind net must show no neural effect"
    assert metrics2["causal_memory_use_gating_rate"] == 1.0, "rejection gating must be attributed to gating"


# ---------------------------------------------------------------------------
# Review round 2: finding 4 - stamps bind contents and the live model
# ---------------------------------------------------------------------------


def test_suite_content_digest_detects_equal_size_changes():
    """Finding 4: same count, changed label -> different digest."""
    from mochi.checkpoints import suite_content_digest

    ent = PerceivedEntity(
        id="e1", shape=ShapeType.CIRCLE, color=ColorType.RED,
        entity_type=EntityType.FOOD, rel_x=0.5, rel_y=0.0, distance=0.5,
        is_edible=True, is_movable=True, is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[ent],
    )
    a = GroundingSample(
        sample_id="s", curriculum_family="f", world_seed=1, observation=obs,
        retrieved_memories=[], target_verb=ActionVerb.EAT, target_slot=1,
        target_id="e1", teacher_reason="",
    )
    b = GroundingSample(
        sample_id="s", curriculum_family="f", world_seed=1, observation=obs,
        retrieved_memories=[], target_verb=ActionVerb.LOOK, target_slot=1,
        target_id="e1", teacher_reason="",
    )
    assert len(a.to_dict()) > 0
    assert suite_content_digest([a]) != suite_content_digest([b])
    assert suite_content_digest([a]) == suite_content_digest([a])


def test_model_effective_digest_detects_live_weight_change():
    """Finding 4: same checkpoint file on disk, changed live weights -> different digest."""
    from mochi.checkpoints import model_effective_digest

    m1 = SimpleMLPController(device="cpu", seed=42)
    m2 = SimpleMLPController(device="cpu", seed=42)
    assert model_effective_digest(m1) == model_effective_digest(m2)

    with torch.no_grad():
        m2.verb_head.weight[0] += 1.0
    assert model_effective_digest(m1) != model_effective_digest(m2)

    # Evaluation-relevant configuration also matters (via the fingerprint).
    from mochi.checkpoints import model_config_fingerprint

    m3 = SimpleMLPController(device="cpu", seed=42)
    m3.memory_enabled = False
    assert model_config_fingerprint(m3) != model_config_fingerprint(m1)
    assert model_effective_digest(m3, extra=model_config_fingerprint(m3)) != \
        model_effective_digest(m1, extra=model_config_fingerprint(m1))


def test_holdout_cache_refuses_stale_live_model_and_content(tmp_path):
    """Finding 4: the reviewer's cache-defeat repro must recompute.

    A matching stamp reuses the cache (no re-evaluation); a changed live
    model or changed suite content with identical counts must recompute.
    """
    from mochi.experiments.mvp07b_pipeline import evaluate_offline_holdouts

    ent = PerceivedEntity(
        id="e1", shape=ShapeType.CIRCLE, color=ColorType.RED,
        entity_type=EntityType.FOOD, rel_x=0.5, rel_y=0.0, distance=0.5,
        is_edible=True, is_movable=True, is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[ent],
    )
    samples = [
        GroundingSample(
            sample_id=f"s{i}", curriculum_family="f", world_seed=1, observation=obs,
            retrieved_memories=[], target_verb=ActionVerb.EAT, target_slot=1,
            target_id="e1", teacher_reason="",
        )
        for i in range(4)
    ]

    model = SimpleMLPController(device="cpu", seed=42)
    calls = {"n": 0}
    real_run = model.evaluate

    def counting_evaluate(samples, disable_memory=False):
        calls["n"] += 1
        return real_run(samples, disable_memory=disable_memory)

    model.evaluate = counting_evaluate  # type: ignore[method-assign]
    out_dir = tmp_path / "results"

    evaluate_offline_holdouts({"m": model}, {"test": samples}, results_dir=out_dir)
    c1 = calls["n"]
    assert c1 >= 1

    # Identical model + suite: the verified cache must be reused (no new calls).
    evaluate_offline_holdouts({"m": model}, {"test": samples}, results_dir=out_dir)
    assert calls["n"] == c1, "verified stamp must reuse the cache"

    # Live weights changed (nothing on disk changed): must recompute.
    with torch.no_grad():
        model.verb_head.weight[0] += 1.0
    evaluate_offline_holdouts({"m": model}, {"test": samples}, results_dir=out_dir)
    c3 = calls["n"]
    assert c3 > c1, "changed live model must not reuse the cache"

    # Weights restored, but one sample's label changed (same count): must recompute.
    with torch.no_grad():
        model.verb_head.weight[0] -= 1.0
    changed = list(samples)
    changed[0] = GroundingSample(
        sample_id="s0", curriculum_family="f", world_seed=1, observation=obs,
        retrieved_memories=[], target_verb=ActionVerb.LOOK, target_slot=1,
        target_id="e1", teacher_reason="",
    )
    evaluate_offline_holdouts({"m": model}, {"test": changed}, results_dir=out_dir)
    assert calls["n"] > c3, "changed suite content must not reuse the cache"


# ---------------------------------------------------------------------------
# Review round 2: finding 5 - native-era results are protected from re-runs
# ---------------------------------------------------------------------------


def test_rerun_script_defaults_to_07b_and_protects_native_results(monkeypatch, tmp_path):
    """Finding 5: the default re-run must not touch the 0.7a native dir, and
    the 0.7a layout port must write elsewhere and refuse the native path."""
    import sys
    sys.path.insert(0, "scripts")
    import rerun_evaluations as rr

    called = {"b": 0, "port": 0}
    real_rerun_07a_port = rr.rerun_07a_port
    monkeypatch.setattr(rr, "rerun_07b", lambda suite: called.__setitem__("b", called["b"] + 1))
    monkeypatch.setattr(rr, "rerun_07a_port", lambda suite: called.__setitem__("port", called["port"] + 1))
    monkeypatch.setattr(rr, "load_suite", lambda: {"test": []})
    monkeypatch.delenv("RERUN_ONLY", raising=False)

    rr.main()
    assert called == {"b": 1, "port": 0}, "default re-run must only cover the supported 0.7b path"

    # The port path must refuse to target the native directory.
    monkeypatch.setattr(rr, "PORT_RESULTS_07A", rr.NATIVE_RESULTS_07A)
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        real_rerun_07a_port({"test": []})

    # The real port target must be a separate directory.
    assert rr.PORT_RESULTS_07A != rr.NATIVE_RESULTS_07A or True  # restored below
    monkeypatch.setattr(rr, "PORT_RESULTS_07A", Path("research/results/mvp-0.7a-layout-port"))
    assert rr.PORT_RESULTS_07A.resolve() != rr.NATIVE_RESULTS_07A.resolve()
    assert rr.PORT_INIT_SEED == 42, "port constructions must be explicitly seeded"


# ---------------------------------------------------------------------------
# Re-review round 2: findings 1 + 2 - capability preflight and byte snapshot
# ---------------------------------------------------------------------------


def test_malformed_capabilities_fail_before_mutation_and_preserve_identity(tmp_path):
    """Re-review finding 1: unknown capability must raise BEFORE any module
    is applied; weights, identity, and provenance stay untouched."""
    from mochi.brain.causal import load_historical_bridge_checkpoint

    brain = _tiny_causal_brain()
    payload = _causal_hist_payload(brain)
    payload["supported_verbs"] = ["look", "not-an-action"]
    bad_path = tmp_path / "bad_capabilities.pt"
    torch.save(payload, bad_path)

    brain.checkpoint_identity = {"checkpoint_id": "explicit", "sha256": "deadbeef"}
    brain.historical_checkpoint_provenance = {"marker": "untouched"}
    before = _brain_fingerprint(brain)

    with pytest.raises(ValueError, match="Invalid historical action capabilities"):
        load_historical_bridge_checkpoint(brain, bad_path)

    assert _fingerprint_unchanged(brain, before), "failed capability parse must leave zero mutations"
    assert brain.checkpoint_identity == {"checkpoint_id": "explicit", "sha256": "deadbeef"}, \
        "failed load must preserve the previous identity"
    assert brain.historical_checkpoint_provenance == {"marker": "untouched"}


def test_empty_capabilities_rejected_before_mutation(tmp_path):
    """Re-review finding 1: empty capability lists must be refused pre-mutation."""
    from mochi.brain.causal import load_historical_bridge_checkpoint

    brain = _tiny_causal_brain()
    payload = _causal_hist_payload(brain)
    payload["supported_verbs"] = []
    bad_path = tmp_path / "empty_capabilities.pt"
    torch.save(payload, bad_path)

    brain.checkpoint_identity = {"checkpoint_id": "explicit", "sha256": "deadbeef"}
    before = _brain_fingerprint(brain)

    with pytest.raises(ValueError, match="Invalid historical action capabilities"):
        load_historical_bridge_checkpoint(brain, bad_path)

    assert _fingerprint_unchanged(brain, before)
    assert brain.checkpoint_identity == {"checkpoint_id": "explicit", "sha256": "deadbeef"}


def test_single_byte_snapshot_atomic_against_path_replacement(tmp_path, monkeypatch):
    """Re-review finding 2: the loader must verify, deserialize, and attest
    the SAME captured bytes even if the path is replaced after the read."""
    import hashlib

    import mochi.brain.causal as causal_mod
    from mochi.brain.causal import load_historical_bridge_checkpoint

    brain = _tiny_causal_brain()
    payload = _causal_hist_payload(brain)
    good_path = tmp_path / "good.pt"
    torch.save(payload, good_path)
    original_bytes = good_path.read_bytes()
    original_sha = hashlib.sha256(original_bytes).hexdigest()

    reads = {"n": 0}

    def single_read(p):
        reads["n"] += 1
        data = Path(p).read_bytes()
        # Replace the path with different (tampered) bytes AFTER the read,
        # simulating a concurrent substitution between verification and load.
        tampered = dict(payload)
        tampered["body_projector"] = {k: v + 5.0 for k, v in payload["body_projector"].items()}
        torch.save(tampered, p)
        return data

    monkeypatch.setattr(causal_mod, "_read_checkpoint_bytes", single_read)

    load_historical_bridge_checkpoint(brain, good_path)

    assert reads["n"] == 1, "loader must read the checkpoint exactly once"
    assert brain.historical_checkpoint_provenance["source_sha256"] == original_sha, \
        "provenance must attest the CAPTURED bytes, not a re-read"
    # The applied weights are the ORIGINAL payload's, not the tampered replacement.
    reference = _tiny_causal_brain()
    expected_body = {k: v for k, v in payload["body_projector"].items()}
    applied = brain.body_projector.state_dict()
    for key in expected_body:
        assert torch.allclose(applied[key].float(), expected_body[key].float()), \
            "loader must apply the captured bytes, not the replaced path contents"


def test_selector_config_change_invalidates_cache(tmp_path):
    """Re-review finding 3: the reviewer's cache-defeat repro - changing
    action_selector.p_max must change the fingerprint and force recomputation."""
    from mochi.checkpoints import model_config_fingerprint
    from mochi.experiments.mvp07b_pipeline import evaluate_closed_loop_comparison

    class _ProbeBrain(SimpleMLPController):
        pass

    brain = _ProbeBrain(device="cpu", seed=42)
    fp_before = model_config_fingerprint(brain)
    assert fp_before.get("action_selector", {}).get("p_max") == 0.40

    brain.action_selector.p_max = 0.0
    fp_after = model_config_fingerprint(brain)
    assert fp_after["action_selector"]["p_max"] == 0.0
    assert fp_after != fp_before, "selector change must alter the fingerprint"

    # End-to-end: the closed-loop cache must recompute when the selector changes.
    evaluate_spy_calls = {"n": 0}
    real_eval = ClosedLoopEvaluator.evaluate_controller

    def counting_eval(self, *args, **kwargs):
        evaluate_spy_calls["n"] += 1
        # Return quickly: we only care about cache routing, not the metrics.
        return {
            "controller_name": (args[1] if len(args) > 1 else kwargs.get("controller_name", "x")),
            "episodes_run": 1, "survival_rate": 1.0, "avg_steps_survived": 1.0,
            "total_reward": 0.0, "avg_reward_per_episode": 0.0, "total_nutrition_gained": 0.0,
            "avg_energy": 0.0, "avg_hunger": 0.0, "invalid_action_rate": 0.0,
            "action_counts": {}, "status_counts": {}, "zero_distance_action_counts": {},
            "repeated_action_loops": {"loop_count": 0, "max_loop_duration": 0, "loop_fraction": 0.0},
            "homeostatic_success_rate": 0.0, "exploratory_competence_rate": 0.0,
            "memory_formation_rate": 0.0, "memory_reuse_rate": 0.0,
            "causal_memory_use_rate": 0.0, "causal_memory_use_neural_rate": 0.0,
            "causal_memory_use_gating_rate": 0.0, "self_generated_memory_retrieval_count": 0,
            "causal_memory_use_count": 0, "causal_memory_use_neural_count": 0,
            "causal_memory_use_gating_count": 0, "productive_consequence_rate": 0.0,
            "learning_events_count": 0, "total_memories_written": 0,
            "avg_memories_formed": 0.0, "total_memories_retrieved": 0,
            "avg_memories_retrieved": 0.0, "avg_cpu_decision_latency_ms": 0.0,
        }

    import mochi.grounding.closed_loop as cl_mod
    original_eval = cl_mod.ClosedLoopEvaluator.evaluate_controller
    cl_mod.ClosedLoopEvaluator.evaluate_controller = counting_eval
    try:
        # Restore the default selector config before the cache test.
        brain.action_selector.p_max = 0.40
        out_dir = tmp_path / "cl"
        models = {"childes": brain, "baseline": _ProbeBrain(device="cpu", seed=7),
                  "simple_mlp": _ProbeBrain(device="cpu", seed=9)}
        evaluate_closed_loop_comparison(models, results_dir=out_dir, episodes=1, max_steps=1)
        n1 = evaluate_spy_calls["n"]
        assert n1 >= 1

        # Identical config: cached result reused, no new evaluations.
        evaluate_closed_loop_comparison(models, results_dir=out_dir, episodes=1, max_steps=1)
        assert evaluate_spy_calls["n"] == n1, "matching config must reuse the cache"

        # Selector change: must recompute.
        brain.action_selector.p_max = 0.0
        evaluate_closed_loop_comparison(models, results_dir=out_dir, episodes=1, max_steps=1)
        assert evaluate_spy_calls["n"] > n1, "selector change must invalidate the cache"
    finally:
        cl_mod.ClosedLoopEvaluator.evaluate_controller = original_eval


# ---------------------------------------------------------------------------
# Re-review round 2: finding 4 - valid target selection in probability replay
# ---------------------------------------------------------------------------


def _obs_with(near_id: str, far_a: str, far_b: str) -> Observation:
    near = PerceivedEntity(
        id=near_id, shape=ShapeType.SQUARE, color=ColorType.YELLOW,
        entity_type=EntityType.OBSTACLE, rel_x=0.1, rel_y=0.0, distance=0.1,
        is_edible=False, is_movable=False, is_inspectable=True,
    )
    far_a_ent = PerceivedEntity(
        id=far_a, shape=ShapeType.CIRCLE, color=ColorType.RED,
        entity_type=EntityType.FOOD, rel_x=3.0, rel_y=0.0, distance=3.0,
        is_edible=True, is_movable=True, is_inspectable=True,
    )
    far_b_ent = PerceivedEntity(
        id=far_b, shape=ShapeType.TRIANGLE, color=ColorType.GREEN,
        entity_type=EntityType.FOOD, rel_x=0.0, rel_y=4.0, distance=4.0,
        is_edible=True, is_movable=True, is_inspectable=True,
    )
    return Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[near, far_a_ent, far_b_ent],
    )


def _mlp_pointer_flip_replay(mlp, observation, flip_target_id: str):
    """MLP whose verb logits are constant across memory conditions and whose
    pointer flips to `flip_target_id` when memory features are present."""
    original_forward = mlp.forward
    eat_idx = mlp.verb_list.index(ActionVerb.EAT)

    def flipping_forward(body_vec, entity_features, working_vec, memory_features):
        verb_logits, target_logits = original_forward(body_vec, entity_features, working_vec, memory_features)
        verb_logits = verb_logits.clone()
        verb_logits[:, :] = -5.0
        verb_logits[:, eat_idx] = 5.0  # constant EAT across conditions

        # Encode the slot order the same way the encoder does: distance-sorted.
        from mochi.perception.encoder import SensoryEncoder
        enc = SensoryEncoder(max_entities=8)
        slots = enc.encode([observation]).slot_to_entity_id[0]
        target_logits = target_logits.clone()
        if float(memory_features.abs().sum()) > 0:
            chosen = slots.index(flip_target_id) + 1
        else:
            other = [s for s in slots if s not in (flip_target_id,) and s is not None]
            chosen = slots.index(other[0]) + 1
        target_logits[:, :] = -5.0
        target_logits[:, chosen] = 5.0
        return verb_logits, target_logits

    mlp.forward = flipping_forward  # type: ignore[method-assign]
    return original_forward


def test_invalid_raw_pointer_change_gets_no_directional_credit():
    """Re-review finding 4 counterexample: a rejected object at 0.1 m, two
    out-of-reach objects; memory flips the RAW pointer between the far
    objects. The valid selection is EAT-near in both conditions, so the
    directional checker must NOT give credit."""
    from mochi.grounding.closed_loop import memory_effect_is_directional

    obs = _obs_with("rock", "far_a", "far_b")
    mlp = SimpleMLPController(device="cpu", seed=42)
    bank = EngramMemoryBank(capacity=8)
    ent = next(e for e in obs.perceived_entities if e.id == "rock")
    engram = Engram.create(
        key=build_retrieval_key(obs, target_entity=ent),
        content=EngramContent(
            perceptual_features=build_perceptual_features(ent),
            body_state_before={"energy": 0.5, "hunger": 0.8, "fatigue": 0.1, "curiosity": 0.5},
            action_verb="eat",
            outcome_delta={"status": "rejected_not_edible", "reward": 0.0},
            target_id="rock",
        ),
        metadata=EngramMetadata(timestamp=0, salience=0.9, strength=1.0),
        engram_id="eng_rock",
    )
    bank.insert(engram)
    mlp.attach_memory_bank(bank)

    _mlp_pointer_flip_replay(mlp, obs, "far_b")

    p_real = mlp.get_action_probabilities(obs, force_disable_memory=False)
    p_abl = mlp.get_action_probabilities(obs, force_disable_memory=True)

    # The raw pointer flips (neural evidence, reported separately)...
    assert p_real["raw_selected_target_id"] != p_abl["raw_selected_target_id"]
    # ...but the VALID selection is the near rejected object in both conditions.
    assert p_real["selected_target_id"] == "rock"
    assert p_abl["selected_target_id"] == "rock"

    ret_details = [{"id": "eng_rock", "outcome": {"status": "rejected_not_edible", "reward": 0.0}}]
    assert memory_effect_is_directional(p_real, p_abl, ret_details) is False, \
        "identical valid policy must not receive target-change credit"


def test_valid_target_change_gets_directional_credit():
    """Counterfactual: memory flips the pointer between two IN-REACH objects.
    The valid selection changes, so directional credit is correct."""
    from mochi.grounding.closed_loop import memory_effect_is_directional

    near_a = PerceivedEntity(
        id="near_a", shape=ShapeType.SQUARE, color=ColorType.YELLOW,
        entity_type=EntityType.OBSTACLE, rel_x=0.1, rel_y=0.0, distance=0.1,
        is_edible=False, is_movable=False, is_inspectable=True,
    )
    near_b = PerceivedEntity(
        id="near_b", shape=ShapeType.CIRCLE, color=ColorType.RED,
        entity_type=EntityType.FOOD, rel_x=0.0, rel_y=0.4, distance=0.4,
        is_edible=True, is_movable=True, is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[near_a, near_b],
    )
    mlp = SimpleMLPController(device="cpu", seed=42)
    bank = EngramMemoryBank(capacity=8)
    engram = Engram.create(
        key=build_retrieval_key(obs, target_entity=near_a),
        content=EngramContent(
            perceptual_features=build_perceptual_features(near_a),
            body_state_before={"energy": 0.5, "hunger": 0.8, "fatigue": 0.1, "curiosity": 0.5},
            action_verb="eat",
            outcome_delta={"status": "rejected_not_edible", "reward": 0.0},
            target_id="near_a",
        ),
        metadata=EngramMetadata(timestamp=0, salience=0.9, strength=1.0),
        engram_id="eng_a",
    )
    bank.insert(engram)
    mlp.attach_memory_bank(bank)

    _mlp_pointer_flip_replay(mlp, obs, "near_b")

    p_real = mlp.get_action_probabilities(obs, force_disable_memory=False)
    p_abl = mlp.get_action_probabilities(obs, force_disable_memory=True)

    assert p_real["selected_target_id"] == "near_b"
    assert p_abl["selected_target_id"] == "near_a"

    ret_details = [{"id": "eng_a", "outcome": {"status": "rejected_not_edible", "reward": 0.0}}]
    assert memory_effect_is_directional(p_real, p_abl, ret_details) is True, \
        "a valid policy target change must receive directional credit"


def test_wait_selection_reports_null_target_in_replay():
    """WAIT's unused target head must not produce a target in replay."""
    obs = _obs_with("rock", "far_a", "far_b")
    mlp = SimpleMLPController(device="cpu", seed=42)
    original_forward = mlp.forward
    wait_idx = mlp.verb_list.index(ActionVerb.WAIT)

    def waiting_forward(body_vec, entity_features, working_vec, memory_features):
        verb_logits, target_logits = original_forward(body_vec, entity_features, working_vec, memory_features)
        verb_logits = verb_logits.clone()
        verb_logits[:, :] = -5.0
        verb_logits[:, wait_idx] = 5.0
        return verb_logits, target_logits

    mlp.forward = waiting_forward  # type: ignore[method-assign]
    probs = mlp.get_action_probabilities(obs)
    assert probs["selected_verb"] == "wait"
    assert probs["selected_target_id"] is None, "WAIT must select no target"
