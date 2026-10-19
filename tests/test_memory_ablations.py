"""Tests for memory ablation decoupling: neural prefix vs external action-selection gating."""

from __future__ import annotations

import pytest
import torch

from mochi.actions.schema import ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.memory.engram import Engram, EngramContent, EngramMetadata, build_retrieval_key
from mochi.perception.observation import Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState


@pytest.fixture
def brain() -> MochiCausalBrain:
    b = MochiCausalBrain(device="cpu", seed=42)
    b.load_bridge_checkpoint("checkpoints/grounding/childes_mvp010_bridge.pt")
    b.eval()
    return b


def _create_contact_rejection_scene() -> tuple[Observation, Engram]:
    ent = PerceivedEntity(
        id="poison_mushroom",
        shape=ShapeType.TRIANGLE,
        color=ColorType.GREEN,
        entity_type=EntityType.OBSTACLE,
        rel_x=0.1,
        rel_y=0.0,
        distance=0.1,
        is_edible=False,
        is_movable=False,
        is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.2),
        perceived_entities=[ent, PerceivedEntity(
            id="distant_candidate", shape=ShapeType.CIRCLE, color=ColorType.BLUE,
            entity_type=EntityType.TOY, rel_x=2., rel_y=0., distance=2.,
            is_edible=False, is_movable=True, is_inspectable=True,
        )],
        working_state=WorkingInteractionState(contact_state=True),
    )
    key = build_retrieval_key(obs)
    from mochi.memory.engram import build_perceptual_features
    engram = Engram.create(
        key=key,
        content=EngramContent(
            perceptual_features=build_perceptual_features(ent),
            body_state_before=obs.body_state.to_dict(),
            action_verb="eat",
            outcome_delta={"status": "rejected_not_edible", "reward": -1.0, "delta_energy": -0.1},
        ),
        metadata=EngramMetadata(timestamp=0, salience=1.0, strength=1.0),
    )
    return obs, engram


def test_memory_ablation_modes_neural_vs_gating(brain: MochiCausalBrain):
    """Verify that memory_mode parameter decouples neural prefix from external gating."""
    obs, mem = _create_contact_rejection_scene()

    # 1. Full memory: both neural prefix and external gating
    full_res = brain.get_action_probabilities(obs, explicit_memories=[mem], memory_mode="full")
    assert full_res["memory_mode"] == "full"
    assert full_res["is_known_harmful"] is True
    assert "raw_verb_probabilities" in full_res
    assert "post_mask_verb_probabilities" in full_res

    # 2. None (or force_disable_memory=True): neither neural prefix nor external gating
    none_res = brain.get_action_probabilities(obs, explicit_memories=[mem], memory_mode="none")
    assert none_res["memory_mode"] == "none"
    assert none_res["is_known_harmful"] is False

    force_none_res = brain.get_action_probabilities(obs, explicit_memories=[mem], force_disable_memory=True)
    assert force_none_res["memory_mode"] == "none"
    assert force_none_res["is_known_harmful"] is False
    assert none_res["raw_verb_probabilities"] == force_none_res["raw_verb_probabilities"]
    assert none_res["valid_verb_mask"] == force_none_res["valid_verb_mask"]

    # 3. Neural-only: neural prefix active, external gating inactive
    neural_res = brain.get_action_probabilities(obs, explicit_memories=[mem], memory_mode="neural_only")
    assert neural_res["memory_mode"] == "neural_only"
    assert neural_res["is_known_harmful"] is False
    # Raw probabilities should match full memory (same neural prefix)
    for v in brain.verb_list:
        assert abs(neural_res["raw_verb_probabilities"][v.value] - full_res["raw_verb_probabilities"][v.value]) < 1e-4

    # 4. Gating-only: neural prefix zeroed, external gating active
    gating_res = brain.get_action_probabilities(obs, explicit_memories=[mem], memory_mode="gating_only")
    assert gating_res["memory_mode"] == "gating_only"
    assert gating_res["is_known_harmful"] is True
    # Raw probabilities should match none (zeroed neural prefix)
    for v in brain.verb_list:
        assert abs(gating_res["raw_verb_probabilities"][v.value] - none_res["raw_verb_probabilities"][v.value]) < 1e-4

    # Valid mask in gating_only must match full_res (both have is_known_harmful=True)
    assert gating_res["valid_verb_mask"] == full_res["valid_verb_mask"]
    # Neural-only memory does not activate the external rejection gate.
    assert neural_res["valid_verb_mask"] == none_res["valid_verb_mask"]
    assert full_res["valid_verb_mask"]["approach"] is True
    assert none_res["valid_verb_mask"]["approach"] is False
    assert neural_res["raw_verb_probabilities"] != none_res["raw_verb_probabilities"]


def test_propose_action_respects_memory_enabled_flag(brain: MochiCausalBrain):
    """Verify that when memory_enabled is False, propose_action does not use gating or neural prefix."""
    obs, mem = _create_contact_rejection_scene()
    from mochi.memory.bank import EngramMemoryBank
    bank = EngramMemoryBank(capacity=10)
    bank.insert(mem)
    brain.attach_memory_bank(bank)

    brain.memory_enabled = False
    brain.decide(obs)
    telemetry_disabled = brain.get_last_selection_telemetry()
    assert telemetry_disabled is not None
    assert len(brain.last_memory_state["engrams_retrieved"]) == 0

    brain.memory_enabled = True
    brain.decide(obs)
    telemetry_enabled = brain.get_last_selection_telemetry()
    assert telemetry_enabled is not None
    assert len(brain.last_memory_state["engrams_retrieved"]) > 0
    # Harmful memory suppresses exploration probability
    assert telemetry_enabled["exploration_probability"] < telemetry_disabled["exploration_probability"]


def test_unrelated_rejection_does_not_disable_contact_exploration(brain: MochiCausalBrain):
    """A remembered rejection of another cue must not make a new contact 'known harmful'."""
    from mochi.memory.bank import EngramMemoryBank
    from mochi.memory.engram import build_perceptual_features
    obs, mem = _create_contact_rejection_scene()
    mem.content.perceptual_features = build_perceptual_features(obs.perceived_entities[1])
    replay = brain.get_action_probabilities(obs, explicit_memories=[mem], memory_mode="full")
    assert replay["is_known_harmful"] is False

    bank = EngramMemoryBank(capacity=10)
    bank.insert(mem)
    brain.attach_memory_bank(bank)
    brain.decide(obs)
    assert brain.last_memory_state["engrams_retrieved"]
    assert brain.get_last_selection_telemetry()["exploration_probability"] > 0

    # A nearby known rejection must not override a closer, different contact.
    obs, mem = _create_contact_rejection_scene()
    from dataclasses import replace
    obs.perceived_entities[1] = replace(obs.perceived_entities[1], distance=0.05, rel_x=0.05)
    replay = brain.get_action_probabilities(obs, explicit_memories=[mem])
    assert replay["is_known_harmful"] is False
