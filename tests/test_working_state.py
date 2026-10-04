"""Unit and regression tests for working interaction state, action masking, and bounded exploration."""

from __future__ import annotations

import pytest
import torch
from transformers import GPT2Config

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.brain.selection import OrganismActionSelector, compute_valid_action_mask
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.grounding.teacher import InformationLimitedTeacher
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState, update_working_state


def _make_dummy_brain(seed: int = 42) -> MochiCausalBrain:
    cfg = GPT2Config(
        vocab_size=100,
        n_positions=128,
        n_embd=64,
        n_layer=2,
        n_head=2,
        bos_token_id=0,
        eos_token_id=0,
    )
    return MochiCausalBrain(config=cfg, max_entities=4, device="cpu", seed=seed)


def test_information_parity_no_private_state_divergence():
    """Two teacher decisions with identical exposed state must produce identical actions."""
    teacher = InformationLimitedTeacher()

    ent = PerceivedEntity(
        id="e1",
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
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[ent],
        working_state=WorkingInteractionState(contact_state=True),
    )

    action1, meta1 = teacher.decide(obs, memories=[])
    action2, meta2 = teacher.decide(obs, memories=[])

    assert action1.verb == action2.verb
    assert action1.target_id == action2.target_id
    assert meta1["reason"] == meta2["reason"]
    # Teacher must not maintain private mutable state
    assert not hasattr(teacher, "inspected_entity_ids")


def test_working_state_sequence_look_to_exploratory_eat():
    """Verify sequence: unknown contact -> LOOK -> working state updated -> exploratory EAT."""
    teacher = InformationLimitedTeacher()

    ent = PerceivedEntity(
        id="unknown_obj",
        shape=ShapeType.STAR,
        color=ColorType.BLUE,
        entity_type=EntityType.FOOD,
        rel_x=0.1,
        rel_y=0.0,
        distance=0.1,
        is_edible=True,
        is_movable=False,
        is_inspectable=True,
    )

    # Step 1: Initial contact, uninspected
    ws0 = WorkingInteractionState(contact_state=True, recently_inspected=False)
    obs0 = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[ent],
        working_state=ws0,
    )
    act0, meta0 = teacher.decide(obs0, memories=[])
    assert act0.verb == ActionVerb.LOOK
    assert act0.target_id == "unknown_obj"
    assert meta0["reason"] == "unknown_entity_inspect"

    # Step 2: Working state evolves after executing LOOK
    ws1 = update_working_state(
        current=ws0,
        proposed_action=act0,
        executed_action=act0,
        outcome_status=ActionStatus.SUCCESS,
        target_entity=ent,
        is_at_contact=True,
    )
    assert ws1.recently_inspected is True
    assert ws1.last_action == ActionVerb.LOOK
    assert ws1.last_target_shape == ShapeType.STAR
    assert ws1.last_target_color == ColorType.BLUE

    obs1 = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5),
        perceived_entities=[ent],
        working_state=ws1,
    )
    act1, meta1 = teacher.decide(obs1, memories=[])
    assert act1.verb == ActionVerb.EAT
    assert act1.target_id == "unknown_obj"
    assert meta1["reason"] == "exploratory_sample"


def test_neural_input_changes_with_working_state():
    """Changing only working interaction state changes the causal input embeddings."""
    brain = _make_dummy_brain(seed=42)

    ent = PerceivedEntity(
        id="e1",
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        entity_type=EntityType.TOY,
        rel_x=0.1,
        rel_y=0.0,
        distance=0.1,
        is_edible=False,
        is_movable=False,
        is_inspectable=True,
    )
    body = BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.5)

    ws_empty = WorkingInteractionState()
    ws_inspected = WorkingInteractionState(
        last_action=ActionVerb.LOOK,
        last_target_shape=ShapeType.CIRCLE,
        last_target_color=ColorType.RED,
        last_outcome_status=ActionStatus.SUCCESS,
        recently_inspected=True,
        contact_state=True,
    )

    obs_a = Observation(body_state=body, perceived_entities=[ent], working_state=ws_empty)
    obs_b = Observation(body_state=body, perceived_entities=[ent], working_state=ws_inspected)

    batch_a = brain.encoder.encode([obs_a])
    batch_b = brain.encoder.encode([obs_b])

    # Working vectors must differ
    assert not torch.allclose(batch_a.working_vector, batch_b.working_vector)

    # Prefix embeddings through causal brain must differ
    _, _, hidden_a = brain.forward_prefix_and_text(batch_a)
    _, _, hidden_b = brain.forward_prefix_and_text(batch_b)

    assert not torch.allclose(hidden_a, hidden_b, atol=1e-5)


def test_position_stability_working_token_fixed():
    """Working interaction slot is fixed and does not shift query or memory token positions."""
    brain = _make_dummy_brain(seed=42)

    ent = PerceivedEntity(
        id="e1",
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        entity_type=EntityType.TOY,
        rel_x=1.0,
        rel_y=0.0,
        distance=1.0,
        is_edible=False,
        is_movable=False,
        is_inspectable=True,
    )
    obs = Observation(body_state=BodyState(), perceived_entities=[ent])
    batch = brain.encoder.encode([obs])

    _, _, hidden = brain.forward_prefix_and_text(batch)

    # Expected sequence: 1 (body) + 4 (entities) + 1 (caretaker) + 1 (working) + 4 (memories) + 1 (query) = 12
    expected_len = 1 + brain.max_entities + 1 + 1 + brain.max_retrieved_memories + 1
    assert hidden.shape[1] == expected_len

    # Multimodal prefix order check: [BODY, ENTITIES, CARETAKER, WORKING, MEMORIES, QUERY]
    # Caretaker token is at index 1 + brain.max_entities
    caretaker_token_idx = 1 + brain.max_entities
    assert caretaker_token_idx == 5
    # Working interaction token is at index 1 + brain.max_entities + 1
    working_token_idx = 1 + brain.max_entities + 1
    assert working_token_idx == 6
    # Query token is at index expected_len - 1
    query_token_idx = expected_len - 1
    assert query_token_idx == 11


def test_contact_masking_prevents_approach_at_contact():
    """APPROACH cannot be selected on an already-contacted target after validity masking."""
    verb_list = [ActionVerb.LOOK, ActionVerb.APPROACH, ActionVerb.RETREAT, ActionVerb.EAT, ActionVerb.WAIT]
    selector = OrganismActionSelector(verb_list=verb_list, contact_threshold=0.25)

    ent_at_contact = PerceivedEntity(
        id="e_contact",
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        entity_type=EntityType.FOOD,
        rel_x=0.1,
        rel_y=0.0,
        distance=0.1,  # <= 0.25 contact threshold
        is_edible=True,
        is_movable=False,
        is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.2),
        perceived_entities=[ent_at_contact],
    )

    mask = compute_valid_action_mask(obs, verb_list, contact_threshold=0.25)
    app_idx = verb_list.index(ActionVerb.APPROACH)
    assert mask[app_idx].item() is False

    # Force very high APPROACH logits (e.g. 100.0)
    verb_logits = torch.tensor([[0.0, 100.0, 0.0, 5.0, 0.0]])
    target_logits = torch.zeros(1, 10)

    action, telemetry = selector.select_action(
        verb_logits=verb_logits,
        target_logits=target_logits,
        observation=obs,
        slot_to_entity_id=["e_contact"] + [None] * 7,
    )

    # APPROACH must NOT be selected despite 100.0 logit
    assert action.verb != ActionVerb.APPROACH
    assert telemetry.valid_verb_mask["approach"] is False
    assert telemetry.post_mask_verb_probs["approach"] == 0.0


def test_seeded_exploration_determinism_and_divergence():
    """Fixed seed produces deterministic exploratory action; different seed may diverge."""
    verb_list = [ActionVerb.LOOK, ActionVerb.APPROACH, ActionVerb.RETREAT, ActionVerb.EAT, ActionVerb.WAIT]
    ent = PerceivedEntity(
        id="e1",
        shape=ShapeType.CIRCLE,
        color=ColorType.BLUE,
        entity_type=EntityType.FOOD,
        rel_x=0.1,
        rel_y=0.0,
        distance=0.1,
        is_edible=True,
        is_movable=False,
        is_inspectable=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.8),
        perceived_entities=[ent],
    )

    # Uniform logits across valid actions
    v_logits = torch.zeros(1, 5)
    t_logits = torch.zeros(1, 10)

    # Two selectors with identical seed
    sel_1 = OrganismActionSelector(verb_list=verb_list, seed=12345)
    sel_2 = OrganismActionSelector(verb_list=verb_list, seed=12345)

    decisions_1 = [
        sel_1.select_action(v_logits, t_logits, obs, ["e1"] + [None] * 7)[0].verb
        for _ in range(10)
    ]
    decisions_2 = [
        sel_2.select_action(v_logits, t_logits, obs, ["e1"] + [None] * 7)[0].verb
        for _ in range(10)
    ]
    assert decisions_1 == decisions_2

    # Selector with different seed
    sel_3 = OrganismActionSelector(verb_list=verb_list, seed=99999)
    decisions_3 = [
        sel_3.select_action(v_logits, t_logits, obs, ["e1"] + [None] * 7)[0].verb
        for _ in range(10)
    ]
    # Verify exploration probability is positive and non-zero
    _, tele = sel_1.select_action(v_logits, t_logits, obs, ["e1"] + [None] * 7)
    assert tele.exploration_probability > 0.0


def test_no_privileged_truth_in_exploration_or_selection():
    """Action validity mask and exploration probability are invariant to simulator privileged truth."""
    verb_list = [ActionVerb.LOOK, ActionVerb.APPROACH, ActionVerb.RETREAT, ActionVerb.EAT, ActionVerb.WAIT]
    selector = OrganismActionSelector(verb_list=verb_list)

    # Entity A: edible food
    ent_a = PerceivedEntity(
        id="e1",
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
    # Entity B: inedible obstacle with identical observable cues
    ent_b = PerceivedEntity(
        id="e1",
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        entity_type=EntityType.OBSTACLE,
        rel_x=0.1,
        rel_y=0.0,
        distance=0.1,
        is_edible=False,
        is_movable=False,
        is_inspectable=True,
    )

    body = BodyState(energy=0.5, hunger=0.7, fatigue=0.1, curiosity=0.6)
    obs_a = Observation(body_state=body, perceived_entities=[ent_a])
    obs_b = Observation(body_state=body, perceived_entities=[ent_b])

    mask_a = compute_valid_action_mask(obs_a, verb_list)
    mask_b = compute_valid_action_mask(obs_b, verb_list)
    assert torch.equal(mask_a, mask_b)

    v_logits = torch.randn(1, 5)
    t_logits = torch.randn(1, 10)

    selector.set_seed(42)
    act_a, tele_a = selector.select_action(v_logits, t_logits, obs_a, ["e1"] + [None] * 7)
    selector.set_seed(42)
    act_b, tele_b = selector.select_action(v_logits, t_logits, obs_b, ["e1"] + [None] * 7)

    assert tele_a.exploration_probability == tele_b.exploration_probability
    assert act_a.verb == act_b.verb
    assert act_a.target_id == act_b.target_id
