"""Tests verifying brain controllers, transformer architectures, and safety invariants."""

import torch

from mochi.actions.schema import Action, ActionVerb
from mochi.brain.heuristic import HeuristicBrain
from mochi.brain.transformer import MochiTransformerBrain
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.perception.observation import Observation, PerceivedEntity


def test_heuristic_brain_seeks_food_when_hungry():
    """Heuristic brain prioritizes food approach and eating when hungry."""
    brain = HeuristicBrain(reach_distance=1.0)

    # 1. Close food -> eat
    obs_near = Observation(
        body_state=BodyState(hunger=0.8, energy=0.2),
        perceived_entities=[
            PerceivedEntity(
                id="food_near",
                shape=ShapeType.CIRCLE,
                color=ColorType.RED,
                entity_type=EntityType.FOOD,
                rel_x=0.5,
                rel_y=0.0,
                distance=0.5,
                is_edible=True,
                is_movable=True,
                is_inspectable=True,
            )
        ],
    )
    action = brain.decide(obs_near)
    assert action.verb == ActionVerb.EAT
    assert action.target_id == "food_near"

    # 2. Far food -> approach
    obs_far = Observation(
        body_state=BodyState(hunger=0.8, energy=0.2),
        perceived_entities=[
            PerceivedEntity(
                id="food_far",
                shape=ShapeType.CIRCLE,
                color=ColorType.RED,
                entity_type=EntityType.FOOD,
                rel_x=5.0,
                rel_y=0.0,
                distance=5.0,
                is_edible=True,
                is_movable=True,
                is_inspectable=True,
            )
        ],
    )
    action_far = brain.decide(obs_far)
    assert action_far.verb == ActionVerb.APPROACH
    assert action_far.target_id == "food_far"


def test_transformer_brain_forward_and_action_safety():
    """TransformerBrain forward pass must obey shapes and cannot escape Action schema."""
    brain = MochiTransformerBrain(d_model=32, nhead=2, num_layers=1, dim_feedforward=64, max_entities=4)

    obs = Observation(
        body_state=BodyState(energy=0.7, hunger=0.3, fatigue=0.2, curiosity=0.5),
        perceived_entities=[
            PerceivedEntity(
                id="item_a",
                shape=ShapeType.CIRCLE,
                color=ColorType.RED,
                entity_type=EntityType.FOOD,
                rel_x=1.0,
                rel_y=0.5,
                distance=1.118,
                is_edible=True,
                is_movable=True,
                is_inspectable=True,
            ),
            PerceivedEntity(
                id="item_b",
                shape=ShapeType.STAR,
                color=ColorType.BLUE,
                entity_type=EntityType.TOY,
                rel_x=-2.0,
                rel_y=1.0,
                distance=2.236,
                is_edible=False,
                is_movable=True,
                is_inspectable=True,
            ),
        ],
    )

    batch = brain.encoder.encode([obs])
    verb_logits, target_logits = brain(batch)

    # Verb logits: [1, 5]
    assert verb_logits.shape == (1, len(ActionVerb))
    # Target logits: [1, 1 + max_entities] = [1, 5]
    assert target_logits.shape == (1, 5)

    # Padded slots (index 2 and 3 -> slot_idx 3 and 4 in target_logits) must be masked to -1e9
    assert target_logits[0, 3].item() < -1e8
    assert target_logits[0, 4].item() < -1e8

    # decide() must produce a typed Action with target in perceived entities or None
    action = brain.decide(obs)
    assert isinstance(action, Action)
    assert isinstance(action.verb, ActionVerb)
    if action.target_id is not None:
        assert action.target_id in ("item_a", "item_b")


def test_transformer_brain_parameter_counts():
    """Verify parameter count calculation for tiny and scaled configurations."""
    tiny = MochiTransformerBrain(d_model=32, nhead=2, num_layers=1, dim_feedforward=64)
    assert tiny.parameter_count() > 5000
    assert tiny.parameter_count() < 100000

    standard = MochiTransformerBrain(d_model=64, nhead=4, num_layers=2, dim_feedforward=128)
    assert standard.parameter_count() > 50000
    assert standard.parameter_count() < 500000
