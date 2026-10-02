"""Tests for MochiCausalBrain, non-linguistic structured prefixes, and action safety."""

from pathlib import Path

import torch
from transformers import GPT2Config

from mochi.actions.schema import Action, ActionVerb
from mochi.brain.causal import MochiCausalBrain, RollingInteractionContext
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import Observation, PerceivedEntity


def get_tiny_test_causal_brain() -> MochiCausalBrain:
    """Helper creating a lightweight 2-layer causal brain for instant CPU unit tests."""
    tiny_cfg = GPT2Config(
        vocab_size=500,
        n_positions=128,
        n_embd=64,
        n_layer=2,
        n_head=2,
        bos_token_id=0,
        eos_token_id=0,
    )
    return MochiCausalBrain(config=tiny_cfg, max_entities=4, device="cpu", seed=42)


def test_causal_brain_instantiation_and_device():
    """Verify clean instantiation on CPU with parameter counts."""
    brain = get_tiny_test_causal_brain()
    assert brain.device == torch.device("cpu")
    assert brain.parameter_count() > 10000

    for param in brain.parameters():
        assert param.device == torch.device("cpu")


def test_invariant_visually_identical_entities_produce_identical_prefix_embeddings():
    """CRITICAL INVARIANT TEST:
    Two visually identical entities with different hidden simulator meanings
    must produce identical sensory prefix embeddings before interaction/history
    provides evidence distinguishing them.
    """
    brain = get_tiny_test_causal_brain()
    encoder = SensoryEncoder(max_entities=2)

    # Identical observable traits (shape, color, relative geometry)
    observable_kwargs = dict(
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        rel_x=2.0,
        rel_y=1.0,
        distance=2.236,
    )

    # Entity A: Food with high nutrition
    food_entity = PerceivedEntity(
        id="sweet_berry",
        entity_type=EntityType.FOOD,
        is_edible=True,
        is_movable=True,
        is_inspectable=True,
        **observable_kwargs,
    )

    # Entity B: Inedible Toy block
    toy_entity = PerceivedEntity(
        id="painted_rock",
        entity_type=EntityType.TOY,
        is_edible=False,
        is_movable=False,
        is_inspectable=False,
        **observable_kwargs,
    )

    body = BodyState(energy=0.8, hunger=0.2)
    obs_food = Observation(body_state=body, perceived_entities=[food_entity])
    obs_toy = Observation(body_state=body, perceived_entities=[toy_entity])

    batch_food = encoder.encode([obs_food])
    batch_toy = encoder.encode([obs_toy])

    # Project through EntityPrefixProjector
    with torch.no_grad():
        emb_food = brain.entity_projector(
            batch_food.shape_ids, batch_food.color_ids, batch_food.spatial_features
        )
        emb_toy = brain.entity_projector(
            batch_toy.shape_ids, batch_toy.color_ids, batch_toy.spatial_features
        )

    # MUST be bit-exact equal!
    assert torch.allclose(emb_food, emb_toy, atol=1e-7), (
        "Invariant violated: EntityPrefixProjector leaked hidden simulator semantics!"
    )


def test_structured_prefix_forward_and_action_pointer_bounds():
    """Verify multimodal causal forward pass with text and entity pointer masking."""
    brain = get_tiny_test_causal_brain()

    obs = Observation(
        body_state=BodyState(energy=0.7, hunger=0.3),
        perceived_entities=[
            PerceivedEntity(
                id="target_alpha",
                shape=ShapeType.STAR,
                color=ColorType.BLUE,
                entity_type=EntityType.TOY,
                rel_x=1.5,
                rel_y=0.5,
                distance=1.58,
                is_edible=False,
                is_movable=True,
                is_inspectable=True,
            )
        ],
    )

    batch = brain.encoder.encode([obs])
    dummy_text_ids = torch.tensor([[10, 25, 42]], dtype=torch.long)

    verb_logits, target_logits, last_hidden = brain.forward_prefix_and_text(batch, dummy_text_ids)

    # Verb logits: [B, 5]
    assert verb_logits.shape == (1, len(ActionVerb))
    # Target logits: [B, 1 + max_entities] = [1, 5]
    assert target_logits.shape == (1, 5)

    # Inactive slots (indices 2, 3, 4 -> slot 1, 2, 3) must be masked to -1e9
    assert target_logits[0, 2].item() < -1e8
    assert target_logits[0, 3].item() < -1e8
    assert target_logits[0, 4].item() < -1e8

    # decide() returns typed Action
    action = brain.decide(obs)
    assert isinstance(action, Action)
    assert isinstance(action.verb, ActionVerb)
    if action.target_id is not None:
        assert action.target_id == "target_alpha"


def test_rolling_interaction_context():
    """Verify bounded rolling context window management."""
    ctx = RollingInteractionContext(max_tokens=6)
    ctx.append_tokens([1, 2, 3])
    assert len(ctx) == 3

    ctx.append_tokens([4, 5, 6, 7, 8])
    assert len(ctx) == 6
    assert ctx.token_ids == [3, 4, 5, 6, 7, 8]  # Oldest dropped

    ctx.clear()
    assert len(ctx) == 0


def test_causal_brain_save_load_weights_cpu(tmp_path: Path):
    """Verify safe CPU persistence of causal brain parameters."""
    brain = get_tiny_test_causal_brain()
    ckpt_path = tmp_path / "causal_weights.pt"
    brain.save_weights(ckpt_path)

    assert ckpt_path.exists()

    brain_loaded = get_tiny_test_causal_brain()
    brain_loaded.load_weights(ckpt_path, map_location="cpu")

    for p1, p2 in zip(brain.parameters(), brain_loaded.parameters()):
        assert torch.allclose(p1, p2)
        assert p2.device == torch.device("cpu")
