"""Tests verifying grounded perception, range limits, and numerical encoding."""

import torch

from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import Observation, PerceivedEntity
from mochi.sim.world import ToyWorld


def test_sensory_filtering_by_view_distance():
    """Entities outside view_distance must not be perceived."""
    world = ToyWorld(view_distance=5.0)
    world.reset()

    # Move creature far into bottom-left corner
    world.creature_pos = world.creature_pos.__class__(0.5, 0.5)
    obs = world.get_observation()

    # All default entities are positioned near center (around 10.0, 10.0), so none should be visible
    assert len(obs.perceived_entities) == 0


def test_sensory_encoder_tensor_shapes_and_types():
    """SensoryEncoder must generate properly shaped and typed PyTorch tensors."""
    encoder = SensoryEncoder(max_entities=6, max_distance=15.0)

    entities = [
        PerceivedEntity(
            id="berry_1",
            shape=ShapeType.CIRCLE,
            color=ColorType.RED,
            entity_type=EntityType.FOOD,
            rel_x=2.0,
            rel_y=1.0,
            distance=2.236,
            is_edible=True,
            is_movable=True,
            is_inspectable=True,
        ),
        PerceivedEntity(
            id="toy_star",
            shape=ShapeType.STAR,
            color=ColorType.BLUE,
            entity_type=EntityType.TOY,
            rel_x=-1.5,
            rel_y=3.0,
            distance=3.354,
            is_edible=False,
            is_movable=True,
            is_inspectable=True,
        ),
    ]

    obs = Observation(
        body_state=BodyState(energy=0.75, hunger=0.25, fatigue=0.1, curiosity=0.6),
        perceived_entities=entities,
        tick=1,
    )

    batch = encoder.encode([obs])

    assert batch.shape_ids.shape == (1, 6)
    assert batch.color_ids.shape == (1, 6)
    assert batch.type_ids.shape == (1, 6)
    assert batch.spatial_features.shape == (1, 6, 6)
    assert batch.entity_mask.shape == (1, 6)
    assert batch.body_vector.shape == (1, 4)

    # Active entity masks
    assert batch.entity_mask[0, 0].item() is True
    assert batch.entity_mask[0, 1].item() is True
    assert batch.entity_mask[0, 2].item() is False  # padded slot

    # Slot to entity id mapping
    assert batch.slot_to_entity_id[0][0] == "berry_1"
    assert batch.slot_to_entity_id[0][1] == "toy_star"
    assert batch.slot_to_entity_id[0][2] is None
