"""Numerical and categorical sensory encoder for PyTorch models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.perception.observation import Observation


@dataclass
class EncodedSensoryBatch:
    """Tensor representation of sensory inputs suitable for neural models."""

    shape_ids: torch.Tensor       # (batch_size, max_entities) - int64
    color_ids: torch.Tensor       # (batch_size, max_entities) - int64
    type_ids: torch.Tensor        # (batch_size, max_entities) - int64
    spatial_features: torch.Tensor  # (batch_size, max_entities, 6) - float32
    entity_mask: torch.Tensor     # (batch_size, max_entities) - bool (True = valid entity)
    body_vector: torch.Tensor     # (batch_size, 4) - float32
    slot_to_entity_id: List[List[Optional[str]]]  # [batch_idx][slot_idx] -> entity_id or None


class SensoryEncoder:
    """Encodes structured non-linguistic observations into PyTorch tensors."""

    SHAPE_MAP: Dict[ShapeType, int] = {
        ShapeType.CIRCLE: 0,
        ShapeType.SQUARE: 1,
        ShapeType.TRIANGLE: 2,
        ShapeType.STAR: 3,
    }

    COLOR_MAP: Dict[ColorType, int] = {
        ColorType.RED: 0,
        ColorType.BLUE: 1,
        ColorType.GREEN: 2,
        ColorType.YELLOW: 3,
    }

    TYPE_MAP: Dict[EntityType, int] = {
        EntityType.FOOD: 0,
        EntityType.TOY: 1,
        EntityType.CREATURE: 2,
        EntityType.OBSTACLE: 3,
    }

    def __init__(self, max_entities: int = 8, max_distance: float = 15.0) -> None:
        self.max_entities = max_entities
        self.max_distance = max_distance

    def encode(self, observations: Sequence[Observation]) -> EncodedSensoryBatch:
        """Batch encode observations into aligned PyTorch tensors."""
        batch_size = len(observations)
        max_ent = self.max_entities

        shape_ids = torch.zeros((batch_size, max_ent), dtype=torch.long)
        color_ids = torch.zeros((batch_size, max_ent), dtype=torch.long)
        type_ids = torch.zeros((batch_size, max_ent), dtype=torch.long)
        spatial_features = torch.zeros((batch_size, max_ent, 6), dtype=torch.float32)
        entity_mask = torch.zeros((batch_size, max_ent), dtype=torch.bool)
        body_vectors = torch.zeros((batch_size, 4), dtype=torch.float32)

        slot_mappings: List[List[Optional[str]]] = []

        for b_idx, obs in enumerate(observations):
            # Encode body state
            body_vectors[b_idx, 0] = obs.body_state.energy
            body_vectors[b_idx, 1] = obs.body_state.hunger
            body_vectors[b_idx, 2] = obs.body_state.fatigue
            body_vectors[b_idx, 3] = obs.body_state.curiosity

            slots: List[Optional[str]] = [None] * max_ent

            # Sort perceived entities by distance so closest occupy first slots
            sorted_entities = sorted(obs.perceived_entities, key=lambda e: e.distance)

            for s_idx, entity in enumerate(sorted_entities[:max_ent]):
                shape_ids[b_idx, s_idx] = self.SHAPE_MAP.get(entity.shape, 0)
                color_ids[b_idx, s_idx] = self.COLOR_MAP.get(entity.color, 0)
                type_ids[b_idx, s_idx] = self.TYPE_MAP.get(entity.entity_type, 0)

                # Normalized spatial features
                norm_dx = entity.rel_x / self.max_distance
                norm_dy = entity.rel_y / self.max_distance
                norm_dist = entity.distance / self.max_distance

                spatial_features[b_idx, s_idx, 0] = norm_dx
                spatial_features[b_idx, s_idx, 1] = norm_dy
                spatial_features[b_idx, s_idx, 2] = norm_dist
                spatial_features[b_idx, s_idx, 3] = 1.0 if entity.is_edible else 0.0
                spatial_features[b_idx, s_idx, 4] = 1.0 if entity.is_movable else 0.0
                spatial_features[b_idx, s_idx, 5] = 1.0 if entity.is_inspectable else 0.0

                entity_mask[b_idx, s_idx] = True
                slots[s_idx] = entity.id

            slot_mappings.append(slots)

        return EncodedSensoryBatch(
            shape_ids=shape_ids,
            color_ids=color_ids,
            type_ids=type_ids,
            spatial_features=spatial_features,
            entity_mask=entity_mask,
            body_vector=body_vectors,
            slot_to_entity_id=slot_mappings,
        )
