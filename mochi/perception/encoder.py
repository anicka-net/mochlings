"""Numerical and categorical sensory encoder for PyTorch models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

from mochi.core.entities import ColorType, ShapeType
from mochi.perception.observation import Observation


@dataclass
class EncodedSensoryBatch:
    """Tensor representation of sensory inputs suitable for neural models.

    This batch deliberately excludes privileged world-semantic labels such as
    ``EntityType`` and affordance truth (for example, ``is_edible``). Learned
    controllers must infer useful object properties from observable features
    and interaction outcomes rather than reading simulator answer keys.
    """

    shape_ids: torch.Tensor       # (batch_size, max_entities) - int64
    color_ids: torch.Tensor       # (batch_size, max_entities) - int64
    spatial_features: torch.Tensor  # (batch_size, max_entities, 3) - float32
    entity_mask: torch.Tensor     # (batch_size, max_entities) - bool (True = valid entity)
    body_vector: torch.Tensor     # (batch_size, 4) - float32
    working_vector: torch.Tensor  # (batch_size, 21) - float32
    caretaker_vector: torch.Tensor  # (batch_size, 18) - float32
    caretaker_mask: torch.Tensor    # (batch_size, 1) - bool
    slot_to_entity_id: List[List[Optional[str]]]  # [batch_idx][slot_idx] -> entity_id or None


class SensoryEncoder:
    """Encode grounded, non-linguistic *observable* features into tensors.

    ``Observation`` currently carries some simulator truth for audit tooling and
    the privileged heuristic baseline. This encoder is the trust boundary for
    learned controllers and intentionally ignores semantic entity type,
    edibility, movability, inspectability, nutrition, and object names.
    """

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

    def __init__(self, max_entities: int = 8, max_distance: float = 15.0) -> None:
        self.max_entities = max_entities
        self.max_distance = max_distance

    def encode(self, observations: Sequence[Observation]) -> EncodedSensoryBatch:
        """Batch encode observations into aligned PyTorch tensors."""
        batch_size = len(observations)
        max_ent = self.max_entities

        shape_ids = torch.zeros((batch_size, max_ent), dtype=torch.long)
        color_ids = torch.zeros((batch_size, max_ent), dtype=torch.long)
        spatial_features = torch.zeros((batch_size, max_ent, 3), dtype=torch.float32)
        entity_mask = torch.zeros((batch_size, max_ent), dtype=torch.bool)
        body_vectors = torch.zeros((batch_size, 4), dtype=torch.float32)
        working_vectors = torch.zeros((batch_size, 21), dtype=torch.float32)
        caretaker_vectors = torch.zeros((batch_size, 18), dtype=torch.float32)
        caretaker_masks = torch.zeros((batch_size, 1), dtype=torch.bool)

        slot_mappings: List[List[Optional[str]]] = []

        for b_idx, obs in enumerate(observations):
            body_vectors[b_idx, 0] = obs.body_state.energy
            body_vectors[b_idx, 1] = obs.body_state.hunger
            body_vectors[b_idx, 2] = obs.body_state.fatigue
            body_vectors[b_idx, 3] = obs.body_state.curiosity

            if hasattr(obs, "working_state") and obs.working_state is not None and hasattr(obs.working_state, "to_vector"):
                working_vectors[b_idx] = torch.tensor(obs.working_state.to_vector(), dtype=torch.float32)

            slots: List[Optional[str]] = [None] * max_ent

            # Distance ordering is observable and gives stable slots. It is not
            # a semantic label and therefore does not leak simulator ground truth.
            sorted_entities = sorted(obs.perceived_entities, key=lambda e: e.distance)

            for s_idx, entity in enumerate(sorted_entities[:max_ent]):
                shape_ids[b_idx, s_idx] = self.SHAPE_MAP.get(entity.shape, 0)
                color_ids[b_idx, s_idx] = self.COLOR_MAP.get(entity.color, 0)

                # Only observable relative geometry enters the neural controller.
                spatial_features[b_idx, s_idx, 0] = entity.rel_x / self.max_distance
                spatial_features[b_idx, s_idx, 1] = entity.rel_y / self.max_distance
                spatial_features[b_idx, s_idx, 2] = entity.distance / self.max_distance

                entity_mask[b_idx, s_idx] = True
                slots[s_idx] = entity.id

            slot_mappings.append(slots)

            if hasattr(obs, "caretaker") and obs.caretaker is not None and getattr(obs.caretaker, "present", False):
                caretaker_masks[b_idx, 0] = True
                caretaker_vectors[b_idx] = torch.tensor(
                    obs.caretaker.to_vector(
                        max_entities=self.max_entities,
                        max_distance=self.max_distance,
                        slot_mappings=slots,
                    ),
                    dtype=torch.float32,
                )

        return EncodedSensoryBatch(
            shape_ids=shape_ids,
            color_ids=color_ids,
            spatial_features=spatial_features,
            entity_mask=entity_mask,
            body_vector=body_vectors,
            working_vector=working_vectors,
            caretaker_vector=caretaker_vectors,
            caretaker_mask=caretaker_masks,
            slot_to_entity_id=slot_mappings,
        )
