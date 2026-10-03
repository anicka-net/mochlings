"""Structured sensory observations and perceptual representation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState


@dataclass(frozen=True)
class PerceivedEntity:
    """Structured perception of an entity within the sensory field.

    Crucially non-linguistic: grounded in categorical and geometric features.
    """

    id: str
    shape: ShapeType
    color: ColorType
    entity_type: EntityType
    rel_x: float
    rel_y: float
    distance: float
    is_edible: bool
    is_movable: bool
    is_inspectable: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "shape": self.shape.value,
            "color": self.color.value,
            "entity_type": self.entity_type.value,
            "rel_x": self.rel_x,
            "rel_y": self.rel_y,
            "distance": self.distance,
            "is_edible": self.is_edible,
            "is_movable": self.is_movable,
            "is_inspectable": self.is_inspectable,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PerceivedEntity:
        return cls(
            id=data["id"],
            shape=ShapeType(data["shape"]),
            color=ColorType(data["color"]),
            entity_type=EntityType(data["entity_type"]),
            rel_x=float(data["rel_x"]),
            rel_y=float(data["rel_y"]),
            distance=float(data["distance"]),
            is_edible=bool(data["is_edible"]),
            is_movable=bool(data["is_movable"]),
            is_inspectable=bool(data["is_inspectable"]),
        )


@dataclass(frozen=True)
class Observation:
    """Complete sensory frame presented to a creature's brain."""

    body_state: BodyState
    perceived_entities: List[PerceivedEntity] = field(default_factory=list)
    attended_target_id: Optional[str] = None
    tick: int = 0
    working_state: Any = field(default=None)

    def __post_init__(self) -> None:
        if self.working_state is None:
            from mochi.perception.working_state import WorkingInteractionState

            object.__setattr__(self, "working_state", WorkingInteractionState())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "body_state": self.body_state.to_dict(),
            "perceived_entities": [e.to_dict() for e in self.perceived_entities],
            "attended_target_id": self.attended_target_id,
            "tick": self.tick,
            "working_state": self.working_state.to_dict() if hasattr(self.working_state, "to_dict") else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Observation:
        from mochi.perception.working_state import WorkingInteractionState

        ws = (
            WorkingInteractionState.from_dict(data["working_state"])
            if data.get("working_state") is not None
            else WorkingInteractionState()
        )
        return cls(
            body_state=BodyState.from_dict(data["body_state"]),
            perceived_entities=[PerceivedEntity.from_dict(e) for e in data.get("perceived_entities", [])],
            attended_target_id=data.get("attended_target_id"),
            tick=data.get("tick", 0),
            working_state=ws,
        )
