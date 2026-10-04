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


from enum import Enum


class CaretakerGesture(str, Enum):
    """Categorical gesture state of the caretaker hand."""

    NONE = "none"
    POINT = "point"
    TOUCH = "touch"
    HOLD_OBJECT = "hold_object"


@dataclass(frozen=True)
class CaretakerPercept:
    """Structured perception of the diegetic human caretaker hand.

    Observables only: geometry, gesture type, pointed slot, and tactile contact.
    Contains zero privileged sentiment/affordance labels (no friendly, helpful, etc.).
    """

    present: bool = False
    rel_x: float = 0.0
    rel_y: float = 0.0
    distance: float = 0.0
    gesture_type: CaretakerGesture = CaretakerGesture.NONE
    pointed_entity_slot: int = -1  # -1 if none or not in visible slots
    touch_contact: float = 0.0     # 0.0 or 1.0
    pointed_entity_id: Optional[str] = None  # Non-privileged audit field
    held_entity_id: Optional[str] = None     # Non-privileged audit field

    def to_dict(self) -> Dict[str, Any]:
        return {
            "present": self.present,
            "rel_x": self.rel_x,
            "rel_y": self.rel_y,
            "distance": self.distance,
            "gesture_type": self.gesture_type.value if hasattr(self.gesture_type, "value") else str(self.gesture_type),
            "pointed_entity_slot": self.pointed_entity_slot,
            "touch_contact": self.touch_contact,
            "pointed_entity_id": self.pointed_entity_id,
            "held_entity_id": self.held_entity_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CaretakerPercept:
        raw_gesture = data.get("gesture_type", "none")
        try:
            gesture = CaretakerGesture(raw_gesture)
        except ValueError:
            gesture = CaretakerGesture.NONE

        return cls(
            present=bool(data.get("present", False)),
            rel_x=float(data.get("rel_x", 0.0)),
            rel_y=float(data.get("rel_y", 0.0)),
            distance=float(data.get("distance", 0.0)),
            gesture_type=gesture,
            pointed_entity_slot=int(data.get("pointed_entity_slot", -1)),
            touch_contact=float(data.get("touch_contact", 0.0)),
            pointed_entity_id=data.get("pointed_entity_id"),
            held_entity_id=data.get("held_entity_id"),
        )

    def to_vector(
        self,
        max_entities: int = 8,
        max_distance: float = 15.0,
        slot_mappings: Optional[List[Optional[str]]] = None,
    ) -> List[float]:
        """Convert to 18-dimensional numeric feature vector for neural prefix projector.

        Layout:
        - Continuous geometry & touch (5 dims):
            0: present (1.0 or 0.0)
            1: rel_x / max_distance
            2: rel_y / max_distance
            3: distance / max_distance
            4: touch_contact (1.0 or 0.0)
        - Gesture one-hot (4 dims):
            5: NONE
            6: POINT
            7: TOUCH
            8: HOLD_OBJECT
        - Pointed entity slot one-hot (9 dims for max_entities=8):
            9..16: slot 0..7
            17: none (-1 or unassigned)
        Total: 18 dimensions.
        """
        if not self.present:
            return [0.0] * 18

        vec = [0.0] * 18
        vec[0] = 1.0
        vec[1] = self.rel_x / max_distance
        vec[2] = self.rel_y / max_distance
        vec[3] = self.distance / max_distance
        vec[4] = self.touch_contact

        # Gesture one-hot
        g_idx = 0
        if self.gesture_type == CaretakerGesture.POINT:
            g_idx = 1
        elif self.gesture_type == CaretakerGesture.TOUCH:
            g_idx = 2
        elif self.gesture_type == CaretakerGesture.HOLD_OBJECT:
            g_idx = 3
        vec[5 + g_idx] = 1.0

        # Pointed slot index
        slot_idx = self.pointed_entity_slot
        if slot_idx == -1 and self.pointed_entity_id and slot_mappings is not None:
            if self.pointed_entity_id in slot_mappings:
                slot_idx = slot_mappings.index(self.pointed_entity_id)

        if 0 <= slot_idx < max_entities:
            vec[9 + slot_idx] = 1.0
        else:
            vec[9 + max_entities] = 1.0  # Slot 8 = none

        return vec


@dataclass(frozen=True)
class Observation:
    """Complete sensory frame presented to a creature's brain."""

    body_state: BodyState
    perceived_entities: List[PerceivedEntity] = field(default_factory=list)
    attended_target_id: Optional[str] = None
    tick: int = 0
    working_state: Any = field(default=None)
    caretaker: CaretakerPercept = field(default_factory=CaretakerPercept)

    def __post_init__(self) -> None:
        if self.working_state is None:
            from mochi.perception.working_state import WorkingInteractionState

            object.__setattr__(self, "working_state", WorkingInteractionState())
        if self.caretaker is None:
            object.__setattr__(self, "caretaker", CaretakerPercept())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "body_state": self.body_state.to_dict(),
            "perceived_entities": [e.to_dict() for e in self.perceived_entities],
            "attended_target_id": self.attended_target_id,
            "tick": self.tick,
            "working_state": self.working_state.to_dict() if hasattr(self.working_state, "to_dict") else None,
            "caretaker": self.caretaker.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Observation:
        from mochi.perception.working_state import WorkingInteractionState

        ws = (
            WorkingInteractionState.from_dict(data["working_state"])
            if data.get("working_state") is not None
            else WorkingInteractionState()
        )
        ct = (
            CaretakerPercept.from_dict(data["caretaker"])
            if data.get("caretaker") is not None
            else CaretakerPercept()
        )
        return cls(
            body_state=BodyState.from_dict(data["body_state"]),
            perceived_entities=[PerceivedEntity.from_dict(e) for e in data.get("perceived_entities", [])],
            attended_target_id=data.get("attended_target_id"),
            tick=data.get("tick", 0),
            working_state=ws,
            caretaker=ct,
        )
