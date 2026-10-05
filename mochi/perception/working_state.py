"""Working interaction state representing bounded, short-term interaction history."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.core.entities import ColorType, ShapeType
from mochi.perception.observation import PerceivedEntity


@dataclass(frozen=True)
class WorkingInteractionState:
    """Bounded, short-term working state recording recent interaction history.

    CRITICAL INVARIANTS:
    1. Bounded size (single interaction record, age in ticks, contact flag).
    2. 100% deterministic, reset on episode reset.
    3. NO simulator hidden semantics: strictly observable perceptual features
       (shape, color, distance flag) and action outcomes.
    4. Identically available to teacher reference policy and neural student.
    """

    last_action: Optional[ActionVerb] = None
    last_target_shape: Optional[ShapeType] = None
    last_target_color: Optional[ColorType] = None
    last_outcome_status: Optional[ActionStatus] = None
    ticks_since_action: int = 0
    recently_inspected: bool = False
    contact_state: bool = False  # True if currently within contact threshold with an entity

    # Dimensionality constants for numeric tensor projection
    NUM_VERBS = 5      # look, approach, retreat, eat, wait
    NUM_SHAPES = 4     # circle, square, triangle, star
    NUM_COLORS = 4     # red, blue, green, yellow
    NUM_STATUSES = 5   # success, rejected_not_edible, rejected_out_of_range, already_at_target, clamped_to_wait
    VECTOR_DIM = 21    # 5 + 4 + 4 + 5 + 1 (ticks) + 1 (recently_inspected) + 1 (contact_state)

    def matches_target(self, entity: PerceivedEntity) -> bool:
        """Check if recent interaction was directed at an entity of the same observable appearance."""
        if self.last_target_shape is None or self.last_target_color is None:
            return False
        return self.last_target_shape == entity.shape and self.last_target_color == entity.color

    def to_vector(self) -> List[float]:
        """Convert working interaction state into a fixed 21-dimensional float vector.

        Format:
        - [0..4]: One-hot action verb (look, approach, retreat, eat, wait)
        - [5..8]: One-hot target shape (circle, square, triangle, star)
        - [9..12]: One-hot target color (red, blue, green, yellow)
        - [13..17]: One-hot outcome status (success, rejected_not_edible, rejected_out_of_range, already_at_target, clamped_to_wait)
        - [18]: Normalized ticks since action: min(ticks, 10) / 10.0
        - [19]: recently_inspected flag (1.0 or 0.0)
        - [20]: contact_state flag (1.0 or 0.0)
        """
        vec = [0.0] * self.VECTOR_DIM

        # 1. Action Verb One-Hot
        if self.last_action is not None:
            verb_map = {
                ActionVerb.LOOK: 0,
                ActionVerb.APPROACH: 1,
                ActionVerb.RETREAT: 2,
                ActionVerb.EAT: 3,
                ActionVerb.PUSH: 3,
                ActionVerb.WAIT: 4,
            }
            if self.last_action in verb_map:
                vec[verb_map[self.last_action]] = 1.0

        # 2. Target Shape One-Hot
        if self.last_target_shape is not None:
            shape_map = {
                ShapeType.CIRCLE: 5,
                ShapeType.SQUARE: 6,
                ShapeType.TRIANGLE: 7,
                ShapeType.STAR: 8,
            }
            if self.last_target_shape in shape_map:
                vec[shape_map[self.last_target_shape]] = 1.0

        # 3. Target Color One-Hot
        if self.last_target_color is not None:
            color_map = {
                ColorType.RED: 9,
                ColorType.BLUE: 10,
                ColorType.GREEN: 11,
                ColorType.YELLOW: 12,
            }
            if self.last_target_color in color_map:
                vec[color_map[self.last_target_color]] = 1.0

        # 4. Outcome Status One-Hot
        if self.last_outcome_status is not None:
            status_map = {
                ActionStatus.SUCCESS: 13,
                ActionStatus.REJECTED_NOT_EDIBLE: 14,
                ActionStatus.REJECTED_NOT_MOVABLE: 14,
                ActionStatus.REJECTED_OUT_OF_RANGE: 15,
                ActionStatus.ALREADY_AT_TARGET: 16,
                ActionStatus.CLAMPED_TO_WAIT: 17,
            }
            if self.last_outcome_status in status_map:
                vec[status_map[self.last_outcome_status]] = 1.0

        # 5. Continuous & Flag features
        vec[18] = min(float(self.ticks_since_action), 10.0) / 10.0
        vec[19] = 1.0 if self.recently_inspected else 0.0
        vec[20] = 1.0 if self.contact_state else 0.0

        return vec

    def to_dict(self) -> Dict[str, Any]:
        return {
            "last_action": self.last_action.value if self.last_action else None,
            "last_target_shape": self.last_target_shape.value if self.last_target_shape else None,
            "last_target_color": self.last_target_color.value if self.last_target_color else None,
            "last_outcome_status": self.last_outcome_status.value if self.last_outcome_status else None,
            "ticks_since_action": self.ticks_since_action,
            "recently_inspected": self.recently_inspected,
            "contact_state": self.contact_state,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> WorkingInteractionState:
        return cls(
            last_action=ActionVerb(data["last_action"]) if data.get("last_action") else None,
            last_target_shape=ShapeType(data["last_target_shape"]) if data.get("last_target_shape") else None,
            last_target_color=ColorType(data["last_target_color"]) if data.get("last_target_color") else None,
            last_outcome_status=ActionStatus(data["last_outcome_status"]) if data.get("last_outcome_status") else None,
            ticks_since_action=int(data.get("ticks_since_action", 0)),
            recently_inspected=bool(data.get("recently_inspected", False)),
            contact_state=bool(data.get("contact_state", False)),
        )


def update_working_state(
    current: WorkingInteractionState,
    proposed_action: Action,
    executed_action: Action,
    outcome_status: ActionStatus,
    target_entity: Optional[PerceivedEntity],
    is_at_contact: bool,
) -> WorkingInteractionState:
    """Compute deterministic next working interaction state given action outcomes."""
    # Attribute failure to the proposed intent, success to executed
    effective_verb = (
        executed_action.verb
        if outcome_status == ActionStatus.SUCCESS
        else proposed_action.verb
    )

    # Determine inspection persistence
    recently_inspected = False
    if effective_verb == ActionVerb.LOOK and outcome_status == ActionStatus.SUCCESS and target_entity is not None:
        recently_inspected = True
    elif effective_verb == ActionVerb.WAIT and current.recently_inspected and current.ticks_since_action < 2:
        # A brief WAIT does not immediately purge recent inspection
        recently_inspected = True

    shape = target_entity.shape if target_entity is not None else current.last_target_shape
    color = target_entity.color if target_entity is not None else current.last_target_color

    return WorkingInteractionState(
        last_action=effective_verb,
        last_target_shape=shape,
        last_target_color=color,
        last_outcome_status=outcome_status,
        ticks_since_action=0 if effective_verb != ActionVerb.WAIT else current.ticks_since_action + 1,
        recently_inspected=recently_inspected,
        contact_state=is_at_contact,
    )
