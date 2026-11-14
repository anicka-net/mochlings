"""Action schema, verb enumeration, and outcome structures for Project Mochi."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional


class ActionVerb(str, Enum):
    """Constrained action primitives available to Mochling organisms."""

    LOOK = "look"
    APPROACH = "approach"
    RETREAT = "retreat"
    EAT = "eat"
    PUSH = "push"
    WAIT = "wait"


class ActionStatus(str, Enum):
    """Validation and execution status of a proposed action."""

    SUCCESS = "success"
    ALREADY_AT_TARGET = "already_at_target"
    REJECTED_OUT_OF_RANGE = "rejected_out_of_range"
    REJECTED_NOT_EDIBLE = "rejected_not_edible"
    REJECTED_NOT_MOVABLE = "rejected_not_movable"
    REJECTED_UNKNOWN_TARGET = "rejected_unknown_target"
    REJECTED_MISSING_TARGET = "rejected_missing_target"
    CLAMPED_TO_WAIT = "clamped_to_wait"
    # World-executed body rest (cozy-v1 fatigue reflex): the neural proposal
    # was computed and audited, but the world executed a typed WAIT instead.
    PHYSIOLOGICAL_REST = "physiological_rest"
    # World-executed nonlethal energy exhaustion (cozy-v2): the body cannot act
    # and recovers passively. The neural proposal was computed and audited in
    # full; it is not an error and not a learned response.
    PHYSIOLOGICAL_EXHAUSTION = "physiological_exhaustion"
    FAMILY_CEREMONY = "family_ceremony"
    CARETAKER_INTERVENTION = "caretaker_intervention"


@dataclass(frozen=True)
class Action:
    """Strongly-typed action command emitted by a controller or policy."""

    verb: ActionVerb
    target_id: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.verb, str) and not isinstance(self.verb, ActionVerb):
            try:
                object.__setattr__(self, "verb", ActionVerb(self.verb.lower()))
            except ValueError as e:
                raise ValueError(f"Invalid ActionVerb '{self.verb}'. Allowed: {[v.value for v in ActionVerb]}") from e
        elif not isinstance(self.verb, ActionVerb):
            raise TypeError(f"Action.verb must be an ActionVerb enum or string, got {type(self.verb)}")

        if self.target_id is not None and not isinstance(self.target_id, str):
            raise TypeError(f"Action.target_id must be None or str, got {type(self.target_id)}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verb": self.verb.value,
            "target_id": self.target_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Action:
        return cls(
            verb=ActionVerb(data["verb"]),
            target_id=data.get("target_id"),
        )


@dataclass(frozen=True)
class ActionOutcome:
    """Result of an action execution after simulation validation."""

    proposed_action: Action
    executed_action: Action
    status: ActionStatus
    nutrition_gained: float = 0.0
    displacement: float = 0.0
    reward: float = 0.0
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposed_action": self.proposed_action.to_dict(),
            "executed_action": self.executed_action.to_dict(),
            "status": self.status.value,
            "nutrition_gained": self.nutrition_gained,
            "displacement": self.displacement,
            "reward": self.reward,
            "message": self.message,
        }
