"""Scientific telemetry schemas tracking the seven epistemic dimensions per tick."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class StepRecord:
    """Rigorous audit record of a single simulation tick.

    Explicitly separates all seven epistemic dimensions:
    1. Ground truth world state
    2. Sensory observation
    3. Organism body state
    4. Model input representations
    5. Proposed action
    6. Executed action
    7. Environmental outcome & physiological delta
    """

    tick: int
    world_state: Dict[str, Any]
    sensory_observation: Dict[str, Any]
    body_state: Dict[str, float]
    model_input: Dict[str, Any]
    proposed_action: Dict[str, Any]
    executed_action: Dict[str, Any]
    outcome: Dict[str, Any]
    memory_state: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        res = {
            "tick": self.tick,
            "world_state": self.world_state,
            "sensory_observation": self.sensory_observation,
            "body_state": self.body_state,
            "model_input": self.model_input,
            "proposed_action": self.proposed_action,
            "executed_action": self.executed_action,
            "outcome": self.outcome,
        }
        if self.memory_state is not None:
            res["memory_state"] = self.memory_state
        return res

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> StepRecord:
        return cls(
            tick=data["tick"],
            world_state=data["world_state"],
            sensory_observation=data["sensory_observation"],
            body_state=data["body_state"],
            model_input=data["model_input"],
            proposed_action=data["proposed_action"],
            executed_action=data["executed_action"],
            outcome=data["outcome"],
            memory_state=data.get("memory_state"),
        )

