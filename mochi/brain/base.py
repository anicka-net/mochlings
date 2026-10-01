"""Abstract base interfaces for Project Mochi brain controllers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from mochi.actions.schema import Action
from mochi.perception.observation import Observation


class BrainInterface(ABC):
    """Modular controller interface for an artificial organism's mind."""

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> None:
        """Reset internal episodic state or caches with an optional seed."""
        pass

    @abstractmethod
    def decide(self, observation: Observation) -> Action:
        """Process structured sensory observation and propose a validated action."""
        pass

    def get_model_input_summary(self, observation: Observation) -> Dict[str, Any]:
        """Produce structured representation summary for scientific logging."""
        return {
            "num_perceived_entities": len(observation.perceived_entities),
            "body_state": observation.body_state.as_vector(),
            "attended_target_id": observation.attended_target_id,
        }
