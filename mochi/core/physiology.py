"""Autonomous physiological state machine for Project Mochi organisms."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class BodyState:
    """Immutable snapshot of internal organism homeostatic variables.

    All drive values are strictly normalized within [0.0, 1.0].
    """

    energy: float = 0.8
    hunger: float = 0.2
    fatigue: float = 0.1
    curiosity: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "energy", float(max(0.0, min(1.0, self.energy))))
        object.__setattr__(self, "hunger", float(max(0.0, min(1.0, self.hunger))))
        object.__setattr__(self, "fatigue", float(max(0.0, min(1.0, self.fatigue))))
        object.__setattr__(self, "curiosity", float(max(0.0, min(1.0, self.curiosity))))

    def as_vector(self) -> Tuple[float, float, float, float]:
        """Return canonical 4D feature tuple (energy, hunger, fatigue, curiosity)."""
        return (self.energy, self.hunger, self.fatigue, self.curiosity)

    def to_dict(self) -> Dict[str, float]:
        return {
            "energy": self.energy,
            "hunger": self.hunger,
            "fatigue": self.fatigue,
            "curiosity": self.curiosity,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BodyState:
        return cls(
            energy=data.get("energy", 0.8),
            hunger=data.get("hunger", 0.2),
            fatigue=data.get("fatigue", 0.1),
            curiosity=data.get("curiosity", 0.5),
        )


class PhysiologyEngine:
    """Simulates autonomous biological updates and metabolic transitions."""

    def __init__(
        self,
        base_metabolism: float = 0.005,
        movement_energy_cost: float = 0.02,
        wait_energy_cost: float = 0.002,
        fatigue_buildup: float = 0.03,
        fatigue_recovery: float = 0.06,
        curiosity_decay: float = 0.015,
        curiosity_novelty_gain: float = 0.12,
    ) -> None:
        self.base_metabolism = base_metabolism
        self.movement_energy_cost = movement_energy_cost
        self.wait_energy_cost = wait_energy_cost
        self.fatigue_buildup = fatigue_buildup
        self.fatigue_recovery = fatigue_recovery
        self.curiosity_decay = curiosity_decay
        self.curiosity_novelty_gain = curiosity_novelty_gain

    def step(
        self,
        current: BodyState,
        action_verb: str,
        nutrition_gained: float = 0.0,
        novel_stimuli_count: int = 0,
        in_nest: bool = False,
        expense_scale: float = 1.0,
        recovery_energy: float = 0.0,
        movement_expense_scale: float = 1.0,
        curiosity_rebound: bool = False,
    ) -> Tuple[BodyState, Dict[str, float]]:
        """Advance physiological state by one cognitive tick.

        Args:
            current: Current physiological state.
            action_verb: String verb of executed action (e.g. 'wait', 'approach', 'eat', 'push').
            nutrition_gained: Nutritional value consumed during tick (if eaten).
            novel_stimuli_count: Number of uninspected novel items perceived.
            in_nest: Whether the organism is currently resting within the nest region.
            expense_scale: World pacing multiplier on energy EXPENSES (base
                metabolism, movement, wait/push costs) and the basal hunger
                increase only. Nutrition benefits, fatigue dynamics and
                curiosity stay unscaled. Must be finite with 0 < scale <= 1;
                the default 1.0 reproduces the baseline exactly.
            recovery_energy: Authored passive recovery granted by an active
                body gate (currently only the cozy-v2 nonlethal energy
                exhaustion state). It is added AFTER every ordinary energy
                expense, so it is a genuine net gain, not a relabelling of the
                WAIT cost. Gross value is reported separately in the deltas as
                'delta_energy_recovery'; the default 0.0 reproduces the
                baseline exactly and every existing profile passes 0.0.
            movement_expense_scale: World pacing multiplier on the MOVEMENT part
                of an expense only (approach/retreat/push). Basal metabolism and
                wait costs still use `expense_scale`, so this knob changes the
                price of a stride without touching the price of being alive or
                idle. Default 1.0 reproduces the historical numbers exactly.

        Returns:
            Tuple of (new_body_state, delta_dictionary).
        """
        if not math.isfinite(expense_scale) or not 0.0 < expense_scale <= 1.0:
            raise ValueError(
                f"expense_scale must be finite with 0 < scale <= 1, got {expense_scale!r}")
        if not math.isfinite(recovery_energy) or recovery_energy < 0.0:
            raise ValueError(
                f"recovery_energy must be finite and non-negative, got {recovery_energy!r}")
        if not math.isfinite(movement_expense_scale) or not 0.0 < movement_expense_scale <= 1.0:
            raise ValueError(
                "movement_expense_scale must be finite with 0 < scale <= 1, "
                f"got {movement_expense_scale!r}")

        # Energy dynamics
        energy_expense = self.base_metabolism * expense_scale
        if action_verb in ("approach", "retreat"):
            energy_expense += self.movement_energy_cost * movement_expense_scale * expense_scale
        elif action_verb == "push":
            energy_expense += (self.movement_energy_cost * 1.25
                               * movement_expense_scale * expense_scale)
        elif action_verb == "wait":
            energy_expense += self.wait_energy_cost * (0.5 if in_nest else 1.0) * expense_scale
        elif action_verb == "eat":
            energy_expense += self.wait_energy_cost * expense_scale

        energy_delta = -energy_expense + nutrition_gained + recovery_energy
        new_energy = max(0.0, min(1.0, current.energy + energy_delta))

        # Hunger dynamics (tightly coupled to metabolic energy)
        # As energy burns, hunger increases; eating reduces hunger
        hunger_delta = self.base_metabolism * 1.5 * expense_scale
        if nutrition_gained > 0.0:
            hunger_delta -= nutrition_gained * 1.5
        new_hunger = max(0.0, min(1.0, current.hunger + hunger_delta))

        # Fatigue dynamics
        if action_verb in ("approach", "retreat"):
            fatigue_delta = self.fatigue_buildup
        elif action_verb == "push":
            fatigue_delta = self.fatigue_buildup
        elif action_verb == "wait":
            fatigue_delta = -self.fatigue_recovery * (3.0 if in_nest else 1.0)
        else:
            fatigue_delta = 0.0
        new_fatigue = max(0.0, min(1.0, current.fatigue + fatigue_delta))

        # Curiosity dynamics
        if curiosity_rebound:
            effective_decay = self.curiosity_decay * 0.3
            curiosity_delta = -effective_decay
            if novel_stimuli_count > 0:
                curiosity_delta += (self.curiosity_novelty_gain * 6.0) * novel_stimuli_count
            elif action_verb == "look":
                curiosity_delta -= effective_decay * 2.0  # satisfaction through inspection
            elif (
                action_verb not in ("look", "eat", "push")
                and not in_nest
                and current.energy >= 0.45
                and current.fatigue <= 0.45
                and current.curiosity < 0.48
            ):
                # Gentle boredom rebound when awake, well-fed, and not actively inspecting/playing
                curiosity_delta = min(0.012, 0.48 - current.curiosity)
        else:
            curiosity_delta = -self.curiosity_decay
            if novel_stimuli_count > 0:
                curiosity_delta += self.curiosity_novelty_gain * novel_stimuli_count
            elif action_verb == "look":
                curiosity_delta -= self.curiosity_decay * 2.0  # satisfaction through inspection
        new_curiosity = max(0.0, min(1.0, current.curiosity + curiosity_delta))

        new_state = BodyState(
            energy=new_energy,
            hunger=new_hunger,
            fatigue=new_fatigue,
            curiosity=new_curiosity,
        )

        deltas = {
            "delta_energy": new_state.energy - current.energy,
            "delta_energy_expense": -energy_expense,
            "delta_energy_recovery": recovery_energy,
            "delta_hunger": new_state.hunger - current.hunger,
            "delta_fatigue": new_state.fatigue - current.fatigue,
            "delta_curiosity": new_state.curiosity - current.curiosity,
        }

        return new_state, deltas
