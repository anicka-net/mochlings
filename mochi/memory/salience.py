"""Salience evaluation functions governing episodic memory write decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SalienceSignal:
    """Input signals governing episodic memory formation."""

    body_state_before: Dict[str, float]
    body_state_after: Dict[str, float]
    outcome: Dict[str, Any]
    novelty: float = 0.0
    social_text: Optional[str] = None
    surprise: float = 0.0


class SalienceCalculator:
    """Calculates episodic event salience and transparent write decisions.

    Formula:
        S = w_drive * |Δdrive| + w_outcome * outcome_magnitude + w_novelty * novelty + w_social * social
    """

    def __init__(
        self,
        threshold: float = 0.25,
        w_drive: float = 0.40,
        w_outcome: float = 0.30,
        w_novelty: float = 0.20,
        w_social: float = 0.10,
    ) -> None:
        self.threshold = threshold
        self.w_drive = w_drive
        self.w_outcome = w_outcome
        self.w_novelty = w_novelty
        self.w_social = w_social

    def calculate(self, signal: SalienceSignal) -> Tuple[float, bool, List[str]]:
        """Compute salience score, write decision, and auditable reasons.

        Returns:
            Tuple of (salience_score [0, 1], should_write [bool], reasons [List[str]]).
        """
        reasons: List[str] = []

        # 1. Drive State Delta
        delta_energy = abs(
            signal.body_state_after.get("energy", 0.0)
            - signal.body_state_before.get("energy", 0.0)
        )
        delta_hunger = abs(
            signal.body_state_after.get("hunger", 0.0)
            - signal.body_state_before.get("hunger", 0.0)
        )
        delta_fatigue = abs(
            signal.body_state_after.get("fatigue", 0.0)
            - signal.body_state_before.get("fatigue", 0.0)
        )
        delta_curiosity = abs(
            signal.body_state_after.get("curiosity", 0.0)
            - signal.body_state_before.get("curiosity", 0.0)
        )
        total_drive_delta = min(1.0, delta_energy + delta_hunger + delta_fatigue + delta_curiosity)

        if total_drive_delta > 0.15:
            reasons.append(
                f"drive_delta(Δenergy={delta_energy:.2f}, Δhunger={delta_hunger:.2f})"
            )

        # 2. Outcome Significance (reward, status events, or physical displacements)
        reward = abs(float(signal.outcome.get("reward", 0.0)))
        nutrition = abs(float(signal.outcome.get("nutrition_gained", 0.0)))
        displacement = abs(float(signal.outcome.get("displacement", 0.0)))
        status = str(signal.outcome.get("status", "SUCCESS")).lower()
        rejection_penalty = 0.9 if "rejected" in status else 0.0
        outcome_score = min(1.0, reward + nutrition * 2.0 + rejection_penalty + displacement * 0.5)
        if outcome_score > 0.1:
            reasons.append(f"outcome(status={status}, reward={reward:.2f}, displacement={displacement:.2f})")

        # 3. Novelty
        novelty_score = max(0.0, min(1.0, signal.novelty))
        if novelty_score > 0.2:
            reasons.append(f"novelty({novelty_score:.2f})")

        # 4. Social / Dialogue Relevance
        social_score = 1.0 if (signal.social_text and len(signal.social_text.strip()) > 0) else 0.0
        if social_score > 0:
            reasons.append("social_interaction")

        # Combined weighted salience
        salience = (
            self.w_drive * total_drive_delta
            + self.w_outcome * outcome_score
            + self.w_novelty * novelty_score
            + self.w_social * social_score
        )
        salience = max(0.0, min(1.0, salience))

        should_write = salience >= self.threshold
        if should_write and not reasons:
            reasons.append(f"salience_threshold_exceeded({salience:.2f})")

        return round(salience, 3), should_write, reasons
