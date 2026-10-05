"""Canonical experience processing pipeline: state transition -> salience -> engram."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from mochi.actions.schema import Action, ActionOutcome
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import (
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
    build_retrieval_key,
)
from mochi.memory.salience import SalienceCalculator, SalienceSignal
from mochi.perception.observation import Observation


def process_experience(
    observation_before: Observation,
    proposed_action: Action,
    executed_action: Action,
    outcome: ActionOutcome,
    deltas: Dict[str, float],
    body_state_after: BodyState | Dict[str, float],
    memory_bank: EngramMemoryBank,
    salience_calculator: Optional[SalienceCalculator] = None,
    tick: Optional[int] = None,
) -> Tuple[Optional[Engram], float, bool, List[str]]:
    """Canonical online experience handler translating physical outcomes into episodic engrams.

    Guarantees consistent target binding, salience evaluation, and engram formation
    across all execution environments (EpisodeRunner, ClosedLoopEvaluator, RolloutCollector).

    Returns:
        Tuple of (created_engram or None, salience_score, should_write, reasons).
    """
    body_snapshot = (
        observation_before.body_state.to_dict()
        if hasattr(observation_before.body_state, "to_dict")
        else dict(observation_before.body_state)
    )
    body_after_dict = (
        body_state_after.to_dict()
        if hasattr(body_state_after, "to_dict")
        else dict(body_state_after)
    )

    # 1. Salience Evaluation
    calc = salience_calculator or SalienceCalculator()
    signal = SalienceSignal(
        body_state_before=body_snapshot,
        body_state_after=body_after_dict,
        outcome={
            "status": outcome.status.value,
            "reward": outcome.reward,
            "nutrition_gained": outcome.nutrition_gained,
            "displacement": outcome.displacement,
        },
    )
    salience, should_write, reasons = calc.calculate(signal)

    if not should_write:
        return None, salience, False, reasons

    # 2. Target Entity Resolution (preserve intended target even if clamped on failure)
    target_id = executed_action.target_id or proposed_action.target_id
    target_entity = None
    if target_id is not None:
        target_entity = next(
            (e for e in observation_before.perceived_entities if e.id == target_id),
            None,
        )

    # 3. Action Verb Resolution (attribute failure to proposed verb, not clamped WAIT)
    action_verb = (
        executed_action.verb.value
        if outcome.status.value == "success"
        else proposed_action.verb.value
    )

    # 4. Content & Metadata Construction
    key = build_retrieval_key(observation_before, target_entity=target_entity)
    content = EngramContent(
        perceptual_features=build_perceptual_features(target_entity),
        body_state_before=body_snapshot,
        action_verb=action_verb,
        outcome_delta={
            "delta_energy": deltas.get("delta_energy", 0.0),
            "delta_hunger": deltas.get("delta_hunger", 0.0),
            "reward": outcome.reward,
            "status": outcome.status.value,
            "nutrition_gained": outcome.nutrition_gained,
            "displacement": outcome.displacement,
        },
        target_id=target_id,
    )
    timestamp = tick if tick is not None else observation_before.tick
    metadata = EngramMetadata(
        timestamp=timestamp,
        salience=salience,
        strength=1.0,
        salience_reasons=reasons,
    )

    # 5. Atomic Bank Insertion
    engram = Engram.create(
        key=key,
        content=content,
        metadata=metadata,
        engram_id=memory_bank.allocate_id(),
    )
    memory_bank.insert(engram)

    return engram, salience, True, reasons
