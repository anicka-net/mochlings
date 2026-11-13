"""Canonical experience processing pipeline: state transition -> salience -> engram."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from mochi.actions.schema import Action, ActionOutcome, ActionStatus, ActionVerb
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
    rejection_engram_reward: Optional[float] = None,
    dedup: bool = False,
) -> Tuple[Optional[Engram], float, bool, List[str]]:
    """Canonical online experience handler translating physical outcomes into episodic engrams.

    Guarantees consistent target binding, salience evaluation, and engram formation
    across all execution environments (EpisodeRunner, ClosedLoopEvaluator, RolloutCollector).

    `rejection_engram_reward` is a RESEARCH-ONLY option and defaults to `None`, which
    reproduces the historical behaviour exactly (the engram stores the world's own
    reward). When it is set to a finite number, the *engram content* of a genuine
    `eat` rejection (`rejected_not_edible`) stores that number as its outcome reward
    while everything else stays honest: the world outcome keeps reward 0.0 with no
    nutrition and no displacement, and salience is computed from that unmodified
    world outcome, so the write decision — and therefore the set of memories — is
    unchanged. The comparison is documented in
    docs/NEGATIVE-OUTCOME-PROTOCOL-20261029.md; it exists for that study only and is
    never reachable from the CLI, a care profile or any default.

    `dedup` selects the bank's deduplicating write path (one trace per
    ``(target_id, action_verb, outcome bucket)``, refreshed on repeat). The
    terrarium runtime records experience with ``dedup=True`` so a genuine
    success is not evicted by later repetitive writes (M-B1 G6); training and
    evaluation pipelines keep the default raw insertion so their bank
    contents are unchanged.

    Returns:
        Tuple of (created_engram or None, salience_score, should_write, reasons).

        With ``dedup=True`` the returned engram is the surviving trace (the
        refreshed existing trace on a repeat, the new trace otherwise), so
        callers report the id the memory actually lives under.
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
    if (rejection_engram_reward is not None
            and action_verb == ActionVerb.EAT.value
            and outcome.status is ActionStatus.REJECTED_NOT_EDIBLE):
        # Research-only: the stored outcome of this failed interaction carries a
        # negative number instead of zero. The world, the body and the salience
        # calculation above are untouched, so only the memory content differs.
        content.outcome_delta["reward"] = float(rejection_engram_reward)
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
    if dedup:
        engram = memory_bank.insert_dedup(engram)
    else:
        memory_bank.insert(engram)

    return engram, salience, True, reasons
