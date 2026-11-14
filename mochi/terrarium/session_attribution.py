"""Shared experiment-identity and step-attribution helpers.

Used by both `TerrariumSession` and `PopulationSession` so the wire contract
for world identity and per-step decision attribution stays DRY: every world
gets a fresh `world_id` on construction, reset, load, and population archive
transitions, and every `step` command ACKs the decisions that the step
actually produced, keyed by actor.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional


def new_world_id() -> str:
    """Fresh experiment-world identity.

    Uses `uuid` only -- never `random` or `torch` RNG -- so minting a world
    identity can never perturb the deterministic simulation streams.
    """
    return uuid.uuid4().hex[:12]


def build_step_decision_summary(
    actor_id: str,
    action_event_seq: int,
    decision_tick: int,
    proposed_action: Optional[dict],
    executed_action: Optional[dict],
    action_status: str,
    execution_source: str,
) -> dict[str, Any]:
    """One actor's decision attribution for a single step ACK."""
    return {
        "actor_id": actor_id,
        "action_event_seq": int(action_event_seq),
        "decision_tick": int(decision_tick),
        "proposed_action": proposed_action,
        "executed_action": executed_action,
        "action_status": action_status,
        "execution_source": execution_source,
    }


def build_step_ack(
    *,
    world_id: str,
    timeline_epoch: int,
    tick: int,
    last_applied_player_seq: int,
    actor_decisions: dict[str, dict[str, Any]],
    target_actor_id: Optional[str],
) -> dict[str, Any]:
    """ACK for an applied `step` command, attributing every actor decision.

    When at least one actor decided during the step, the chosen actor's
    summary (the requested target when present, else the first decider) is
    also merged into the top level so single-creature consumers can read the
    attribution without descending into `actor_decisions`.
    """
    ack: dict[str, Any] = {
        "type": "player_ack",
        "status": "ok",
        "command": "step",
        "world_id": world_id,
        "timeline_epoch": int(timeline_epoch),
        "tick": int(tick),
        "last_applied_player_seq": int(last_applied_player_seq),
        "decision_occurred": bool(actor_decisions),
        "actor_decisions": actor_decisions,
    }
    if actor_decisions:
        chosen_id = target_actor_id if target_actor_id in actor_decisions else next(iter(actor_decisions))
        ack.update(actor_decisions[chosen_id])
    return ack
