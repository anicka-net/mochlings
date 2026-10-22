"""Action validation and affordance enforcement engine."""

from __future__ import annotations

import math
from typing import Dict, Tuple

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.core.entities import Entity
from mochi.core.geometry import Vec2D

# Canonical contact distance shared by validation, action selection, and
# working-state updates. Sites that evolve WorkingInteractionState must use
# the same threshold the validator clamps with.
DEFAULT_CONTACT_THRESHOLD: float = 0.25


def within_contact(distance: float, threshold: float = DEFAULT_CONTACT_THRESHOLD) -> bool:
    """Use the same contact boundary despite roundoff at a motor endpoint."""
    return distance <= threshold or math.isclose(distance, threshold, rel_tol=0.0, abs_tol=1e-9)


class ActionValidator:
    """Validates proposed actions against physical environment affordances."""

    @staticmethod
    def validate_and_clamp(
        proposed: Action,
        creature_pos: Vec2D,
        entities: Dict[str, Entity],
        reach_distance: float,
        view_distance: float,
        contact_threshold: float = DEFAULT_CONTACT_THRESHOLD,
    ) -> Tuple[Action, ActionStatus, str]:
        """Validate an action proposal and clamp invalid actions to safe WAIT.

        Returns:
            Tuple of (executed_action, status, status_reason).
        """
        # WAIT is unconditionally valid
        if proposed.verb == ActionVerb.WAIT:
            return proposed, ActionStatus.SUCCESS, "Resting"

        # LOOK, APPROACH, RETREAT, EAT all require an entity target
        if proposed.target_id is None:
            return (
                Action(ActionVerb.WAIT),
                ActionStatus.REJECTED_MISSING_TARGET,
                f"Action {proposed.verb.value} requires a target_id",
            )

        if proposed.target_id not in entities:
            return (
                Action(ActionVerb.WAIT),
                ActionStatus.REJECTED_UNKNOWN_TARGET,
                f"Target {proposed.target_id} does not exist in environment",
            )

        target_entity = entities[proposed.target_id]
        dist = creature_pos.distance_to(target_entity.position)

        if proposed.verb == ActionVerb.APPROACH:
            if dist > view_distance:
                return (
                    Action(ActionVerb.WAIT),
                    ActionStatus.REJECTED_OUT_OF_RANGE,
                    f"Target {proposed.target_id} is beyond sensory range ({dist:.2f} > {view_distance:.2f})",
                )
            if within_contact(dist, contact_threshold):
                return (
                    Action(ActionVerb.WAIT),
                    ActionStatus.ALREADY_AT_TARGET,
                    f"Target {proposed.target_id} is already at contact distance ({dist:.2f} <= {contact_threshold:.2f})",
                )
            return proposed, ActionStatus.SUCCESS, "Executing approach"

        if proposed.verb in (ActionVerb.LOOK, ActionVerb.RETREAT):
            if dist > view_distance:
                return (
                    Action(ActionVerb.WAIT),
                    ActionStatus.REJECTED_OUT_OF_RANGE,
                    f"Target {proposed.target_id} is beyond sensory range ({dist:.2f} > {view_distance:.2f})",
                )
            return proposed, ActionStatus.SUCCESS, f"Executing {proposed.verb.value}"

        if proposed.verb == ActionVerb.EAT:
            # Must be within reach distance
            # Reach considers entity radius + creature reach
            effective_reach = reach_distance + target_entity.radius
            if dist > effective_reach:
                return (
                    Action(ActionVerb.WAIT),
                    ActionStatus.REJECTED_OUT_OF_RANGE,
                    f"Cannot eat {proposed.target_id}: distance {dist:.2f} > reach {effective_reach:.2f}",
                )

            # Must have edible affordance
            if not target_entity.affordances.is_edible:
                return (
                    Action(ActionVerb.WAIT),
                    ActionStatus.REJECTED_NOT_EDIBLE,
                    f"Entity {proposed.target_id} ({target_entity.name}) is not edible",
                )

            return proposed, ActionStatus.SUCCESS, f"Consuming {target_entity.name}"

        if proposed.verb == ActionVerb.PUSH:
            effective_reach = reach_distance + target_entity.radius
            if dist > effective_reach:
                return (
                    Action(ActionVerb.WAIT),
                    ActionStatus.REJECTED_OUT_OF_RANGE,
                    f"Cannot push {proposed.target_id}: distance {dist:.2f} > reach {effective_reach:.2f}",
                )

            if not target_entity.affordances.is_movable:
                return (
                    Action(ActionVerb.WAIT),
                    ActionStatus.REJECTED_NOT_MOVABLE,
                    f"Entity {proposed.target_id} ({target_entity.name}) is not movable",
                )

            return proposed, ActionStatus.SUCCESS, f"Pushing {target_entity.name}"

        # Fallback safety clamp
        return (
            Action(ActionVerb.WAIT),
            ActionStatus.CLAMPED_TO_WAIT,
            f"Unrecognized action verb '{proposed.verb}' clamped to wait",
        )
