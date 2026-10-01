"""Tests verifying action schemas, safety constraints, and affordance clamping."""

import pytest

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.actions.validator import ActionValidator
from mochi.core.entities import create_food, create_obstacle, create_toy
from mochi.core.geometry import Vec2D


def test_action_construction_and_validation():
    """Valid actions construct cleanly, lowercase strings are coerced to enum."""
    a1 = Action(verb=ActionVerb.WAIT)
    assert a1.verb == ActionVerb.WAIT
    assert a1.target_id is None

    a2 = Action(verb="approach", target_id="food_1")
    assert a2.verb == ActionVerb.APPROACH
    assert a2.target_id == "food_1"


def test_action_invalid_verb_rejected():
    """Unrecognized action verbs must fail with ValueError."""
    with pytest.raises(ValueError):
        Action(verb="hack_simulation")

    with pytest.raises(ValueError):
        Action(verb="run_arbitrary_code")


def test_action_invalid_types_rejected():
    """Non-string/non-enum verbs and invalid targets must raise TypeError."""
    with pytest.raises(TypeError):
        Action(verb=123)

    with pytest.raises(TypeError):
        Action(verb=ActionVerb.WAIT, target_id=456)


def test_validator_clamps_out_of_range_target():
    """Target beyond sensory view_distance must be clamped to WAIT."""
    creature_pos = Vec2D(0.0, 0.0)
    entities = {
        "food_far": create_food("food_far", Vec2D(100.0, 100.0)),
    }

    action = Action(ActionVerb.APPROACH, target_id="food_far")
    executed, status, _ = ActionValidator.validate_and_clamp(
        proposed=action,
        creature_pos=creature_pos,
        entities=entities,
        reach_distance=1.0,
        view_distance=10.0,
    )

    assert executed.verb == ActionVerb.WAIT
    assert status == ActionStatus.REJECTED_OUT_OF_RANGE


def test_validator_clamps_nonexistent_target():
    """Actions targeting non-existent IDs must be clamped to WAIT."""
    creature_pos = Vec2D(0.0, 0.0)
    entities = {}

    action = Action(ActionVerb.LOOK, target_id="ghost_entity")
    executed, status, _ = ActionValidator.validate_and_clamp(
        proposed=action,
        creature_pos=creature_pos,
        entities=entities,
        reach_distance=1.0,
        view_distance=10.0,
    )

    assert executed.verb == ActionVerb.WAIT
    assert status == ActionStatus.REJECTED_UNKNOWN_TARGET


def test_validator_clamps_missing_target():
    """Targeted actions with target_id=None must be clamped to WAIT."""
    creature_pos = Vec2D(0.0, 0.0)
    entities = {"toy_1": create_toy("toy_1", Vec2D(1.0, 0.0))}

    action = Action(ActionVerb.LOOK, target_id=None)
    executed, status, _ = ActionValidator.validate_and_clamp(
        proposed=action,
        creature_pos=creature_pos,
        entities=entities,
        reach_distance=1.0,
        view_distance=10.0,
    )

    assert executed.verb == ActionVerb.WAIT
    assert status == ActionStatus.REJECTED_MISSING_TARGET


def test_validator_clamps_inedible_target_for_eat():
    """Attempting to eat an obstacle or toy must be clamped to WAIT."""
    creature_pos = Vec2D(0.0, 0.0)
    entities = {
        "rock": create_obstacle("rock", Vec2D(0.5, 0.0)),
    }

    action = Action(ActionVerb.EAT, target_id="rock")
    executed, status, _ = ActionValidator.validate_and_clamp(
        proposed=action,
        creature_pos=creature_pos,
        entities=entities,
        reach_distance=1.0,
        view_distance=10.0,
    )

    assert executed.verb == ActionVerb.WAIT
    assert status == ActionStatus.REJECTED_NOT_EDIBLE


def test_validator_permits_valid_eat():
    """Eating food within reach distance must succeed."""
    creature_pos = Vec2D(0.0, 0.0)
    entities = {
        "berry": create_food("berry", Vec2D(0.5, 0.0)),
    }

    action = Action(ActionVerb.EAT, target_id="berry")
    executed, status, _ = ActionValidator.validate_and_clamp(
        proposed=action,
        creature_pos=creature_pos,
        entities=entities,
        reach_distance=1.0,
        view_distance=10.0,
    )

    assert executed.verb == ActionVerb.EAT
    assert executed.target_id == "berry"
    assert status == ActionStatus.SUCCESS
