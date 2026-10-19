"""Unit tests for the TerrariumHabitat simulation environment."""

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.entities import ColorType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.terrarium.habitat import TerrariumHabitat


def test_habitat_initialization_and_entities():
    """Verify default habitat setup, nest, and entities."""
    hab = TerrariumHabitat(seed=42)
    obs = hab.reset(seed=42)

    assert hab.width == 16.0
    assert hab.height == 12.0
    assert hab.nest_pos == Vec2D(2.5, 2.5)
    assert hab.nest_radius == 1.8
    assert hab.creature_pos == Vec2D(3.5, 3.5)

    # 4 distinct interactable objects present
    assert "red_berry" in hab.entities
    assert "yellow_rock" in hab.entities
    assert "blue_star" in hab.entities
    assert "green_herb" in hab.entities

    # Observation is properly populated
    assert len(obs.perceived_entities) >= 4
    assert obs.working_state is not None


def test_habitat_entity_movement_and_clamping():
    """Verify player moving objects clamps cleanly within bounds."""
    hab = TerrariumHabitat(seed=42)
    hab.reset()

    # Move berry to valid location
    ok = hab.move_entity("red_berry", 5.0, 5.0)
    assert ok is True
    assert hab.entities["red_berry"].position == Vec2D(5.0, 5.0)

    # Move out of bounds - should clamp to [0.5, width - 0.5]
    hab.move_entity("red_berry", -10.0, 99.0)
    assert hab.entities["red_berry"].position.x == 0.5
    assert hab.entities["red_berry"].position.y == hab.height - 0.5

    # Move non-existent entity
    assert hab.move_entity("phantom_entity", 1.0, 1.0) is False


def test_habitat_caretaker_touch_interaction():
    """Verify caretaker touch within range exerts calming/curiosity physiological delta."""
    hab = TerrariumHabitat(seed=42)
    hab.reset()

    init_curiosity = hab.body_state.curiosity
    init_fatigue = hab.body_state.fatigue

    # Position caretaker near creature and touch
    hab.set_caretaker_presence(
        cursor_x=hab.creature_pos.x + 0.5,
        cursor_y=hab.creature_pos.y + 0.5,
        is_touching=True,
    )
    assert hab.is_caretaker_touching is True

    # Step simulation with WAIT
    wait_act = Action(verb=ActionVerb.WAIT)
    obs, outcome, deltas = hab.step_simulation(wait_act)

    assert deltas["delta_curiosity"] > 0.0
    assert hab.body_state.curiosity >= init_curiosity
    assert hab.body_state.fatigue <= init_fatigue


def test_habitat_spawning():
    """Verify spawning new entities."""
    hab = TerrariumHabitat(seed=42)
    hab.reset()

    eid = hab.spawn_entity(
        kind="toy",
        shape=ShapeType.STAR,
        color=ColorType.BLUE,
        x=7.0,
        y=8.0,
        entity_id="custom_toy",
    )
    assert eid == "custom_toy"
    assert "custom_toy" in hab.entities
    assert hab.entities["custom_toy"].position == Vec2D(7.0, 8.0)


def test_consumed_supply_identity_is_not_reused_or_overwritten():
    hab = TerrariumHabitat(seed=42)
    args = dict(kind="food", shape="circle", color="red", x=3.6, y=3.5)
    first = hab.spawn_entity(**args)
    hab.count_novel_stimuli()
    outcome, _ = hab.apply_cognitive_action(Action(ActionVerb.EAT, first))
    assert outcome.nutrition_gained > 0
    second = hab.spawn_entity(**args)
    assert second != first
    assert hab.count_novel_stimuli() > 0
    original = hab.entities[second]
    with pytest.raises(ValueError):
        hab.spawn_entity(**args, entity_id=second)
    assert hab.entities[second] is original
