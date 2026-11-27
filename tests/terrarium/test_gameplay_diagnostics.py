"""Tests for honest player-facing gameplay diagnostics and in-nest guided feeding."""

from __future__ import annotations

import pytest

from types import SimpleNamespace

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.core.entities import ColorType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.terrarium.care import build_actor_diagnostic, care_view
from mochi.terrarium.day_cycle import CARE_PROFILE_COZY_V3
from mochi.terrarium.habitat import TerrariumHabitat
from tests.terrarium.test_population import scripted_population

FORBIDDEN_SUBJECTIVE_WORDS = ("wanted", "wants", "chose", "decides", "tried to", "felt", "understood")


def _check_modest(text: str) -> None:
    low = text.lower()
    for word in FORBIDDEN_SUBJECTIVE_WORDS:
        assert word not in low, f"Found subjective intention word {word!r} in {text!r}"


def test_build_actor_diagnostic_distinguishes_all_six_categories():
    world = TerrariumHabitat(seed=42, profile="flat_debug")
    cognition = SimpleNamespace(decision_history=[])
    # Remove default foods so we control food visibility cleanly
    for k in [eid for eid, e in list(world.entities.items()) if e.affordances.is_edible]:
        del world.entities[k]

    creature = world.primary_creature
    creature.position = Vec2D(10.0, 10.0)

    # 1. Physical exhaustion
    creature.is_exhausted = True
    creature.exhausted_ticks = 7
    creature.body_state = BodyState(energy=0.0, hunger=0.8, fatigue=0.2, curiosity=0.4)
    d = build_actor_diagnostic(
        world, creature, "mochi-1", care_profile=CARE_PROFILE_COZY_V3, cognition=cognition
    )
    assert d["category"] == "physical_exhaustion"
    assert "exhaustion" in d["summary"].lower()
    _check_modest(d["summary"])

    creature.is_exhausted = False
    creature.exhausted_ticks = 0

    # 2. Food out of reach (EAT rejected_out_of_range)
    creature.body_state = BodyState(energy=0.4, hunger=0.6, fatigue=0.1, curiosity=0.4)
    cognition.decision_history.append({
        "tick": 1, "selected_verb": "eat", "target_id": "berry_far",
        "action_status": ActionStatus.REJECTED_OUT_OF_RANGE.value,
        "executed_action": {"verb": "wait", "target_id": None},
    })
    d = build_actor_diagnostic(
        world, creature, "mochi-1", care_profile=CARE_PROFILE_COZY_V3, cognition=cognition
    )
    assert d["category"] == "food_out_of_reach"
    assert "reach" in d["summary"].lower()
    _check_modest(d["summary"])

    # 3. Food inedible (EAT rejected_not_edible)
    cognition.decision_history.append({
        "tick": 2, "selected_verb": "eat", "target_id": "yellow_rock",
        "action_status": ActionStatus.REJECTED_NOT_EDIBLE.value,
        "executed_action": {"verb": "wait", "target_id": None},
    })
    d = build_actor_diagnostic(
        world, creature, "mochi-1", care_profile=CARE_PROFILE_COZY_V3, cognition=cognition
    )
    assert d["category"] == "food_inedible"
    assert "inedible" in d["summary"].lower()
    _check_modest(d["summary"])

    # 4. No food perceived when hungry
    cognition.decision_history.append({
        "tick": 3, "selected_verb": "look", "target_id": "blue_star",
        "action_status": ActionStatus.SUCCESS.value,
        "executed_action": {"verb": "look", "target_id": "blue_star"},
    })
    d = build_actor_diagnostic(
        world, creature, "mochi-1", care_profile=CARE_PROFILE_COZY_V3, cognition=cognition
    )
    assert d["category"] == "no_food_perceived"
    assert "no edible food" in d["summary"].lower()
    _check_modest(d["summary"])

    # 5. Brain proposed another action when hungry and food IS visible
    world.spawn_entity("food", ShapeType.CIRCLE, ColorType.RED, creature.position.x + 0.4, creature.position.y, entity_id="berry_near")
    d = build_actor_diagnostic(
        world, creature, "mochi-1", care_profile=CARE_PROFILE_COZY_V3, cognition=cognition
    )
    assert d["category"] == "brain_proposed_other"
    assert "proposed LOOK" in d["summary"]
    _check_modest(d["summary"])

    # 6. Movement incomplete / guided walk
    d = build_actor_diagnostic(
        world, creature, "mochi-1", care_profile=CARE_PROFILE_COZY_V3,
        cognition=cognition, is_guiding=True,
    )
    assert d["category"] == "movement_blocked_or_incomplete"
    _check_modest(d["summary"])

    # 7. Family prerequisites unmet (when not hungry/exhausted/moving)
    creature.body_state = BodyState(energy=0.9, hunger=0.1, fatigue=0.1, curiosity=0.4)
    d = build_actor_diagnostic(
        world, creature, "mochi-1", care_profile=CARE_PROFILE_COZY_V3,
        cognition=cognition, family_reasons=["mochi-1 is not in the nest"],
    )
    assert d["category"] == "family_prereqs_unmet"
    assert "not in the nest" in d["summary"]
    _check_modest(d["summary"])


def test_care_view_preserves_backward_compatibility_and_adds_diagnostics():
    world = TerrariumHabitat(seed=42, profile="flat_debug")
    bare = care_view(world, [("mochi-1", world.primary_creature)], care_profile=CARE_PROFILE_COZY_V3)
    assert "diagnostic" not in bare["actors"][0]

    with_ctx = care_view(
        world,
        [("mochi-1", world.primary_creature)],
        care_profile=CARE_PROFILE_COZY_V3,
        diagnostics_context={"mochi-1": {"family_reasons": ["mochi-1 is not in the nest"]}},
    )
    assert "diagnostic" in with_ctx["actors"][0]


def test_guided_in_nest_creature_can_execute_proposed_eat_when_hungry():
    runtime = scripted_population(Action(ActionVerb.EAT, "red_berry"))
    world = runtime.habitat
    a0, a1 = runtime.actors[0], runtime.actors[1]
    a0.state.position = Vec2D(world.nest_pos.x, world.nest_pos.y)
    a1.state.position = Vec2D(world.nest_pos.x + 5.0, world.nest_pos.y)
    a0.state.body_state = BodyState(energy=0.45, hunger=0.55, fatigue=0.1, curiosity=0.5)
    world.move_entity("red_berry", world.nest_pos.x + 0.3, world.nest_pos.y)

    runtime.request_guide_to_nest()
    audits = runtime.step()

    # In-nest hungry creature proposing EAT executes honestly as 'controller', not blocked in WAIT!
    assert audits[a0.id]["executed_action"]["verb"] == "eat"
    assert audits[a0.id]["executed_action"]["status"] == ActionStatus.SUCCESS.value
    assert audits[a0.id]["executed_action"]["source"] == "controller"
    assert a0.state.body_state.energy > 0.65
    # Outside-nest actor is still guided toward the nest as 'caretaker'.
    assert audits[a1.id]["executed_action"]["source"] == "caretaker"
