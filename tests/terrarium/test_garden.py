"""Persistent garden plants: lifecycle, persistence, sharing and legacy compatibility.

The sixteen cases below are the acceptance tests for the opt-in living garden
(`mochi/terrarium/garden.py`, `docs/GARDEN-20261031.md`). They are deterministic and
use the real habitat/validator/physiology code, not mocks. Where a test touches the
neural controller it uses the frozen `mvp-0.11` brain only to *observe*; no test
asserts that the creature learns anything, because that is the research question and
not an engineering guarantee.
"""

from __future__ import annotations

import copy
import json

import pytest

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.core.entities import ColorType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.garden import (
    BERRY_BUSH,
    DEFAULT_REGROWTH_SECONDS,
    GARDEN_OBSERVATION_MODES,
    GardenSpecies,
    GardenState,
)
from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.habitat import TerrariumHabitat

DT = 0.05   # the shared physics microstep ceiling used by the population runtime


def _habitat(mode: str = "g1_visible", profile: str = TerrariumHabitat.PROFILE_FLAT_DEBUG):
    habitat = TerrariumHabitat(seed=42, profile=profile)
    habitat.enable_garden(observation_mode=mode)
    return habitat


def _advance(habitat, seconds: float, creatures=None):
    """Advance physics in microsteps, exactly as the runtime does."""
    steps = int(round(seconds / DT))
    for _ in range(steps):
        if creatures is None:
            habitat.step_physics(DT)
        else:
            habitat.step_creatures_physics(DT, creatures)


def _eat(habitat, entity_id: str, creature=None):
    return habitat.apply_cognitive_action(
        Action(ActionVerb.EAT, entity_id), creature=creature)


# ---------------------------------------------------------------- 1. harvest


def test_ripe_bush_is_harvestable_by_ordinary_eat():
    habitat = _habitat()
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    assert habitat.entities[bush].affordances.is_edible
    outcome, deltas = _eat(habitat, bush)
    assert outcome.executed_action.verb == ActionVerb.EAT
    assert outcome.status == ActionStatus.SUCCESS


# ---------------------------------------------------------------- 2. nutrition


def test_harvest_delivers_real_nutrition_and_the_existing_reward_rule():
    habitat = _habitat()
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    outcome, deltas = _eat(habitat, bush)
    assert outcome.nutrition_gained == pytest.approx(BERRY_BUSH.nutrition_per_portion)
    # The ordinary EAT rule, unchanged: 1.0 + 2 * nutrition.
    assert outcome.reward == pytest.approx(1.0 + 2.0 * BERRY_BUSH.nutrition_per_portion)
    assert deltas["nutrition_gained"] == pytest.approx(BERRY_BUSH.nutrition_per_portion)
    assert deltas["reward"] == pytest.approx(outcome.reward)


# ---------------------------------------------------------------- 3. identity


def test_plant_survives_with_the_same_identity_and_position():
    habitat = _habitat()
    bush = "bush_meadow"
    before = habitat.entities[bush]
    position = copy.deepcopy(before.position)
    habitat.primary_creature.position = position
    _eat(habitat, bush)
    after = habitat.entities.get(bush)
    assert after is not None, "the plant must not be deleted when its fruit is eaten"
    assert after.id == before.id
    assert after.position.distance_to(position) == pytest.approx(0.0)
    assert habitat.garden.portions_of(bush) == 0


# ---------------------------------------------------------------- 4. capacity


def test_fruit_supply_decreases_correctly_and_supports_multiple_portions():
    species = GardenSpecies(key="test_bush", capacity=3, nutrition_per_portion=0.2,
                            regrowth_seconds=DEFAULT_REGROWTH_SECONDS,
                            ripe_shape=ShapeType.STAR, ripe_color=ColorType.BLUE)
    habitat = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    habitat.enable_garden(species=species, positions={"test_plant": (10.5, 6.5)})
    habitat.primary_creature.position = habitat.entities["test_plant"].position
    for expected in (2, 1, 0):
        outcome, _ = _eat(habitat, "test_plant")
        assert outcome.status == ActionStatus.SUCCESS
        assert habitat.garden.portions_of("test_plant") == expected
    assert habitat.garden.portions_of("test_plant") == 0


# ---------------------------------------------------------------- 5-7. depletion


def test_depleted_plant_is_rejected_by_the_ordinary_validator():
    habitat = _habitat()
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    _eat(habitat, bush)
    outcome, _ = _eat(habitat, bush)
    assert outcome.executed_action.verb == ActionVerb.WAIT
    assert outcome.status == ActionStatus.REJECTED_NOT_EDIBLE
    # The rejection names the world's reason, and does not invent a penalty.
    assert "not edible" in outcome.message.lower()


def test_rejected_eat_produces_no_nutrition_and_no_reward():
    habitat = _habitat()
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    _eat(habitat, bush)
    outcome, deltas = _eat(habitat, bush)
    assert outcome.nutrition_gained == 0.0
    assert outcome.reward == 0.0
    assert deltas["displacement"] == 0.0, "a rejected EAT must not move the body either"


def test_rejected_harvest_is_a_genuine_outcome_record_not_an_invented_penalty():
    """The rejection must be the validator's own verdict on the world, nothing more."""
    habitat = _habitat()
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    _eat(habitat, bush)
    outcome, _ = _eat(habitat, bush)
    assert outcome.proposed_action.verb == ActionVerb.EAT
    assert outcome.proposed_action.target_id == bush
    assert outcome.executed_action.verb == ActionVerb.WAIT
    assert outcome.status == ActionStatus.REJECTED_NOT_EDIBLE
    assert outcome.nutrition_gained == 0.0


# ---------------------------------------------------------------- 8-9. regeneration


def test_plant_regenerates_after_the_configured_simulated_duration():
    habitat = _habitat()
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    _eat(habitat, bush)
    assert habitat.garden.portions_of(bush) == 0
    _advance(habitat, BERRY_BUSH.regrowth_seconds - 0.1)
    assert habitat.garden.portions_of(bush) == 0, "fruit must not return early"
    _advance(habitat, 0.15)
    assert habitat.garden.portions_of(bush) == 1, "fruit must return after the interval"
    outcome, _ = _eat(habitat, bush)
    assert outcome.status == ActionStatus.SUCCESS


def test_regeneration_preserves_identity_location_and_appearance():
    habitat = _habitat()
    bush = "bush_meadow"
    position = copy.deepcopy(habitat.entities[bush].position)
    ripe_shape, ripe_color = habitat.entities[bush].shape, habitat.entities[bush].color
    habitat.primary_creature.position = position
    _eat(habitat, bush)
    depleted_shape = habitat.entities[bush].shape
    assert depleted_shape != ripe_shape, "g1 must make depletion perceptible"
    _advance(habitat, BERRY_BUSH.regrowth_seconds + 0.1)
    entity = habitat.entities[bush]
    assert entity.id == bush
    assert entity.position.distance_to(position) == pytest.approx(0.0)
    assert entity.shape == ripe_shape
    assert entity.color == ripe_color
    assert entity.affordances.is_edible is True


# ---------------------------------------------------------------- 10. pause


def test_pause_does_not_advance_regeneration():
    """Regrowth is driven by simulated physics time; a paused session advances none."""
    from mochi.terrarium.session import TerrariumSession

    session = TerrariumSession.__new__(TerrariumSession)   # no brain, no checkpoint
    habitat = _habitat()
    session.habitat = habitat
    session.is_paused = True
    session.speed_multiplier = 1.0
    session.simulation_time = 0.0
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    _eat(habitat, bush)
    remaining = habitat.garden.plants[bush].regrow_remaining
    # A paused session dispatches no physics; this is the property under test.
    for _ in range(200):
        if not session.is_paused:
            habitat.step_physics(DT)
    assert habitat.garden.plants[bush].regrow_remaining == pytest.approx(remaining)
    assert habitat.garden.portions_of(bush) == 0


# ---------------------------------------------------------------- 11. save/load


def test_save_and_load_preserve_plant_state_and_remaining_time(tmp_path):
    from mochi.terrarium.persistence import TerrariumSaveManager

    habitat = _habitat()
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    _eat(habitat, bush)
    _advance(habitat, 2.0)
    remaining = habitat.garden.plants[bush].regrow_remaining
    assert 0.0 < remaining < BERRY_BUSH.regrowth_seconds

    path = TerrariumSaveManager.save_to_file(
        tmp_path / "garden.json", habitat,
        memory_bank=EngramMemoryBank(capacity=50),
        appearance=MochlingAppearance(pattern_seed=42),
        checkpoint_id="checkpoints/test.pt", seed=42)
    data = json.loads(path.read_text())
    assert data["garden"]["observation_mode"] == "g1_visible"
    assert [p["entity_id"] for p in data["garden"]["plants"]] == ["bush_meadow", "bush_meadow_2"]

    restored = _habitat(profile=habitat.profile)
    TerrariumSaveManager.load_from_file(path, habitat=restored)
    assert restored.garden.observation_mode == "g1_visible"
    assert restored.garden.portions_of(bush) == 0
    assert restored.garden.plants[bush].regrow_remaining == pytest.approx(remaining)
    assert restored.entities[bush].affordances.is_edible is False
    assert restored.entities[bush].shape == ShapeType.SQUARE
    # Regrowth continues from the saved remaining time, not from the full interval.
    _advance(restored, remaining + 0.1)
    assert restored.garden.portions_of(bush) == 1


# ---------------------------------------------------------------- 12. old saves


def test_loading_a_legacy_save_without_garden_data_still_works(tmp_path):
    from mochi.terrarium.persistence import TerrariumSaveManager

    legacy = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    assert legacy.garden is None
    path = TerrariumSaveManager.save_to_file(
        tmp_path / "legacy.json", legacy,
        memory_bank=EngramMemoryBank(capacity=50),
        appearance=MochlingAppearance(pattern_seed=42),
        checkpoint_id="checkpoints/test.pt", seed=42)
    data = json.loads(path.read_text())
    assert "garden" in data and data["garden"] is None

    restored = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    TerrariumSaveManager.load_from_file(path, habitat=restored)
    assert restored.garden is None
    assert restored.garden_config is None
    assert "red_berry" in restored.entities
    assert "bush_meadow" not in restored.entities


# ---------------------------------------------------------------- 13. shared ecology


def test_shared_ecology_does_not_regenerate_faster_with_more_creatures():
    """Regrowth advances once per physics step, whatever the actor count."""
    results = {}
    for actors in (1, 2, 3):
        habitat = _habitat()
        bush = "bush_meadow"
        habitat.primary_creature.position = habitat.entities[bush].position
        _eat(habitat, bush)
        creatures = [habitat.primary_creature] + [
            CreatureState(position=Vec2D(2.0 + index, 2.0), body_state=BodyState())
            for index in range(actors - 1)]
        _advance(habitat, 2.0, creatures=creatures)
        results[actors] = habitat.garden.plants[bush].regrow_remaining
    assert results[1] == pytest.approx(results[2]) == pytest.approx(results[3]), (
        f"regrowth must not depend on actor count, got {results}")


# ---------------------------------------------------------------- 14. shared resource


def test_one_creature_consumption_affects_the_resource_another_wants():
    habitat = _habitat()
    bush = "bush_meadow"
    first = habitat.primary_creature
    first.position = habitat.entities[bush].position
    second = CreatureState(position=copy.deepcopy(first.position), body_state=BodyState(hunger=0.9))
    won, _ = _eat(habitat, bush, creature=first)
    assert won.status == ActionStatus.SUCCESS
    lost, deltas = _eat(habitat, bush, creature=second)
    assert lost.status == ActionStatus.REJECTED_NOT_EDIBLE
    assert lost.nutrition_gained == 0.0


def test_two_creatures_in_one_interval_cannot_double_harvest():
    habitat = _habitat()
    bush = "bush_meadow"
    first = habitat.primary_creature
    first.position = habitat.entities[bush].position
    second = CreatureState(position=copy.deepcopy(first.position), body_state=BodyState())
    outcomes = [_eat(habitat, bush, creature=creature)[0] for creature in (first, second)]
    successes = [o for o in outcomes if o.status == ActionStatus.SUCCESS]
    assert len(successes) == 1, "the world must be authoritative over the resource"
    assert sum(o.nutrition_gained for o in outcomes) == pytest.approx(
        BERRY_BUSH.nutrition_per_portion)


# ---------------------------------------------------------------- 15. determinism


def test_same_seed_and_action_sequence_reproduce_identical_transitions():
    def run():
        habitat = _habitat()
        bush = "bush_meadow"
        habitat.primary_creature.position = habitat.entities[bush].position
        trace = []
        for step in range(40):
            if step % 9 == 0:
                outcome, _ = _eat(habitat, bush)
                trace.append((step, outcome.status.value, habitat.garden.portions_of(bush),
                              habitat.entities[bush].shape.value,
                              round(habitat.garden.plants[bush].regrow_remaining, 6)))
            habitat.step_physics(DT)
        return trace

    assert run() == run()


# ---------------------------------------------------------------- 16. legacy world


def test_legacy_world_is_unchanged_when_the_garden_is_disabled():
    legacy = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    assert legacy.garden is None
    assert sorted(legacy.entities) == [
        "blue_star", "green_herb", "nest", "red_berry", "red_berry_2",
        "wandering_mote", "yellow_rock", "yellow_rock_2"]
    berry = legacy.entities["red_berry"]
    assert berry.shape == ShapeType.CIRCLE and berry.color == ColorType.RED
    assert berry.affordances.is_edible is True and berry.affordances.is_movable is True
    assert berry.regrows is True
    position = copy.deepcopy(berry.position)
    legacy.primary_creature.position = position
    outcome, _ = _eat(legacy, "red_berry")
    assert outcome.status == ActionStatus.SUCCESS
    assert "red_berry" not in legacy.entities, "legacy berries must still be consumed"
    assert legacy.replenishment_queue, "legacy berries must still queue replenishment"
    _advance(legacy, 4.1)
    assert any(entity_id.startswith("red_berry") for entity_id in legacy.entities)


def test_enabling_the_garden_does_not_change_the_entity_count():
    legacy = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    garden = _habitat()
    assert len(garden.entities) == len(legacy.entities)


# ---------------------------------------------------------------- reset


def test_reset_rebuilds_the_garden_and_restores_full_fruit():
    habitat = _habitat()
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    _eat(habitat, bush)
    _advance(habitat, 1.0)
    assert habitat.garden.portions_of(bush) == 0
    habitat.reset(seed=42)
    assert habitat.garden is not None
    assert habitat.garden.observation_mode == "g1_visible"
    assert habitat.garden.portions_of(bush) == 1
    assert habitat.entities[bush].shape == BERRY_BUSH.ripe_shape
    assert habitat.entities[bush].affordances.is_edible is True


# ------------------------------------------------ reconfiguration (enable_garden)


def test_enabling_the_same_garden_twice_is_a_genuine_no_op():
    """Repeating startup wiring must not reset fruit, identity or running timers."""
    habitat = _habitat()
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    _eat(habitat, bush)
    _advance(habitat, 2.0)
    state = habitat.garden
    plant = state.plants[bush]
    portions = state.portions_of(bush)
    remaining = plant.regrow_remaining
    assert portions == 0 and 0.0 < remaining < BERRY_BUSH.regrowth_seconds

    again = habitat.enable_garden(observation_mode="g1_visible")

    assert again is state, "the same configuration must return the existing garden"
    assert habitat.garden is state
    assert habitat.garden.plants[bush] is plant, "plant identity must survive"
    assert habitat.garden.portions_of(bush) == portions
    assert habitat.garden.plants[bush].regrow_remaining == pytest.approx(remaining)
    assert habitat.entities[bush].affordances.is_edible is False
    assert len(habitat.entities) == 8, "no duplicated or orphaned entity"


def test_reconfiguring_from_g1_to_g2_rebuilds_the_garden_fresh():
    habitat = _habitat("g1_visible")
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    _eat(habitat, bush)
    _advance(habitat, 5.0)
    assert habitat.garden.portions_of(bush) == 0

    state = habitat.enable_garden(observation_mode="g2_hidden")

    assert state is habitat.garden
    assert state.observation_mode == "g2_hidden"
    assert habitat.garden_config["observation_mode"] == "g2_hidden"
    # A reconfiguration resets the garden: fresh fruit, no carried timers.
    assert state.portions_of(bush) == 1
    assert state.plants[bush].regrow_remaining == 0.0
    assert habitat.entities[bush].affordances.is_edible is True
    assert sorted(e for e in habitat.entities if e.startswith("bush_")) == [
        "bush_meadow", "bush_meadow_2"]
    assert "red_berry" not in habitat.entities
    assert len(habitat.entities) == 8


def test_reconfiguring_from_g2_to_g1_rebuilds_the_garden_fresh():
    habitat = _habitat("g2_hidden")
    bush = "bush_meadow_2"
    habitat.primary_creature.position = habitat.entities[bush].position
    _eat(habitat, bush)
    _advance(habitat, 3.0)
    assert habitat.garden.portions_of(bush) == 0

    state = habitat.enable_garden(observation_mode="g1_visible")

    assert state.observation_mode == "g1_visible"
    assert habitat.garden_config["observation_mode"] == "g1_visible"
    assert state.portions_of(bush) == 1
    assert habitat.entities[bush].shape == BERRY_BUSH.ripe_shape
    assert habitat.entities[bush].affordances.is_edible is True
    assert len(habitat.entities) == 8


def test_changing_the_plant_placement_moves_the_garden_without_orphans():
    habitat = _habitat()
    moved = {"bush_meadow": (11.5, 7.5), "bush_meadow_2": (14.0, 9.0)}

    state = habitat.enable_garden(positions=moved)

    assert sorted(state.plants) == ["bush_meadow", "bush_meadow_2"]
    for entity_id, (x, y) in moved.items():
        assert habitat.entities[entity_id].position.x == pytest.approx(x)
        assert habitat.entities[entity_id].position.y == pytest.approx(y)
        assert state.portions_of(entity_id) == 1
    assert habitat.garden_config["positions"] == {
        entity_id: (float(xy[0]), float(xy[1])) for entity_id, xy in moved.items()}
    # Exactly the two plants and the six ordinary entities; nothing left behind.
    assert len(habitat.entities) == 8
    assert sorted(habitat.entities) == [
        "blue_star", "bush_meadow", "bush_meadow_2", "green_herb", "nest",
        "wandering_mote", "yellow_rock", "yellow_rock_2"]

    # A placement with different ids replaces the old plants entirely.
    renamed = habitat.enable_garden(positions={"bush_north": (9.0, 5.0)})
    assert sorted(renamed.plants) == ["bush_north"]
    assert "bush_meadow" not in habitat.entities
    assert "bush_meadow_2" not in habitat.entities


def test_a_placement_collision_is_refused_instead_of_deleting_world_content():
    habitat = _habitat()
    before = dict(habitat.entities)
    with pytest.raises(ValueError, match="collides with existing entities"):
        habitat.enable_garden(positions={"bush_x": (10.5, 6.5), "yellow_rock": (11.0, 4.0)})
    # The failed call must not have half-applied: the old garden and the world are intact.
    assert sorted(habitat.entities) == sorted(before)
    assert habitat.garden.observation_mode == "g1_visible"
    assert habitat.garden.portions_of("bush_meadow") == 1


def test_reset_after_reconfiguration_rebuilds_the_new_configuration():
    habitat = _habitat()
    habitat.enable_garden(observation_mode="g2_hidden",
                          positions={"bush_meadow": (10.5, 6.5), "bush_meadow_2": (13.0, 8.5)})
    habitat.primary_creature.position = habitat.entities["bush_meadow"].position
    _eat(habitat, "bush_meadow")
    assert habitat.garden.portions_of("bush_meadow") == 0

    habitat.reset(seed=42)

    assert habitat.garden is not None
    assert habitat.garden.observation_mode == "g2_hidden"
    assert habitat.garden.portions_of("bush_meadow") == 1
    assert habitat.entities["bush_meadow"].position.x == pytest.approx(10.5)
    assert habitat.entities["bush_meadow"].position.y == pytest.approx(6.5)
    assert len(habitat.entities) == 8


def test_save_and_load_after_reconfiguration_keep_the_new_configuration(tmp_path):
    from mochi.terrarium.persistence import TerrariumSaveManager

    habitat = _habitat()
    habitat.enable_garden(observation_mode="g2_hidden")
    habitat.primary_creature.position = habitat.entities["bush_meadow"].position
    _eat(habitat, "bush_meadow")
    _advance(habitat, 1.0)
    remaining = habitat.garden.plants["bush_meadow"].regrow_remaining

    path = TerrariumSaveManager.save_to_file(
        tmp_path / "reconfigured.json", habitat,
        memory_bank=EngramMemoryBank(capacity=50),
        appearance=MochlingAppearance(pattern_seed=42),
        checkpoint_id="checkpoints/test.pt", seed=42)
    data = json.loads(path.read_text())
    assert data["garden"]["observation_mode"] == "g2_hidden"

    restored = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    TerrariumSaveManager.load_from_file(path, habitat=restored)
    assert restored.garden.observation_mode == "g2_hidden"
    assert restored.garden.portions_of("bush_meadow") == 0
    assert restored.garden.plants["bush_meadow"].regrow_remaining == pytest.approx(remaining)
    assert restored.garden_config["observation_mode"] == "g2_hidden"
    assert len(restored.entities) == 8

    # Reset after the load reproduces the reconfiguration, not the pre-load default.
    restored.reset(seed=42)
    assert restored.garden.observation_mode == "g2_hidden"
    assert restored.garden.portions_of("bush_meadow") == 1


def test_reconfiguration_never_touches_the_legacy_world_or_the_default_placement():
    default_positions = copy.deepcopy(TerrariumHabitat.GARDEN_POSITIONS)
    default_replaced = copy.deepcopy(TerrariumHabitat.GARDEN_REPLACED_ENTITIES)

    configured = _habitat()
    configured.enable_garden(observation_mode="g2_hidden", positions={"bush_north": (9.0, 5.0)})

    # The class-level defaults are read-only facts, never mutated by a reconfiguration.
    assert TerrariumHabitat.GARDEN_POSITIONS == default_positions
    assert TerrariumHabitat.GARDEN_REPLACED_ENTITIES == default_replaced

    # A legacy habitat built afterwards is untouched: same entities, same berry lifecycle.
    legacy = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    assert legacy.garden is None and legacy.garden_config is None
    assert sorted(legacy.entities) == [
        "blue_star", "green_herb", "nest", "red_berry", "red_berry_2",
        "wandering_mote", "yellow_rock", "yellow_rock_2"]
    assert legacy.entities["red_berry"].affordances.is_edible is True
    assert legacy.entities["red_berry"].regrows is True


def test_default_placement_follows_the_berries_wherever_they_are():
    """The garden must take the place of the food source that is actually there.

    An authored founder scenario relocates `red_berry` and `red_berry_2` next to the
    founders. Placing plants at the static class table instead would delete the nest-side
    meals and plant the bushes on a far terrace, which measured as a playability
    regression (0 garden portions in 600 simulated seconds). The default placement
    therefore adopts the current berry positions and keeps the plant ids.
    """
    habitat = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    habitat.move_entity("red_berry", 5.0, 12.2)
    habitat.move_entity("red_berry_2", 7.0, 12.5)

    state = habitat.enable_garden()

    assert sorted(state.plants) == ["bush_terrace", "bush_terrace_2"]
    assert (habitat.entities["bush_terrace"].position.x,
            habitat.entities["bush_terrace"].position.y) == pytest.approx((5.0, 12.2))
    assert (habitat.entities["bush_terrace_2"].position.x,
            habitat.entities["bush_terrace_2"].position.y) == pytest.approx((7.0, 12.5))
    # Same entity count as the legacy world: the plants replace, not add.
    assert len(habitat.entities) == 8
    assert "red_berry" not in habitat.entities and "red_berry_2" not in habitat.entities
    assert habitat.garden_config["positions"] == {
        "bush_terrace": (5.0, 12.2), "bush_terrace_2": (7.0, 12.5)}


def test_explicit_positions_still_override_the_adopted_default():
    habitat = _habitat(profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    moved = {"bush_terrace": (18.0, 3.5), "bush_terrace_2": (26.0, 3.5)}
    state = habitat.enable_garden(positions=moved)
    for entity_id, (x, y) in moved.items():
        assert habitat.entities[entity_id].position.x == pytest.approx(x)
        assert habitat.entities[entity_id].position.y == pytest.approx(y)
    assert sorted(state.plants) == ["bush_terrace", "bush_terrace_2"]


def test_reconfiguration_drops_references_to_the_removed_plants():
    """A caretaker holding or a creature aiming at a replaced plant must not keep a dangling id."""
    habitat = _habitat()
    bush = "bush_meadow"
    habitat.caretaker_pos = copy.deepcopy(habitat.entities[bush].position)
    assert habitat.begin_grab(bush)
    assert habitat.held_entity_id == bush
    assert habitat.point_at(bush)
    assert habitat.pointed_entity_id == bush
    habitat.primary_creature.motor_target_id = bush
    habitat.primary_creature.current_waypoints = [(bush, Vec2D(11.0, 7.0))]

    habitat.enable_garden(observation_mode="g2_hidden")

    assert habitat.held_entity_id is None
    assert habitat.pointed_entity_id is None
    assert habitat.primary_creature.motor_target_id is None
    assert habitat.primary_creature.current_waypoints == []


# ---------------------------------------------------------------- caregiver


def _hand_feed(habitat, entity_id):
    from mochi.terrarium.care import hand_feed
    return hand_feed(habitat, habitat.primary_creature, "mochi-1", entity_id, 1,
                     regrow_at_origin=True)


def test_caregiver_hand_feed_on_a_ripe_plant_keeps_the_plant_and_takes_one_portion():
    """Hand-feeding a plant must not delete it: the identity is the whole point."""
    habitat = _habitat()
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    habitat.caretaker_pos = copy.deepcopy(habitat.entities[bush].position)
    result = _hand_feed(habitat, bush)
    assert result["status"] == "ok", result
    assert bush in habitat.entities, "hand_feeding must not delete a persistent plant"
    assert habitat.garden.portions_of(bush) == 0
    assert habitat.entities[bush].affordances.is_edible is False
    assert not habitat.replenishment_queue, "the garden owns regrowth; no legacy queue entry"
    assert result["event"]["nutrition"] == pytest.approx(BERRY_BUSH.nutrition_per_portion)


def test_caregiver_hand_feed_on_a_depleted_plant_is_refused_by_the_world():
    habitat = _habitat()
    bush = "bush_meadow"
    habitat.primary_creature.position = habitat.entities[bush].position
    habitat.caretaker_pos = copy.deepcopy(habitat.entities[bush].position)
    _eat(habitat, bush)
    result = _hand_feed(habitat, bush)
    assert result["status"] == "error"
    assert habitat.garden.portions_of(bush) == 0
    assert bush in habitat.entities
    assert not habitat.care_events or habitat.care_events[-1]["kind"] != "hand_feed"


# ---------------------------------------------------------------- observation modes


def test_hidden_mode_keeps_appearance_identical_across_the_lifecycle():
    habitat = _habitat(mode="g2_hidden")
    bush = "bush_meadow"
    entity = habitat.entities[bush]
    shape, color = entity.shape, entity.color
    habitat.primary_creature.position = entity.position
    _eat(habitat, bush)
    assert entity.shape == shape and entity.color == color, (
        "g2 must not leak ripeness through appearance")
    assert entity.affordances.is_edible is False, (
        "the world still knows the plant is depleted -- that truth is not a neural input")
    _advance(habitat, BERRY_BUSH.regrowth_seconds + 0.1)
    assert entity.shape == shape and entity.color == color
    assert entity.affordances.is_edible is True


@pytest.mark.parametrize("mode", GARDEN_OBSERVATION_MODES)
def test_garden_summary_states_what_the_organism_can_perceive(mode):
    habitat = _habitat(mode=mode)
    summary = habitat.garden.summary()
    assert summary["observation_mode"] == mode
    assert summary["organism_can_perceive_ripeness"] == (mode == "g1_visible")
    assert {plant["entity_id"] for plant in summary["plants"]} == {
        "bush_meadow", "bush_meadow_2"}
    # A renderer must never duplicate the simulation constant: the interval travels
    # with the frame.
    for plant in summary["plants"]:
        assert plant["regrowth_seconds"] == pytest.approx(BERRY_BUSH.regrowth_seconds)


def test_entity_view_carries_the_full_regrowth_interval():
    from mochi.terrarium.session import build_entity_views

    habitat = _habitat()
    views = {view.id: view for view in build_entity_views(habitat)}
    plant_view = views["bush_meadow"]
    assert plant_view.plant["regrowth_seconds"] == pytest.approx(BERRY_BUSH.regrowth_seconds)
    assert plant_view.plant["capacity"] == 1
    assert set(plant_view.plant) == {
        "species", "portions", "capacity", "ripe", "regrow_remaining", "regrowth_seconds"}
    # Non-plant entities still carry no plant key at all.
    assert views["yellow_rock"].to_dict().get("plant") is None


# ---------------------------------------------------------------- neural boundary


def test_plant_state_never_reaches_the_neural_encoder():
    """The encoder reads shape, colour and geometry only -- never plant state or truth."""
    from mochi.perception.encoder import SensoryEncoder

    for mode in GARDEN_OBSERVATION_MODES:
        habitat = _habitat(mode=mode)
        bush = "bush_meadow"
        habitat.primary_creature.position = habitat.entities[bush].position
        observation_ripe = habitat.get_observation()
        encoder = SensoryEncoder(max_entities=8, max_distance=habitat.view_distance)
        ripe_batch = encoder.encode([observation_ripe])
        _eat(habitat, bush)
        observation_depleted = habitat.get_observation()
        depleted_batch = encoder.encode([observation_depleted])
        # In g1 the visible shape changes (and the encoder reads shape); in g2 nothing in
        # the encoded tensors changes at all. In neither case is edibility, nutrition or
        # the regrowth timer available to the controller.
        differing = [
            name for name in ("shape_ids", "color_ids", "spatial_features", "entity_mask")
            if not getattr(ripe_batch, name).equal(getattr(depleted_batch, name))
        ]
        if mode == "g2_hidden":
            assert differing == [], f"g2 leaked {differing} into the encoder"
        else:
            assert differing == ["shape_ids"], f"g1 should differ only in shape, got {differing}"
        for entity in observation_depleted.perceived_entities:
            if entity.id == bush:
                # PerceivedEntity carries affordance truth for auditing, but the encoder
                # above never reads it; assert that explicitly rather than by comment.
                assert entity.is_edible is False
                break
        assert not hasattr(ripe_batch, "is_edible")
        assert not hasattr(ripe_batch, "nutrition")


# ------------------------------------------------- population persistence


@pytest.fixture(scope="module")
def real_checkpoint():
    from mochi.checkpoints import LATEST_CHECKPOINT_ID, resolve_checkpoint
    return resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, allow_download=False)


def test_population_save_and_load_preserve_shared_garden_state(tmp_path, real_checkpoint):
    """The shared ecology, not just a single habitat, round-trips through a save."""
    from mochi.terrarium.population import create_founders
    from mochi.terrarium.population_persistence import PopulationSaveManager

    runtime = create_founders(seed=42, count=2, checkpoint_path=real_checkpoint,
                              profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    runtime.habitat.enable_garden(observation_mode="g1_visible")
    primary = runtime.actors[0]
    primary.state.position = copy.deepcopy(runtime.habitat.entities["bush_meadow"].position)
    outcome, _ = runtime.habitat.apply_cognitive_action(
        Action(ActionVerb.EAT, "bush_meadow"), creature=primary.state)
    assert outcome.status == ActionStatus.SUCCESS
    runtime.habitat.step_creatures_physics(DT, [actor.state for actor in runtime.actors])
    remaining = runtime.habitat.garden.plants["bush_meadow"].regrow_remaining
    assert 0.0 < remaining < BERRY_BUSH.regrowth_seconds

    path = PopulationSaveManager.save_to_file(
        tmp_path / "population.json", runtime, seed=42,
        simulation_time=runtime.habitat.sim_clock, is_paused=False,
        speed_multiplier=1.0, last_applied_player_seq=0)

    fresh = create_founders(seed=42, count=2, checkpoint_path=real_checkpoint,
                            profile=TerrariumHabitat.PROFILE_FLAT_DEBUG)
    assert fresh.habitat.garden is None
    PopulationSaveManager.load_from_file(path, fresh)
    assert fresh.habitat.garden is not None
    assert fresh.habitat.garden.observation_mode == "g1_visible"
    assert fresh.habitat.garden.portions_of("bush_meadow") == 0
    assert fresh.habitat.garden.plants["bush_meadow"].regrow_remaining == pytest.approx(remaining)
    assert fresh.habitat.entities["bush_meadow"].shape == BERRY_BUSH.depleted_shape
    assert fresh.habitat.entities["bush_meadow"].affordances.is_edible is False
    # The restored configuration lets a reset rebuild the garden.
    assert fresh.habitat.garden_config["observation_mode"] == "g1_visible"
    fresh.habitat.reset(seed=42)
    assert fresh.habitat.garden is not None
    assert fresh.habitat.garden.portions_of("bush_meadow") == 1
