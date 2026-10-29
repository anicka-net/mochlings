"""The `starter_food` scenario option: one real food entity at the birth spot.

This is an *environment* option, not a memory, reward or caretaker feed. The
tests pin exactly that: the default world is byte-unchanged, the authored berry
is an ordinary food entity with the same cue/nutrition/consumption rules, the
newborn's memory bank is still empty, and the newborn's body is untouched.

Scripted controllers here are explicitly scripted test fixtures, not trained
Mochlings; the checkpoint is only needed so a birth can be constructed.
"""
import copy
import random
from types import SimpleNamespace

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.perception.encoder import SensoryEncoder
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population import CreatureActor, SharedWorldRuntime
from mochi.terrarium.population_persistence import PopulationSaveManager

FOUNDER_COATS = (('#A5D8F3', '#6A85D6'), ('#9CDCB4', '#6AAB7B'))


class ScriptedTestBrain:
    """Explicitly scripted physical test controller, not a trained Mochling."""

    def __init__(self, action, seed):
        self.action = action
        self.memory_bank = EngramMemoryBank()
        self.context = SimpleNamespace(token_ids=[])
        self.action_selector = SimpleNamespace(rng=random.Random(seed))
        self.encoder = SensoryEncoder()
        self.observations = []

    def decide(self, observation):
        self.observations.append(observation)
        self.action_selector.rng.random()
        return self.action

    def get_last_selection_telemetry(self):
        return {}

    def get_last_memory_state(self):
        return {'engrams_retrieved': []}

    # Save/restore attests the controller bytes; a scripted fixture declares
    # an explicit identity rather than pretending to be a trained checkpoint.
    checkpoint_identity = {'checkpoint_id': 'scripted-test-fixture',
                           'sha256': '0' * 64}


@pytest.fixture(scope='module')
def checkpoint_path():
    from mochi.checkpoints import LATEST_CHECKPOINT_ID, resolve_checkpoint
    return resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, allow_download=False)


def scripted_family(*, checkpoint, starter_food=False):
    world = TerrariumHabitat(seed=42)
    nest = world.nest_pos
    actors = []
    for i in range(2):
        state = world.primary_creature if i == 0 else CreatureState(
            position=Vec2D(nest.x + .2 * i, nest.y))
        brain = ScriptedTestBrain(Action(ActionVerb.LOOK), i)
        appearance = MochlingAppearance(base_color=FOUNDER_COATS[i][0],
                                        accent_color=FOUNDER_COATS[i][1])
        cognition = CognitionState(brain, brain.memory_bank, appearance)
        actors.append(CreatureActor(f'mochi-{i + 1}', f'Actor {i + 1}', state, cognition))
    runtime = SharedWorldRuntime(world, actors)
    runtime.family.checkpoint_path = str(checkpoint)
    runtime.family.starter_food = starter_food
    return runtime


def deliver_birth(runtime):
    nest = runtime.habitat.nest_pos
    for actor in runtime.actors:
        actor.state.position = Vec2D(nest.x, nest.y)
        actor.state.body_state = BodyState(energy=.9, hunger=.2, fatigue=.1, curiosity=.5)
    assert runtime.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    for _ in range(20):
        runtime.step()
    assert len(runtime.actors) == 3
    return next(a for a in runtime.actors if a.id == 'mochi-3')


def test_default_scenario_places_no_starter_food(checkpoint_path):
    population = scripted_family(checkpoint=checkpoint_path)
    assert population.family.starter_food is False
    before = set(population.habitat.entities)
    deliver_birth(population)
    assert set(population.habitat.entities) == before
    assert not [eid for eid in population.habitat.entities if eid.startswith('starter_berry')]


def test_starter_food_is_one_ordinary_food_entity_at_the_birth_spot(checkpoint_path):
    population = scripted_family(checkpoint=checkpoint_path, starter_food=True)
    child = deliver_birth(population)
    starters = [eid for eid in population.habitat.entities if eid.startswith('starter_berry')]
    assert starters == ['starter_berry_1']
    entity = population.habitat.entities['starter_berry_1']
    # Ordinary food: same cue family, nutrition and consumption rules as world food.
    assert entity.entity_type is EntityType.FOOD
    assert entity.shape is ShapeType.CIRCLE and entity.color is ColorType.RED
    assert entity.affordances.nutrition == pytest.approx(0.40)
    assert entity.affordances.is_edible is True
    # At the child's own position, and nobody consumed it for free.
    assert entity.position.x == pytest.approx(child.state.position.x)
    assert entity.position.y == pytest.approx(child.state.position.y)
    assert (entity.position - child.state.position).norm() == pytest.approx(0.0)


def test_starter_food_changes_no_body_brain_memory_or_reward(checkpoint_path):
    default = scripted_family(checkpoint=checkpoint_path)
    with_starter = scripted_family(checkpoint=checkpoint_path, starter_food=True)
    child_default = deliver_birth(default)
    child_starter = deliver_birth(with_starter)
    # A brand-new, empty owner either way: the option is not a memory, a reward
    # or a hand-feed, and it does not touch physiology.
    assert len(child_starter.cognition.memory_bank) == 0
    assert child_starter.cognition.decision_history == []
    assert child_starter.cognition.action_event_seq == 0
    assert child_starter.cognition.brain.context.token_ids == []
    assert child_starter.cognition.latest_written_engram_id is None
    assert child_starter.state.body_state.to_dict() == child_default.state.body_state.to_dict()
    assert child_starter.life.to_dict() == child_default.life.to_dict()
    # The child still has to act for anything to be consumed: world food is
    # removed only by a real executed `eat`, and nothing has acted here.
    assert 'starter_berry_1' in with_starter.habitat.entities


def test_starter_food_option_survives_save_and_load(checkpoint_path):
    from mochi.terrarium.population import create_founders

    # The real scenario path, both defaults and the option.
    default = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path,
                              profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,
                              family_demo=True)
    assert default.family.starter_food is False
    population = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path,
                                 profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,
                                 family_demo=True, starter_food=True)
    assert population.family.starter_food is True
    saved = PopulationSaveManager.save_to_dict(
        population, seed=42, simulation_time=population.habitat.sim_clock,
        is_paused=True, speed_multiplier=1.0, last_applied_player_seq=0)
    assert saved['family']['scenario']['starter_food'] is True
    def fresh_runtime():
        return create_founders(seed=42, count=2, checkpoint_path=checkpoint_path,
                               profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,
                               family_demo=True)

    restored = fresh_runtime()
    PopulationSaveManager.restore_population(copy.deepcopy(saved), restored,
                                             checkpoint_path=checkpoint_path)
    assert restored.family.starter_food is True
    # An older save that predates the field restores the default, unchanged.
    legacy = copy.deepcopy(saved)
    legacy['family']['scenario'].pop('starter_food')
    legacy_runtime = fresh_runtime()
    PopulationSaveManager.restore_population(legacy, legacy_runtime,
                                             checkpoint_path=checkpoint_path)
    assert legacy_runtime.family.starter_food is False


# --- E1b birth-scenario arms -------------------------------------------------

def test_birth_scenario_defaults_to_none_and_preserves_the_e1_alias(checkpoint_path):
    from mochi.terrarium.population import BirthScenario, STARTER_FOOD_SCENARIO
    population = scripted_family(checkpoint=checkpoint_path)
    assert population.family.birth_scenario is None
    assert population.family.starter_food is False
    # The historical flag keeps its exact E1 meaning: one berry at the nest,
    # regrowing at origin, under the id prefix used by the E1 traces.
    assert STARTER_FOOD_SCENARIO.food == 'patch'
    assert STARTER_FOOD_SCENARIO.offset == (0.0, 0.0)
    assert STARTER_FOOD_SCENARIO.food_offset == (0.0, 0.0)
    assert STARTER_FOOD_SCENARIO.rooted is False
    assert STARTER_FOOD_SCENARIO.entity_prefix == 'starter_berry_'
    with pytest.raises(ValueError):
        BirthScenario(food='sometimes')


def test_once_arm_food_never_regrows_and_rooted_food_cannot_be_pushed(checkpoint_path):
    from mochi.terrarium.population import BirthScenario
    scenario = BirthScenario(name='test/once', offset=(3.5, 0.0), food='once',
                             food_offset=(0.0, 0.0), rooted=True)
    population = scripted_family(checkpoint=checkpoint_path)
    population.family.birth_scenario = scenario
    child = deliver_birth(population)
    foods = [eid for eid in population.habitat.entities if eid.startswith('birth_food_')]
    assert foods == ['birth_food_1']
    entity = population.habitat.entities['birth_food_1']
    # Born away from the nest, food exactly at the child's feet and rooted.
    assert child.state.position.x > population.habitat.nest_pos.x + 2.0
    assert (entity.position - child.state.position).norm() == pytest.approx(0.0)
    assert entity.regrows is False
    assert entity.affordances.is_movable is False
    # Consumption of a one-time entity queues no replenishment at all.
    before = len(population.habitat.replenishment_queue)
    population.habitat.apply_cognitive_action(
        Action(ActionVerb.EAT, entity.id), creature=child.state)
    assert entity.id not in population.habitat.entities
    assert len(population.habitat.replenishment_queue) == before


def test_patch_arm_food_regrows_at_origin(checkpoint_path):
    from mochi.terrarium.population import BirthScenario
    scenario = BirthScenario(name='test/patch', offset=(3.5, 0.0), food='patch',
                             food_offset=(0.0, 0.0), rooted=True)
    population = scripted_family(checkpoint=checkpoint_path)
    population.family.birth_scenario = scenario
    child = deliver_birth(population)
    entity = population.habitat.entities['birth_food_1']
    population.habitat.apply_cognitive_action(
        Action(ActionVerb.EAT, entity.id), creature=child.state, regrow_at_origin=True)
    queued = population.habitat.replenishment_queue
    assert queued, "a patch arm meal must queue replenishment"
    origin = queued[-1]["position"]
    assert origin["x"] == pytest.approx(entity.position.x)
    assert origin["y"] == pytest.approx(entity.position.y)


def test_birth_scenario_survives_save_and_load(checkpoint_path):
    from mochi.terrarium.population import BirthScenario, create_founders

    def fresh_runtime():
        return create_founders(seed=42, count=2, checkpoint_path=checkpoint_path,
                               profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,
                               family_demo=True)

    population = fresh_runtime()
    population.family.birth_scenario = BirthScenario(
        name='test/save', offset=(3.5, 0.0), food='once', food_offset=(0.25, 0.0),
        rooted=True, entity_prefix='authored_')
    saved = PopulationSaveManager.save_to_dict(
        population, seed=42, simulation_time=population.habitat.sim_clock,
        is_paused=True, speed_multiplier=1.0, last_applied_player_seq=0)
    assert saved['family']['scenario']['birth_scenario']['food'] == 'once'
    restored = fresh_runtime()
    PopulationSaveManager.restore_population(copy.deepcopy(saved), restored,
                                             checkpoint_path=checkpoint_path)
    scenario = restored.family.birth_scenario
    assert scenario.name == 'test/save' and scenario.food == 'once'
    assert scenario.offset == (3.5, 0.0) and scenario.food_offset == (0.25, 0.0)
    assert scenario.rooted is True and scenario.entity_prefix == 'authored_'
    # A save that predates the field restores None: plain nest birth, no food.
    legacy = copy.deepcopy(saved)
    legacy['family']['scenario'].pop('birth_scenario')
    fresh = fresh_runtime()
    PopulationSaveManager.restore_population(legacy, fresh, checkpoint_path=checkpoint_path)
    assert fresh.family.birth_scenario is None


def test_regrows_flag_round_trips_and_old_saves_default_to_true(checkpoint_path):
    """`regrows` is a new per-entity field; a save written before it must load as True.

    Ordinary world food regrows, so the default must preserve old behaviour exactly,
    and a non-boolean value must be rejected rather than coerced.
    """
    from mochi.terrarium.persistence import TerrariumSaveManager
    from mochi.terrarium.population import create_founders

    runtime = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path,
                              profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,
                              family_demo=True)
    actor = runtime.actors[0]
    cognition = actor.cognition
    saved = TerrariumSaveManager.save_to_dict(
        habitat=runtime.habitat, memory_bank=cognition.memory_bank,
        appearance=cognition.appearance,
        checkpoint_id=str(cognition.brain.checkpoint_identity["checkpoint_id"]),
        brain=cognition.brain, seed=42)
    assert saved["entities"]["red_berry"]["regrows"] is True

    # An old save has no `regrows` key: it must come back as True, not missing.
    legacy = copy.deepcopy(saved)
    legacy["entities"]["red_berry"].pop("regrows")
    fresh = TerrariumHabitat(profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    TerrariumSaveManager.restore_from_dict(legacy, habitat=fresh)
    assert fresh.entities["red_berry"].regrows is True

    bad = copy.deepcopy(saved)
    bad["entities"]["red_berry"]["regrows"] = "yes"
    with pytest.raises(ValueError, match="regrows must be a boolean"):
        TerrariumSaveManager.restore_from_dict(
            bad, habitat=TerrariumHabitat(profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT))


def test_a_rooted_patch_berry_regrows_at_its_origin_even_when_the_world_is_full():
    """Authored rooted food carries its own slot on top of the baseline population.

    The habitat replenishes only while it holds fewer than 8 entities (the baseline
    count). A one-off authored berry is the 9th entity, so without an explicit
    exemption a patch berry could never regrow while the baseline food was intact —
    which would quietly turn the "patch" arm into a "once" arm.
    """
    habitat = TerrariumHabitat(profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    assert len(habitat.entities) == 8
    authored = habitat.spawn_entity(kind="food", shape="circle", color="red",
                                    x=3.5, y=12.2, entity_id="authored_berry",
                                    nutrition=0.40, movable=False, authored=True)
    assert len(habitat.entities) == 9
    entity = habitat.entities[authored]
    habitat.queue_replenishment(entity, delay=4.0, at_origin=True)
    del habitat.entities[authored]
    assert len(habitat.entities) == 8
    habitat._step_replenishment(5.0)
    assert len(habitat.entities) == 9
    regrown = [e for eid, e in habitat.entities.items() if eid != authored]
    positions = [(round(e.position.x, 3), round(e.position.y, 3))
                 for e in habitat.entities.values()]
    assert (3.5, 12.2) in positions
    # The regrown berry is still rooted: it is the same object the child could not push.
    rooted = [e for e in habitat.entities.values()
              if e.entity_type == EntityType.FOOD
              and (round(e.position.x, 3), round(e.position.y, 3)) == (3.5, 12.2)]
    assert len(rooted) == 1
    assert rooted[0].affordances.is_movable is False
    assert regrown  # the baseline food was not disturbed


def test_the_cap_exemption_belongs_to_the_authored_marker_not_to_rootedness():
    """A rooted entity that the scenario did not author is still baseline food.

    Rootedness and authorship are different facts, and the cap exemption must follow
    authorship: otherwise any hand-made rooted object would quietly grow the world
    past its baseline population.
    """
    habitat = TerrariumHabitat(profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    habitat.spawn_entity(kind="food", shape="circle", color="red",
                         x=3.5, y=12.2, entity_id="rooted_not_authored",
                         nutrition=0.40, movable=False)
    assert len(habitat.entities) == 9
    entry = habitat.entities["rooted_not_authored"]
    assert entry.authored is False
    habitat.queue_replenishment(entry, delay=1.0, at_origin=True)
    del habitat.entities["rooted_not_authored"]
    assert len(habitat.entities) == 8
    habitat._step_replenishment(2.0)
    # Baseline food is at its cap, so nothing regrows: authorship, not movability, is
    # what earns the extra slot.
    assert len(habitat.entities) == 8
    assert "rooted_not_authored" not in habitat.entities


def test_ordinary_food_still_replenishes_only_below_the_baseline_cap():
    """The cap exemption belongs to authored scenario food, not to ordinary food."""
    habitat = TerrariumHabitat(profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    food = [e for e in habitat.entities.values()
            if e.affordances.is_edible and e.affordances.is_movable]
    assert food, "the baseline world must contain ordinary food"
    berry = food[0]
    habitat.queue_replenishment(berry, delay=1.0)
    habitat._step_replenishment(2.0)
    # Nothing was removed, so the habitat is at its baseline cap: no regrowth.
    assert len(habitat.entities) == 8
    assert [round(e.position.x, 3) for e in habitat.entities.values()]  # world intact
    del habitat.entities[berry.id]
    assert len(habitat.entities) == 7
    habitat._step_replenishment(2.0)
    assert len(habitat.entities) == 8
