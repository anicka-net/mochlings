"""Actor-explicit operations on one shared habitat, without rebinding its primary."""

import copy

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.habitat import TerrariumHabitat


def test_actor_perception_and_novelty_are_independent_snapshots():
    world = TerrariumHabitat(seed=42, view_distance=2)
    first = world.primary_creature
    first.position = world.entities['red_berry'].position
    second = CreatureState(position=Vec2D(1, 1), body_state=BodyState(hunger=.1))
    before = world.get_observation(creature=first)
    other = world.get_observation(creature=second)
    assert 'red_berry' in [e.id for e in before.perceived_entities]
    assert 'red_berry' not in [e.id for e in other.perceived_entities]
    assert before.body_state != other.body_state
    assert before.caretaker.rel_x != other.caretaker.rel_x
    assert world.count_novel_stimuli(first) > 0
    assert world.count_novel_stimuli(first) == 0
    assert not second.seen_entity_ids
    world.apply_cognitive_action(Action(ActionVerb.EAT, 'red_berry'), creature=first)
    assert 'red_berry' in [e.id for e in before.perceived_entities]
    assert world.primary_creature is first


def test_shared_food_is_consumed_once_and_secondary_actions_do_not_rebind_primary():
    world = TerrariumHabitat(seed=42)
    first = world.primary_creature
    first.position = world.entities['red_berry'].position
    second = CreatureState(position=first.position)
    first_before = copy.deepcopy(vars(first))
    action = Action(ActionVerb.EAT, 'red_berry')
    winner, _ = world.apply_cognitive_action(action, creature=second)
    loser, _ = world.apply_cognitive_action(action, creature=first)
    assert winner.nutrition_gained > 0
    assert loser.nutrition_gained == 0
    assert loser.executed_action.verb == ActionVerb.WAIT
    assert loser.status.value != 'success'
    assert len(world.replenishment_queue) == 1
    assert world.primary_creature is first
    assert first.position == first_before['position']
    assert first.body_state == first_before['body_state']


def test_two_motors_share_once_only_ecology():
    world = TerrariumHabitat(seed=42)
    first = world.primary_creature
    second = CreatureState(position=Vec2D(12, 8))
    world.apply_cognitive_action(Action(ActionVerb.APPROACH, 'red_berry'), creature=first)
    world.apply_cognitive_action(Action(ActionVerb.APPROACH, 'blue_star'), creature=second)
    a, b = first.position, second.position
    world.queue_replenishment(world.entities['green_herb'])
    mote_before = world.entities['wandering_mote'].position
    velocity = world.mote_velocity
    world.step_creatures_physics(.1, [first, second])
    assert first.position != a and second.position != b
    assert world.replenishment_queue[0]['time_left'] == pytest.approx(9.9)
    assert world.entities['wandering_mote'].position == mote_before + velocity * .1
    assert world.primary_creature is first
    assert first.current_waypoints is not second.current_waypoints


def test_actor_rest_does_not_recover_or_mark_the_other_creature():
    world = TerrariumHabitat(seed=42)
    first = world.primary_creature
    first.position = world.nest_pos
    first.body_state = BodyState(fatigue=.8)
    second = CreatureState(position=Vec2D(world.width - 1, world.height - 1),
                           body_state=BodyState(fatigue=.8))
    world.apply_circadian_rest('wait', {}, world.day_length / 2, creature=first)
    world.apply_circadian_rest('wait', {}, world.day_length / 2, creature=second)
    assert first.is_sleeping and first.sleep_ticks == 1
    assert first.body_state.fatigue < .8
    assert not second.is_sleeping and second.sleep_ticks == 0
    assert second.body_state.fatigue == .8


@pytest.mark.parametrize('dt', [-1, float('nan'), float('inf')])
def test_invalid_shared_physics_duration_does_not_mutate_world(dt):
    world = TerrariumHabitat(seed=42)
    world.queue_replenishment(world.entities['red_berry'])
    with pytest.raises(ValueError):
        world.step_creatures_physics(dt, [world.primary_creature])
    assert world.replenishment_queue[0]['time_left'] == 10


def test_duplicate_body_rejected_before_shared_ecology_advances():
    world = TerrariumHabitat(seed=42)
    world.queue_replenishment(world.entities['red_berry'])
    with pytest.raises(ValueError, match='twice'):
        world.step_creatures_physics(.1, [world.primary_creature, world.primary_creature])
    assert world.replenishment_queue[0]['time_left'] == 10
