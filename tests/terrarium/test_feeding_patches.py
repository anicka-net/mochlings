"""World-owned food availability; no scripted controller decisions."""
import copy

import pytest

from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.persistence import TerrariumSaveManager
from mochi.terrarium.population_session import PopulationSession


def test_regrowth_preserves_consumed_position_and_waits_for_capacity():
    world = TerrariumHabitat(seed=42, profile='layered_habitat')
    food = world.entities.pop('red_berry')
    world.queue_replenishment(food, delay=.1, at_origin=True)
    world.spawn_entity('toy', 'star', 'blue', 5, 12.2)
    assert len(world.entities) == 8
    world.step_physics(.2)
    assert len(world.replenishment_queue) == 1
    assert world.replenishment_queue[0]['time_left'] == 0
    world.entities.pop('red_berry_2')
    previous = set(world.entities)
    world.step_physics(.05)
    new_ids = set(world.entities) - previous
    assert len(new_ids) == 1 and not world.replenishment_queue
    assert world.entities[new_ids.pop()].position == food.position
    world.step_physics(.05)
    assert len(world.entities) == 8


def test_regrowth_origin_is_staged_and_saved_without_aliasing():
    world = TerrariumHabitat(seed=42, profile='layered_habitat')
    food = world.entities.pop('red_berry')
    world.queue_replenishment(food, at_origin=True)
    bundle = TerrariumSaveManager.save_to_dict(world, EngramMemoryBank(),
        MochlingAppearance(), checkpoint_id='test')
    bad = copy.deepcopy(bundle)
    bad['tick'] = 99
    bad['replenishment_queue'][0]['position']['x'] = float('nan')
    with pytest.raises(ValueError, match='origin'):
        TerrariumSaveManager.restore_from_dict(bad, habitat=world)
    assert world.tick == 0
    restored = TerrariumHabitat(seed=1)
    TerrariumSaveManager.restore_from_dict(bundle, habitat=restored)
    restored.step_physics(.1)
    assert bundle['replenishment_queue'][0]['time_left'] == 10
    assert restored.replenishment_queue[0]['position'] == {'x': food.position.x, 'y': food.position.y}


def test_actual_founders_feed_and_regrow_without_policy_override():
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat')
    first_positions = {eid: e.position for eid, e in session.habitat.entities.items()}
    meals = {a.id: 0 for a in session.actors}
    minimum_energy = {a.id: 1 for a in session.actors}
    for _ in range(100):
        session.step()
        for actor in session.actors:
            audit = session.runtime.last_step_audits[actor.id]
            if audit['outcome']['nutrition_gained'] > 0:
                assert audit['executed_action']['verb'] == 'eat'
                meals[actor.id] += 1
            minimum_energy[actor.id] = min(minimum_energy[actor.id], actor.state.body_state.energy)
    assert all(n >= 2 for n in meals.values()), meals
    assert all(e > 0 for e in minimum_energy.values()), minimum_energy
    assert session.habitat.replenishment_counter > 0
    frame = session.get_world_state().to_dict()
    assert all(item['seconds_remaining'] >= 0 for item in frame['ecology']['regrowing'])
    session.reset_world(seed=42)
    assert {eid: e.position for eid, e in session.habitat.entities.items()} == first_positions
