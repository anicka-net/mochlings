"""Shared-world scheduling tests; scripted fixtures are not learned-policy results."""
import copy
import json
import random
from types import SimpleNamespace

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.memory.bank import EngramMemoryBank
from mochi.perception.encoder import SensoryEncoder
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population import CreatureActor, SharedWorldRuntime, create_founders
from mochi.terrarium.session import TerrariumSession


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


def scripted_population(action=Action(ActionVerb.EAT, 'red_berry')):
    world = TerrariumHabitat(seed=42)
    world.primary_creature.position = world.entities['red_berry'].position
    actors = []
    for i in range(2):
        state = world.primary_creature if not i else CreatureState(position=world.creature_pos)
        brain = ScriptedTestBrain(action, i)
        cognition = CognitionState(brain, brain.memory_bank, MochlingAppearance())
        actors.append(CreatureActor(f'mochi-{i+1}', f'Actor {i+1}', state, cognition))
    return SharedWorldRuntime(world, actors)


def test_common_pre_action_observation_single_consumption_and_rotating_priority():
    population = scripted_population()
    first = population.step()
    assert first['mochi-1']['executed_action']['status'] == 'success'
    assert first['mochi-2']['executed_action']['status'] == 'rejected_unknown_target'
    for actor in population.actors:
        assert 'red_berry' in [e.id for e in actor.cognition.brain.observations[0].perceived_entities]
    world = population.habitat
    assert world.tick == 1 and world.sim_clock == .4
    assert len(world.replenishment_queue) == 1
    assert world.replenishment_queue[0]['time_left'] == 10
    assert first['mochi-2']['world_state']['entities'].get('red_berry')
    assert len(population.actors[0].cognition.memory_bank) == 1
    assert len(population.actors[1].cognition.memory_bank) == 1
    # Restore a food item at the same position; the second round's priority rotates.
    world.spawn_entity('food', 'circle', 'red', world.creature_pos.x, world.creature_pos.y,
                       entity_id='red_berry', nutrition=.45)
    second = population.step()
    assert second['mochi-2']['executed_action']['status'] == 'success'
    assert second['mochi-1']['executed_action']['status'] == 'rejected_unknown_target'
    assert world.sim_clock == .8 and world.tick == 2
    assert world.replenishment_queue[0]['time_left'] == pytest.approx(9.6)
    # Records remain snapshots after later shared-world changes.
    assert first['mochi-1']['tick'] == 1
    assert len(first['mochi-1']['world_state']['entities']) == 8
    json.dumps(first)


def test_memory_context_and_rng_do_not_cross_actors():
    population = scripted_population()
    a, b = population.actors
    population.step()
    b_rng = b.cognition.brain.action_selector.rng.getstate()
    b_memory = copy.deepcopy([e.to_dict() for e in b.cognition.memory_bank.engrams])
    a.cognition.memory_bank.clear()
    a.cognition.brain.context.token_ids.append(123)
    a.cognition.brain.action_selector.rng.random()
    assert b.cognition.brain.context.token_ids == []
    assert b.cognition.brain.action_selector.rng.getstate() == b_rng
    assert [e.to_dict() for e in b.cognition.memory_bank.engrams] == b_memory


def test_actor_audit_has_all_seven_dimensions_and_no_answer_keys_in_encoder():
    audit = scripted_population().step()['mochi-2']
    assert {'world_state', 'observation', 'body_state', 'model_inputs',
            'proposed_action', 'executed_action', 'outcome'} <= audit.keys()
    assert audit['mochling_id'] == 'mochi-2'
    encoded = audit['model_inputs']['encoded_sensory_batch']
    assert not {'entity_type','is_edible','nutrition','name','parent_ids'} & encoded.keys()
    assert encoded['body_vector'][0] == pytest.approx(list(audit['body_state'].values()))


def test_sleep_consolidation_is_per_actor_and_once_per_episode():
    population = scripted_population(Action(ActionVerb.WAIT))
    world = population.habitat
    world.sim_clock = 110
    world.primary_creature.position = world.nest_pos
    population.actors[1].state.position = Vec2D(world.width-1,world.height-1)
    for _ in range(27):
        population.step()
    assert population.actors[0].cognition.sleep_consolidation_count == 1
    assert population.actors[1].cognition.sleep_consolidation_count == 0
    assert len(population.actors[0].cognition.decision_history) == 27
    assert world.tick == 27 and world.sim_clock == pytest.approx(120.8)


def test_shared_aliases_and_mismatched_cadence_rejected():
    population = scripted_population()
    a,b = population.actors
    b.cognition.brain.action_selector.rng = a.cognition.brain.action_selector.rng
    with pytest.raises(ValueError,match='independent'):
        SharedWorldRuntime(population.habitat,list(population.actors))
    population = scripted_population()
    population.actors[1].cognition.cognition_interval = .8
    with pytest.raises(ValueError,match='cadence'):
        SharedWorldRuntime(population.habitat,list(population.actors))


def test_real_single_actor_population_matches_legacy_decisions_and_memories():
    legacy = TerrariumSession(seed=42)
    population = create_founders(seed=42, count=1)
    actor = population.actors[0]
    for _ in range(12):
        state = legacy.step()
        records = population.step()
        assert population.habitat.creature_pos == legacy.habitat.creature_pos
        assert actor.state.body_state == legacy.habitat.body_state
        assert actor.state.working_state == legacy.habitat.working_state
        assert records[actor.id]['proposed_action'] == state.mochling.action
        assert actor.cognition.decision_history == legacy.decision_history
        assert [e.to_dict() for e in actor.cognition.memory_bank.engrams] == [
            e.to_dict() for e in legacy.memory_bank.engrams]
        assert population.habitat.sim_clock == legacy.habitat.sim_clock


def test_real_two_controller_replay_is_deterministic_and_cpu_only():
    first = create_founders(seed=42)
    second = create_founders(seed=42)
    for _ in range(8):
        assert first.step() == second.step()
    for a,b in zip(first.actors, second.actors):
        assert a.state.position == b.state.position
        assert a.cognition.brain.device.type == 'cpu'
        assert a.cognition.action_event_seq == 8
        assert a.cognition.brain is not b.cognition.brain


def test_reset_one_cognition_preserves_sibling_and_ambient_torch_rng():
    import torch
    population = create_founders(seed=42)
    for _ in range(5):
        population.step()
    a,b = population.actors
    b.cognition.brain.context.token_ids.append(7)
    b_rng = b.cognition.brain.action_selector.rng.getstate()
    b_memories = copy.deepcopy([e.to_dict() for e in b.cognition.memory_bank.engrams])
    ambient = torch.get_rng_state().clone()
    a.cognition.reset(seed=77)
    assert torch.equal(torch.get_rng_state(), ambient)
    assert b.cognition.brain.context.token_ids == [7]
    assert b.cognition.brain.action_selector.rng.getstate() == b_rng
    assert [e.to_dict() for e in b.cognition.memory_bank.engrams] == b_memories
