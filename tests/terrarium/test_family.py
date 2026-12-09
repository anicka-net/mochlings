"""Family runtime tests: eligibility, delayed birth, reset and persistence.

Scripted fixtures are explicitly scripted physical controllers, not trained
Mochlings; the real-controller tests construct genuine brains from the same
trained checkpoint (births never use an untrained fallback). CPU only.
"""
import copy
import json
import random
from types import SimpleNamespace

import pytest
import torch

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.perception.encoder import SensoryEncoder
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.genetics import (
    BASELINE_BASE_METABOLISM,
    BASELINE_FATIGUE_RECOVERY,
)
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population import CreatureActor, SharedWorldRuntime, create_founders
from mochi.terrarium.population_persistence import PopulationSaveManager

FOUNDER_COATS = (('#A5D8F3', '#6A85D6'), ('#9CDCB4', '#6AAB7B'), ('#FFDFD3', '#FF9AA2'))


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


@pytest.fixture(scope='module')
def checkpoint_path():
    from mochi.checkpoints import LATEST_CHECKPOINT_ID, resolve_checkpoint
    return resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, allow_download=False)


def scripted_family(count=2, *, checkpoint=None):
    world = TerrariumHabitat(seed=42)
    nest = world.nest_pos
    actors = []
    for i in range(count):
        state = world.primary_creature if i == 0 else CreatureState(
            position=Vec2D(nest.x + .2 * i, nest.y))
        brain = ScriptedTestBrain(Action(ActionVerb.EAT, 'red_berry'), i)
        appearance = MochlingAppearance(base_color=FOUNDER_COATS[i][0],
                                         accent_color=FOUNDER_COATS[i][1])
        cognition = CognitionState(brain, brain.memory_bank, appearance)
        actors.append(CreatureActor(f'mochi-{i + 1}', f'Actor {i + 1}', state, cognition))
    runtime = SharedWorldRuntime(world, actors)
    if checkpoint is not None:
        runtime.family.checkpoint_path = str(checkpoint)
    return runtime


def make_eligible(runtime):
    nest = runtime.habitat.nest_pos
    for actor in runtime.actors:
        actor.state.position = Vec2D(nest.x, nest.y)
        actor.state.body_state = BodyState(energy=.9, hunger=.2, fatigue=.1, curiosity=.5)


def full_snapshot(runtime):
    return (random.getstate(), torch.get_rng_state().tolist(),
            runtime.family.birth_rng.getstate(), runtime.family.pending,
            copy.deepcopy(runtime.family.events), runtime.family.birth_counter,
            runtime.family.cooldown_until_sim,
            [(a.id, a.state.position.x, a.state.position.y,
              a.state.body_state.to_dict(), a.life.age_seconds) for a in runtime.actors])


def test_request_pair_rejections_mutate_no_state_or_rng(checkpoint_path):
    population = scripted_family(checkpoint=checkpoint_path)
    nest = population.habitat.nest_pos
    primary = population.actors[0]

    def assert_rejected(pa, pb, expected):
        before = full_snapshot(population)
        result = population.request_pair(pa, pb)
        assert result['status'] == 'error', result
        assert expected in result['message'], result
        assert full_snapshot(population) == before

    assert_rejected('mochi-1', 'mochi-9', 'unknown parent')
    assert_rejected('mochi-9', 'mochi-1', 'unknown parent')
    assert_rejected('mochi-1', 'mochi-1', 'distinct')

    make_eligible(population)
    primary.state.body_state = BodyState(energy=.5, hunger=.2, fatigue=.1, curiosity=.5)
    assert_rejected('mochi-1', 'mochi-2', 'energy below 0.65')

    make_eligible(population)
    primary.state.body_state = BodyState(energy=.9, hunger=.2, fatigue=.7, curiosity=.5)
    assert_rejected('mochi-1', 'mochi-2', 'fatigue above 0.65')

    make_eligible(population)
    primary.state.body_state = BodyState(energy=.9, hunger=.7, fatigue=.1, curiosity=.5)
    assert_rejected('mochi-1', 'mochi-2', 'hunger above 0.6')

    make_eligible(population)
    primary.state.position = Vec2D(nest.x + 50, nest.y + 50)
    assert_rejected('mochi-1', 'mochi-2', 'not in the nest')

    # Both still inside the nest radius (1.8) but farther apart than 2.5.
    make_eligible(population)
    population.actors[0].state.position = Vec2D(nest.x - 1.3, nest.y)
    population.actors[1].state.position = Vec2D(nest.x + 1.3, nest.y)
    assert population.habitat.is_in_nest(population.actors[0].state)
    assert population.habitat.is_in_nest(population.actors[1].state)
    assert_rejected('mochi-1', 'mochi-2', 'separation')

    make_eligible(population)
    primary.life.age_seconds = 0.0  # juvenile
    assert_rejected('mochi-1', 'mochi-2', 'not an adult')
    primary.life.age_seconds = 60.0

    # A pending birth blocks a second request without touching anything.
    make_eligible(population)
    assert population.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    assert_rejected('mochi-1', 'mochi-2', 'already pending')

    # The family cap blocks pairs in a full population.
    full = scripted_family(count=3, checkpoint=checkpoint_path)
    full.set_max_creatures(3)
    make_eligible(full)
    before = full_snapshot(full)
    result = full.request_pair('mochi-1', 'mochi-2')
    assert result['status'] == 'error' and 'cap of 3' in result['message']
    assert full_snapshot(full) == before


def test_acceptance_schedules_stable_pending_and_pairing_event(checkpoint_path):
    population = scripted_family(checkpoint=checkpoint_path)
    make_eligible(population)
    result = population.request_pair('mochi-1', 'mochi-2')
    assert result == {'status': 'ok', 'message': 'birth scheduled', 'birth_id': 'birth-1'}
    view = population.family_view()
    assert view['cap'] == 6 and view['count'] == 2
    assert view['pending_birth']['id'] == 'birth-1'
    assert view['pending_birth']['parent_ids'] == ['mochi-1', 'mochi-2']
    assert view['pending_birth']['seconds_remaining'] == pytest.approx(8.0)
    assert view['events'][-1]['kind'] == 'pairing'
    assert view['events'][-1]['parent_ids'] == ['mochi-1', 'mochi-2']
    assert view['events'][-1]['child_id'] is None
    assert view['pairs'][0]['parent_ids'] == ['mochi-1', 'mochi-2']
    assert view['pairs'][0]['ready'] is False


def test_delayed_birth_fires_once_with_truly_empty_child_history(checkpoint_path):
    population = scripted_family(checkpoint=checkpoint_path)
    make_eligible(population)
    assert population.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    # Accepted births are never silently cancelled by parent behaviour.
    nest = population.habitat.nest_pos
    for actor in population.actors:
        actor.state.position = Vec2D(nest.x - 30, nest.y - 30)
    for _ in range(19):
        population.step()
        assert len(population.actors) == 2
    population.step()  # 20th boundary: exactly 8 simulated seconds
    assert len(population.actors) == 3
    child = next(a for a in population.actors if a.id == 'mochi-3')
    from mochi.terrarium.names import generated_name
    assert child.name == generated_name(42, 'mochi-3', (a.name for a in population.actors[:2]))
    parents = {a.id: a for a in population.actors if a.id != 'mochi-3'}
    # Own everything; share nothing with the parents.
    assert child.cognition.brain is not parents['mochi-1'].cognition.brain
    assert child.cognition.brain.context is not parents['mochi-1'].cognition.brain.context
    assert child.cognition.brain.action_selector.rng \
        is not parents['mochi-2'].cognition.brain.action_selector.rng
    assert child.cognition.memory_bank is not parents['mochi-1'].cognition.memory_bank
    assert child.state is not parents['mochi-1'].state
    assert child.state.physiology is not parents['mochi-1'].state.physiology
    # Empty history at birth: no cognition ran for the child yet.
    assert child.cognition.action_event_seq == 0
    assert len(child.cognition.memory_bank) == 0
    assert child.cognition.decision_history == []
    assert child.cognition.latest_written_engram_id is None
    assert child.cognition.last_caretaker_utterance is None
    assert child.cognition.last_mochi_utterance is None
    assert child.cognition.brain.context.token_ids == []
    assert getattr(child.cognition.brain, 'last_selection_telemetry', None) is None
    # Inherited life and phenotype.
    assert child.life.parent_ids == ('mochi-1', 'mochi-2')
    assert child.life.generation == 1
    assert child.life.stage == 'juvenile'
    assert child.life.age_seconds == pytest.approx(0.0)
    assert child.cognition.appearance.body_scale == pytest.approx(0.65)
    assert child.cognition.appearance.base_color in {'#A5D8F3', '#9CDCB4'}
    # Inherited deterministic pattern seed from both parents' seeds (42, 42).
    assert child.cognition.appearance.pattern_seed == (42 * 1000003 + 42) & 0x7FFFFFFF
    # Exactly one birth; the cooldown then blocks new pairs.
    for _ in range(6):
        population.step()
    births = [e for e in population.family.events if e['kind'] == 'birth']
    assert len(births) == 1 and births[0]['child_id'] == 'mochi-3'
    assert len(population.actors) == 3
    assert child.cognition.action_event_seq == 6
    assert child.cognition.decision_history  # its own genuine experience only
    blocked = population.request_pair('mochi-1', 'mochi-2')
    assert blocked['status'] == 'error' and 'cooldown' in blocked['message']
    view = population.family_view()
    pair = next(p for p in view['pairs'] if p['parent_ids'] == ['mochi-1', 'mochi-2'])
    assert any('cooldown' in r for r in pair['reasons'])
    # Lineage views expose the contract shape for founders and child.
    lineage = population.lineage_view('mochi-3')
    assert set(lineage) == {'parent_ids', 'generation', 'age_seconds',
                            'stage', 'traits', 'inheritance'}
    assert lineage['parent_ids'] == ['mochi-1', 'mochi-2']
    assert lineage['generation'] == 1 and lineage['stage'] == 'juvenile'
    assert set(lineage['traits']) == {'coat', 'pattern_type',
                                      'metabolic_rate', 'fatigue_recovery'}
    assert lineage['traits']['coat'] == child.cognition.appearance.base_color
    for locus, alleles in lineage['inheritance'].items():
        assert len(alleles['alleles']) == 2
        for allele in alleles['alleles']:
            assert allele['origin_parent_id'] in ('mochi-1', 'mochi-2')
            assert allele['origin_allele_index'] in (0, 1)
    founder_lineage = population.lineage_view(population.actors[0])
    assert founder_lineage['parent_ids'] == [] and founder_lineage['generation'] == 0
    with pytest.raises(ValueError):
        population.lineage_view('mochi-99')


def test_reset_family_drops_child_and_restores_founder_scenario(checkpoint_path):
    population = scripted_family(checkpoint=checkpoint_path)
    make_eligible(population)
    assert population.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    for _ in range(20):
        population.step()
    assert len(population.actors) == 3
    result = population.reset_family()
    assert result['founder_ids'] == ['mochi-1', 'mochi-2']
    assert [a.id for a in population.actors] == ['mochi-1', 'mochi-2']
    view = population.family_view()
    assert view['events'] == [] and view['pending_birth'] is None
    assert view['count'] == 2
    for actor in population.actors:
        assert actor.life.parent_ids == () and actor.life.generation == 0
        assert actor.life.age_seconds == 60.0
        assert actor.cognition.appearance.body_scale == 1.0
        assert actor.state.physiology.base_metabolism == BASELINE_BASE_METABOLISM
        assert actor.state.physiology.fatigue_recovery == BASELINE_FATIGUE_RECOVERY
    # After the session-level physical reset, a fresh pairing works again.
    make_eligible(population)
    assert population.request_pair('mochi-1', 'mochi-2') == {
        'status': 'ok', 'message': 'birth scheduled', 'birth_id': 'birth-1'}


def _save(runtime, path):
    return PopulationSaveManager.save_to_file(
        path, runtime, seed=42, simulation_time=runtime.habitat.sim_clock,
        is_paused=False, speed_multiplier=1.0, last_applied_player_seq=0)


def test_real_founder_scenario_carries_inherited_physiological_variation(checkpoint_path):
    population = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    primary, secondary = population.actors
    from mochi.terrarium.names import generated_name
    assert primary.name == generated_name(42, 'mochi-1')
    assert secondary.name == generated_name(42, 'mochi-2', [primary.name])
    # Neutral primary: exactly the PhysiologyEngine baseline.
    assert primary.state.physiology.base_metabolism == BASELINE_BASE_METABOLISM
    assert primary.state.physiology.fatigue_recovery == BASELINE_FATIGUE_RECOVERY
    assert primary.life.genome.expressed_factor('metabolic_rate') == 1.0
    # Narrow secondary alleles give real physiological variation.
    assert secondary.state.physiology.base_metabolism == pytest.approx(
        BASELINE_BASE_METABOLISM * 1.05)
    assert secondary.state.physiology.fatigue_recovery == pytest.approx(
        BASELINE_FATIGUE_RECOVERY * 1.05)
    assert secondary.life.genome.expressed_factor('metabolic_rate') == pytest.approx(1.05)
    # Founders keep their actual blue/mint coats as genome alleles.
    assert primary.cognition.appearance.base_color == '#A5D8F3'
    assert secondary.cognition.appearance.base_color == '#9CDCB4'
    assert population.family.checkpoint_path == str(checkpoint_path)
    assert population.family.founder_ids == ('mochi-1', 'mochi-2')
    # Single-founder parity: the legacy primary stays exactly at baseline.
    single = create_founders(seed=42, count=1, checkpoint_path=checkpoint_path)
    assert single.actors[0].state.physiology.base_metabolism == BASELINE_BASE_METABOLISM
    assert single.actors[0].life.generation == 0


def test_real_birth_save_load_continuation_without_duplicate(checkpoint_path, tmp_path):
    population = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    make_eligible(population)
    assert population.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    pending_path = _save(population, tmp_path / 'mid_pending.json')

    # Mid-pending restore: the stable identity survives and fires exactly once.
    mid = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    PopulationSaveManager.load_from_file(pending_path, mid, checkpoint_path=checkpoint_path)
    assert mid.family.pending is not None and mid.family.pending['id'] == 'birth-1'
    for _ in range(20):
        mid.step()
    assert len(mid.actors) == 3
    assert len([e for e in mid.family.events if e['kind'] == 'birth']) == 1

    # Continue the original runtime through the birth, then save post-birth.
    for _ in range(20):
        population.step()
    assert len(population.actors) == 3
    child = next(a for a in population.actors if a.id == 'mochi-3')
    assert child.cognition.action_event_seq == 0
    assert child.life.parent_ids == ('mochi-1', 'mochi-2')
    post_path = _save(population, tmp_path / 'post_birth.json')

    # Post-birth restore into a fresh TWO-actor runtime: a genuine third owner
    # is constructed from the same trained checkpoint; the birth never repeats.
    fresh = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    meta = PopulationSaveManager.load_from_file(post_path, fresh,
                                                checkpoint_path=checkpoint_path)
    assert meta['actor_count'] == 3
    restored_child = next(a for a in fresh.actors if a.id == 'mochi-3')
    assert restored_child.life.parent_ids == ('mochi-1', 'mochi-2')
    assert restored_child.life.generation == 1
    assert fresh.family.birth_counter == 1
    assert fresh.family.pending is None
    assert fresh.family.cooldown_until_sim == pytest.approx(
        population.family.cooldown_until_sim)
    for _ in range(5):
        fresh.step()
    assert len(fresh.actors) == 3
    assert fresh.family.birth_counter == 1
    assert len([e for e in fresh.family.events if e['kind'] == 'birth']) == 1
    assert restored_child.cognition.action_event_seq >= 1


def test_old_1_5_save_without_family_block_migrates_neutrally(checkpoint_path, tmp_path):
    population = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    make_eligible(population)
    assert population.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    pending_path = _save(population, tmp_path / 'pending.json')
    data = json.loads(pending_path.read_text())
    assert 'family' in data  # new saves carry the optional block
    del data['family']  # simulate an older family-less 1.5 save
    legacy_path = tmp_path / 'legacy_1_5.json'
    legacy_path.write_text(json.dumps(data))

    fresh = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    make_eligible(fresh)
    assert fresh.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    PopulationSaveManager.load_from_file(legacy_path, fresh, checkpoint_path=checkpoint_path)
    # The family-less save clears dynamic family state and adds neutral
    # metadata only; no fabricated child or history appears on stepping.
    assert fresh.family.pending is None
    assert fresh.family.events == []
    for actor in fresh.actors:
        assert actor.life.parent_ids == () and actor.life.generation == 0
        assert actor.life.age_seconds == 60.0
    # Saved body parameters are preserved untouched (the secondary keeps its
    # expressed 1.05 physiology; migration never overwrites a saved physique).
    assert fresh.actors[1].state.physiology.base_metabolism == pytest.approx(
        BASELINE_BASE_METABOLISM * 1.05)
    for _ in range(30):
        fresh.step()
    assert len(fresh.actors) == 2
    assert [e for e in fresh.family.events if e['kind'] == 'birth'] == []


def test_corrupt_family_save_rejects_atomically(checkpoint_path, tmp_path):
    population = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    make_eligible(population)
    assert population.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    pending_path = _save(population, tmp_path / 'mid_pending.json')
    for _ in range(20):
        population.step()
    assert len(population.actors) == 3
    post_path = _save(population, tmp_path / 'post_birth.json')
    data = json.loads(post_path.read_text())

    live = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    make_eligible(live)
    assert live.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'

    def live_snapshot():
        return (random.getstate(), torch.get_rng_state().tolist(),
                live.family.birth_rng.getstate(), live.family.pending['id'],
                copy.deepcopy(live.family.events), live.family.birth_counter,
                [(a.id, a.state.position.x, a.state.position.y,
                  a.state.body_state.to_dict()) for a in live.actors])

    # A stale pending due time is only detectable after the staged world
    # restore; the rejection must still leave the live snapshot and the
    # ambient Python/Torch RNG untouched.
    stale = json.loads(pending_path.read_text())
    stale['family']['pending']['due_at_sim'] = 0.0
    before = live_snapshot()
    with pytest.raises(ValueError):
        PopulationSaveManager.restore_population(
            stale, live, checkpoint_path=checkpoint_path)
    assert live_snapshot() == before

    def child_record(d):
        return d['family']['actor_records']['mochi-3']

    mutations = {
        'corrupt provenance parent': lambda d: child_record(d)['genome'][
            'metabolic_rate'][0].update(origin_parent_id='mochi-9'),
        'corrupt provenance value': lambda d: child_record(d)['genome'][
            'coat_base'][1].update(value='#000000'),
        'nan age': lambda d: child_record(d).update(age_seconds=float('nan')),
        'unknown parents': lambda d: child_record(d).update(
            parent_ids=['mochi-9', 'mochi-8']),
        'bad counter': lambda d: d['family'].update(birth_counter=-1),
        'physiology disagreement': lambda d: d['population']['actors'][-1][
            'physical']['physiology'].update(base_metabolism=0.5),
        'coat disagreement': lambda d: d['population']['actors'][-1][
            'cognition']['appearance'].update(base_color='#000000'),
    }
    for name, mutator in mutations.items():
        tampered = copy.deepcopy(data)
        mutator(tampered)
        before = live_snapshot()
        with pytest.raises(ValueError):
            PopulationSaveManager.restore_population(
                tampered, live, checkpoint_path=checkpoint_path)
        assert live_snapshot() == before, name
