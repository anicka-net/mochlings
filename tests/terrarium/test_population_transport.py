"""Population transport: actor envelopes, targeted commands, population saves.

Scripted fixtures are deterministic test controllers, not learned Mochlings;
the real-controller tests use the actual trained bridge checkpoint on CPU.
"""
import copy
import json
import random
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mochi.actions.schema import Action, ActionVerb
from mochi.checkpoints import LATEST_CHECKPOINT_ID, resolve_checkpoint
from mochi.core.geometry import Vec2D
from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.persistence import TerrariumSaveManager
from mochi.terrarium.population import CreatureActor, SharedWorldRuntime, create_founders
from mochi.terrarium.population_persistence import (
    POPULATION_SAVE_FORMAT_VERSION,
    PopulationSaveManager,
)
from mochi.terrarium.population_session import PopulationSession
from mochi.terrarium.protocol import (
    POPULATION_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
    CaretakerView,
    MochlingStateView,
    WorldState,
)

FIXTURE = Path(__file__).resolve().parents[2] / 'terrarium/fixtures/population_state.json'


class ScriptedContext:
    """Minimal rolling-context stand-in with the real token-count surface."""

    def __init__(self, max_tokens=512):
        self.token_ids = []
        self.max_tokens = max_tokens

    def __len__(self):
        return len(self.token_ids)


class RecordedTestBrain:
    """Scripted test controller exposing the serialization surface of a real brain."""

    def __init__(self, seed=0, action=None):
        self.action = action or Action(ActionVerb.WAIT)
        self.memory_bank = EngramMemoryBank(capacity=50)
        self.context = ScriptedContext()
        self.action_selector = SimpleNamespace(
            rng=random.Random(seed), contact_threshold=.25, reach_distance=1.,
            p_base=.05, w_curiosity=.5, w_hunger=.5, w_harmful=.5, p_max=.3)
        self.checkpoint_identity = {"checkpoint_id": "scripted-test-bridge", "sha256": "0" * 64}
        self.model_name = "scripted-ancestor"
        self.ancestor_revision = "main"
        self.memory_enabled = True
        self.memory_min_similarity = .6
        self.max_retrieved_memories = 4
        self.supported_verbs = [ActionVerb.LOOK, ActionVerb.APPROACH, ActionVerb.WAIT]
        self.last_selection_telemetry = None
        self.observations = []

    def decide(self, observation):
        self.observations.append(observation)
        self.action_selector.rng.random()
        return self.action

    def get_last_selection_telemetry(self):
        return {"selected_verb": self.action.verb.value,
                "selected_target_id": self.action.target_id,
                "raw_verb_probs": {"wait": 1.0}, "valid_verb_mask": {"wait": True},
                "post_mask_verb_probs": {"wait": 1.0}, "target_probabilities": [],
                "exploration_probability": 0.0, "exploration_fired": False}

    def get_last_memory_state(self):
        return {"engrams_retrieved": []}

    def get_ancestor_hash(self):
        return "scriptedhash"

    def trainable_parameter_count(self):
        return 123

    def reset(self, seed=0):
        self.context.token_ids = []
        self.action_selector.rng.seed(seed)
        self.last_selection_telemetry = None

    def attach_memory_bank(self, bank):
        self.memory_bank = bank


def scripted_runtime(seed=7, action=None):
    world = TerrariumHabitat(seed=seed)
    actors = []
    for i in range(2):
        brain = RecordedTestBrain(seed + i, action)
        state = world.primary_creature if i == 0 else CreatureState(
            position=Vec2D(world.creature_pos.x + 2 * i, world.creature_pos.y))
        cognition = CognitionState(brain, brain.memory_bank,
                                   MochlingAppearance(pattern_seed=seed + i))
        actors.append(CreatureActor(f'mochi-{i + 1}', f'Mochling {i + 1}', state, cognition))
    return SharedWorldRuntime(world, actors)


def scripted_session(seed=7, action=None):
    return PopulationSession(scripted_runtime(seed, action), seed=seed)


# --- Runtime scheduling ------------------------------------------------------

def test_every_step_call_decides_exactly_once():
    population = scripted_runtime()
    for expected_tick in range(1, 28):
        audits = population.step()
        assert audits is not None and set(audits) == {'mochi-1', 'mochi-2'}
        assert population.habitat.tick == expected_tick
        assert population.habitat.sim_clock == pytest.approx(.4 * expected_tick)
    for actor in population.actors:
        assert actor.cognition.action_event_seq == 27


def test_near_boundary_offset_advances_without_hanging():
    population = scripted_runtime()
    for actor in population.actors:
        actor.cognition.time_since_last_cognition = population.interval - 1e-14
    # Guard: must run cognition exactly once, normalize the shared offset and
    # continue integrating — not loop on zero-length steps.
    population.advance_physics(.05)
    assert population.habitat.tick == 1
    assert population.actors[0].cognition.time_since_last_cognition == pytest.approx(.05)


def test_partial_frame_physics_and_once_only_clock():
    session = scripted_session()
    # Four wall frames of 0.1s: physics advances smoothly; cognition fires
    # exactly once at the 0.4s boundary; clock/tick advance once.
    for _ in range(3):
        session.step_physics(.1)
    assert session.habitat.tick == 0
    state = session.step_physics(.1)
    assert session.habitat.tick == 1
    assert session.habitat.sim_clock == pytest.approx(.4)
    assert state.sim_time == pytest.approx(.4)
    for actor in session.runtime.actors:
        assert actor.cognition.action_event_seq == 1
        assert actor.cognition.time_since_last_cognition == pytest.approx(0, abs=1e-9)


# --- Snapshots and envelopes ---------------------------------------------------

def test_population_envelopes_and_snapshot_isolation():
    session = scripted_session()
    session.step()
    state = session.get_world_state()
    assert state.protocol_version == POPULATION_PROTOCOL_VERSION == '1.5'
    assert [m.id for m in state.mochlings] == ['mochi-1', 'mochi-2']
    assert [m.name for m in state.mochlings] == ['Mochling 1', 'Mochling 2']
    # Top-level fields remain the PRIMARY compatibility views.
    assert state.mochling is state.mochlings[0].state
    assert state.debug_telemetry is state.mochlings[0].debug_telemetry
    assert state.recent_engrams is state.mochlings[0].recent_engrams
    assert state.learning_plane is state.mochlings[0].learning_plane
    envelope = state.mochlings[1].to_dict()
    assert set(envelope) == {'id', 'name', 'state', 'debug_telemetry',
                             'recent_engrams', 'learning_plane', 'lineage', 'control_lab'}
    fixture = json.loads(FIXTURE.read_text())
    assert fixture['protocol_version'] == '1.5'
    assert set(fixture['mochlings'][0]) | {'lineage', 'control_lab'} == set(envelope)
    assert set(fixture['mochlings'][0]['state']) | {
        'is_resting', 'rest_ticks', 'is_exhausted', 'exhausted_ticks',
        'recovered_from_exhaustion', 'execution_source', 'executed_action',
        'memory_enabled', 'decision_tick',
    } == set(envelope['state'])
    assert envelope['state']['recovered_from_exhaustion'] is False
    assert envelope['state']['is_resting'] is False
    assert envelope['state']['rest_ticks'] == 0
    assert envelope['state']['is_exhausted'] is False
    assert envelope['state']['exhausted_ticks'] == 0
    assert envelope['state']['execution_source'] == 'controller'
    # Returned snapshots are deep copies: consumer mutation cannot corrupt
    # the live model inputs or recorded telemetry.
    state.mochlings[0].state.body['energy'] = -99.
    state.mochlings[1].learning_plane.decision_history.append({'injected': True})
    state.mochlings[1].debug_telemetry.raw_verb_probs['wait'] = -1.
    state.mochlings[1].state.retrieved_memories.append({'id': 'fake'})
    fresh = session.get_world_state()
    assert fresh.mochlings[0].state.body['energy'] == pytest.approx(
        session.runtime.actors[0].state.body_state.energy)
    assert fresh.mochlings[1].learning_plane.decision_history == \
        session.runtime.actors[1].cognition.decision_history
    assert fresh.mochlings[1].debug_telemetry.raw_verb_probs['wait'] == 1.0
    assert fresh.mochlings[1].state.retrieved_memories == []


def test_legacy_world_state_omits_mochlings_key():
    mochling = MochlingStateView(
        position={'x': 0., 'y': 0.}, heading=0., action={'verb': 'wait', 'target_id': None},
        action_status='success', body={}, working_state={}, appearance={})
    view = WorldState(tick=0, sim_time=0., is_paused=False, speed_multiplier=1.,
                      bounds={'width': 16., 'height': 12.},
                      nest={'x': 2.5, 'y': 2.5, 'radius': 1.8},
                      entities=[], mochling=mochling, player=CaretakerView())
    assert view.protocol_version == PROTOCOL_VERSION == '1.4'
    assert 'mochlings' not in view.to_dict()
    view.protocol_version = POPULATION_PROTOCOL_VERSION
    assert 'mochlings' in view.to_dict()


def test_server_surface_is_complete():
    # TerrariumServer is duck-typed; the adapter must provide every hook it uses.
    session = scripted_session()
    for attribute in ('step_physics', 'step', 'get_world_state', 'dispatch_command',
                      'clear_caretaker_interactions', 'is_paused', 'speed_multiplier',
                      'habitat', 'last_applied_player_seq', '_last_say_ack'):
        assert hasattr(session, attribute), attribute


def test_reset_restores_founder_state_for_every_actor():
    session = scripted_session()
    session.step()
    session.reset_world(seed=9)
    assert session.habitat.tick == 0 and session.habitat.sim_clock == 0.
    assert session.simulation_time == 0.
    assert session.timeline_epoch == 2
    for actor in session.runtime.actors:
        assert len(actor.cognition.memory_bank) == 0
        assert actor.cognition.action_event_seq == 0
        assert actor.cognition.decision_history == []
    assert session.runtime.actors[1].state.position == Vec2D(
        session.habitat.creature_pos.x + 2, session.habitat.creature_pos.y)


# --- Targeted command rejection (scripted controllers) ------------------------

def test_unknown_or_wrong_type_actor_target_rejected_without_mutation():
    session = scripted_session()
    contexts = [list(a.cognition.brain.context.token_ids) for a in session.runtime.actors]
    rngs = [a.cognition.brain.action_selector.rng.getstate() for a in session.runtime.actors]
    for payload in ({'command': 'say', 'text': 'Hi', 'mochling_id': 7, 'player_seq': 5},
                    {'command': 'touch_mochling', 'is_touching': True,
                     'mochling_id': ['mochi-2'], 'player_seq': 6},
                    {'command': 'spawn_object', 'mochling_id': 'mochi-1', 'kind': 'food',
                     'shape': 'circle', 'color': 'red', 'x': 5, 'y': 5}):
        before_seq = session.last_applied_player_seq
        with pytest.raises(ValueError):
            session.dispatch_command(payload)
        assert session.last_applied_player_seq == before_seq
    # A well-formed but unknown string target is rejected as an explicit
    # error ack for both say and touch — again without consuming a sequence
    # number or touching actor state (no silent primary fallback).
    err = session.dispatch_command({'command': 'say', 'text': 'Hi',
                                    'mochling_id': 'mochi-9', 'player_seq': 9})
    assert err['status'] == 'error' and 'mochi-9' in err['message']
    err = session.dispatch_command({'command': 'touch_mochling', 'is_touching': True,
                                     'mochling_id': 'mochi-9', 'player_seq': 10})
    assert err['status'] == 'error' and 'mochi-9' in err['message']
    assert session.last_applied_player_seq == 0
    assert [list(a.cognition.brain.context.token_ids) for a in session.runtime.actors] == contexts
    assert [a.cognition.brain.action_selector.rng.getstate()
            for a in session.runtime.actors] == rngs


# --- Population persistence (scripted controllers) ----------------------------

def _save(session):
    return PopulationSaveManager.save_to_dict(
        session.runtime, seed=session.seed, simulation_time=session.simulation_time,
        is_paused=session.is_paused, speed_multiplier=session.speed_multiplier,
        last_applied_player_seq=session.last_applied_player_seq)


def test_partial_frame_save_and_exact_continuation():
    first = scripted_session()
    first.step_physics(.1)
    assert first.habitat.tick == 0
    assert first.runtime.actors[0].cognition.time_since_last_cognition == pytest.approx(.1)
    bundle = _save(first)
    assert bundle['format_version'] == POPULATION_SAVE_FORMAT_VERSION == '1.5'
    assert bundle['population']['primary']['id'] == 'mochi-1'
    assert len(bundle['population']['actors']) == 1
    assert bundle['time_since_last_cognition'] == pytest.approx(.1)
    assert bundle['population']['actors'][0]['cognition'][
        'time_since_last_cognition'] == pytest.approx(.1)

    second = scripted_session()
    meta = PopulationSaveManager.restore_population(bundle, second.runtime)
    assert meta['population_format'] == '1.5' and meta['actor_count'] == 2
    assert [a.id for a in second.runtime.actors] == ['mochi-1', 'mochi-2']
    for a, b in zip(first.runtime.actors, second.runtime.actors):
        assert b.cognition.time_since_last_cognition == pytest.approx(.1)
        assert b.state.position == a.state.position
        assert b.cognition.brain.action_selector.rng.getstate() == \
            a.cognition.brain.action_selector.rng.getstate()
        assert b.cognition.brain.context.token_ids == a.cognition.brain.context.token_ids

    # Deterministic continuation across the save boundary: same microsteps,
    # same shared clock and identical actor futures.
    first.step_physics(.3)
    second.step_physics(.3)
    assert first.habitat.tick == second.habitat.tick == 1
    assert first.habitat.sim_clock == pytest.approx(second.habitat.sim_clock)
    assert first.habitat.rng.getstate() == second.habitat.rng.getstate()
    for a, b in zip(first.runtime.actors, second.runtime.actors):
        assert b.state.position == a.state.position
        assert b.state.body_state == a.state.body_state
        assert b.cognition.brain.action_selector.rng.getstate() == \
            a.cognition.brain.action_selector.rng.getstate()


def test_corrupt_second_actor_restore_is_atomic():
    session = scripted_session()
    session.step()
    session.step_physics(.15)  # partial frame with a mid-step offset
    bundle = _save(session)
    live = {
        'tick': session.habitat.tick,
        'positions': [Vec2D(a.state.position.x, a.state.position.y)
                      for a in session.runtime.actors],
        'memories': [len(a.cognition.memory_bank) for a in session.runtime.actors],
        'contexts': [list(a.cognition.brain.context.token_ids) for a in session.runtime.actors],
        'selectors': [a.cognition.brain.action_selector.rng.getstate()
                      for a in session.runtime.actors],
        'offsets': [a.cognition.time_since_last_cognition for a in session.runtime.actors],
        'python': random.getstate(), 'torch': torch.get_rng_state().clone(),
        'habitat_rng': session.habitat.rng.getstate(),
    }
    corrupt = copy.deepcopy(bundle)
    corrupt['population']['actors'][0]['physical']['position'] = {'x': 'corrupt', 'y': 0}
    with pytest.raises(ValueError):
        PopulationSaveManager.restore_population(corrupt, session.runtime)
    mismatched = copy.deepcopy(bundle)
    (mismatched['population']['actors'][0]['cognition']['brain']
     ['checkpoint_identity']['sha256']) = 'f' * 64
    with pytest.raises(ValueError, match='mismatch'):
        PopulationSaveManager.restore_population(mismatched, session.runtime)
    bad_offset = copy.deepcopy(bundle)
    bad_offset['population']['actors'][0]['cognition']['time_since_last_cognition'] = .5
    with pytest.raises(ValueError, match='offset'):
        PopulationSaveManager.restore_population(bad_offset, session.runtime)
    # Nothing live moved: world, actors, RNG streams and the ambient stream.
    assert session.habitat.tick == live['tick']
    assert [a.state.position for a in session.runtime.actors] == live['positions']
    assert [len(a.cognition.memory_bank) for a in session.runtime.actors] == live['memories']
    assert [list(a.cognition.brain.context.token_ids)
            for a in session.runtime.actors] == live['contexts']
    assert [a.cognition.brain.action_selector.rng.getstate()
            for a in session.runtime.actors] == live['selectors']
    assert [a.cognition.time_since_last_cognition
            for a in session.runtime.actors] == live['offsets']
    assert session.habitat.rng.getstate() == live['habitat_rng']
    assert random.getstate() == live['python']
    assert torch.equal(torch.get_rng_state(), live['torch'])


# --- Real controllers: founders with the trained bridge checkpoint ------------

@pytest.fixture(scope='module')
def real_session(tmp_path_factory):
    resolved = resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, allow_download=False)
    assert resolved.exists()
    session = PopulationSession(checkpoint_path=resolved, seed=42, count=2)
    assert [a.id for a in session.actors] == ['mochi-1', 'mochi-2']
    for actor in session.actors:
        assert actor.cognition.brain.device.type == 'cpu'
    return session


def test_real_two_actors_share_one_world_and_advance_once(real_session):
    clock_before = real_session.habitat.sim_clock
    seqs = [a.cognition.action_event_seq for a in real_session.runtime.actors]
    state = real_session.step()
    assert real_session.habitat.tick == 1
    assert real_session.habitat.sim_clock == pytest.approx(clock_before + .4)
    assert state.sim_time == pytest.approx(.4)
    for i, actor in enumerate(real_session.runtime.actors):
        assert actor.cognition.action_event_seq == seqs[i] + 1
    assert state.protocol_version == '1.5'
    assert [m.id for m in state.mochlings] == ['mochi-1', 'mochi-2']
    envelope = state.mochlings[1].to_dict()
    assert set(envelope) == {'id', 'name', 'state', 'debug_telemetry',
                             'recent_engrams', 'learning_plane', 'lineage', 'control_lab'}
    fixture = json.loads(FIXTURE.read_text())
    assert set(fixture['mochlings'][0]['state']) | {
        'is_resting', 'rest_ticks', 'is_exhausted', 'exhausted_ticks',
        'recovered_from_exhaustion', 'execution_source', 'executed_action',
        'memory_enabled', 'decision_tick',
    } == set(envelope['state'])
    assert envelope['state']['recovered_from_exhaustion'] is False
    assert envelope['state']['is_resting'] is False
    assert envelope['state']['rest_ticks'] == 0
    assert envelope['state']['is_exhausted'] is False
    assert envelope['state']['exhausted_ticks'] == 0
    assert envelope['state']['execution_source'] == 'controller'
    # Top-level compatibility view tracks the primary actor.
    assert state.mochling.position == state.mochlings[0].state.position
    # The two controllers are genuinely independent owners.
    a, b = real_session.runtime.actors
    assert a.cognition.brain is not b.cognition.brain
    assert a.cognition.memory_bank is not b.cognition.memory_bank


def test_targeted_say_isolation_with_real_brains(real_session):
    a1, a2 = real_session.runtime.actors
    len1 = len(a1.cognition.brain.context.token_ids)
    len2 = len(a2.cognition.brain.context.token_ids)
    ack = real_session.dispatch_command(
        {'command': 'say', 'text': 'Hello little one', 'mochling_id': 'mochi-2', 'player_seq': 1})
    assert ack['status'] == 'ok' and ack['mochling_id'] == 'mochi-2'
    assert isinstance(ack['mochi_response'], str) and ack['mochi_response']
    assert len(a2.cognition.brain.context.token_ids) > len2
    assert a2.cognition.last_caretaker_utterance == 'Hello little one'
    assert a2.cognition.last_mochi_utterance == ack['mochi_response']
    # The primary's context and dialogue state are untouched.
    assert len(a1.cognition.brain.context.token_ids) == len1
    assert a1.cognition.last_caretaker_utterance is None
    assert a1.cognition.last_mochi_utterance is None
    # Sequenced replay returns the cached ack without another inference.
    context_after = list(a2.cognition.brain.context.token_ids)
    replay = real_session.dispatch_command(
        {'command': 'say', 'text': 'Hello little one', 'mochling_id': 'mochi-2', 'player_seq': 1})
    assert replay == ack
    assert a2.cognition.brain.context.token_ids == context_after
    # Explicit unknown target: error, no sequence consumption, no mutation.
    err = real_session.dispatch_command(
        {'command': 'say', 'text': 'Hi', 'mochling_id': 'mochi-9', 'player_seq': 2})
    assert err['status'] == 'error'
    assert real_session.last_applied_player_seq == 1
    assert len(a1.cognition.brain.context.token_ids) == len1


def test_targeted_touch_isolation_with_real_actors(real_session):
    a1, a2 = real_session.runtime.actors
    real_session.habitat.move_hand(a2.state.position.x, a2.state.position.y)
    ack = real_session.dispatch_command(
        {'command': 'touch_mochling', 'is_touching': True,
         'mochling_id': 'mochi-2', 'player_seq': 10})
    assert ack['status'] == 'ok' and ack['mochling_id'] == 'mochi-2'
    assert real_session.habitat.touch_target_creature is a2.state
    obs_target = real_session.habitat.get_observation(creature=a2.state)
    obs_other = real_session.habitat.get_observation(creature=a1.state)
    assert obs_target.caretaker.touch_contact == 1.0
    assert obs_other.caretaker.touch_contact == 0.0
    # Shared pointing stays truthful for both actors.
    real_session.dispatch_command({'command': 'point_at', 'entity_id': 'nest',
                                   'player_seq': 11})
    for creature in (a1.state, a2.state):
        obs = real_session.habitat.get_observation(creature=creature)
        assert obs.caretaker.pointed_entity_id == 'nest'
    # Default omitted target is the PRIMARY — never both nearby bodies.
    real_session.dispatch_command({'command': 'release_touch', 'player_seq': 12})
    assert real_session.habitat.touch_target_creature is None
    rejected = real_session.dispatch_command({'command': 'touch_mochling', 'is_touching': True,
                                              'player_seq': 13})
    assert rejected['status'] == 'error'
    assert real_session.last_applied_player_seq == 12
    real_session.habitat.move_hand(a1.state.position.x, a1.state.position.y)
    real_session.dispatch_command({'command': 'touch_mochling', 'is_touching': True,
                                   'player_seq': 13})
    assert real_session.habitat.touch_target_creature is a1.state
    assert real_session.habitat.get_observation(
        creature=a2.state).caretaker.touch_contact == 0.0
    err = real_session.dispatch_command(
        {'command': 'touch_mochling', 'is_touching': True,
         'mochling_id': 'mochi-9', 'player_seq': 14})
    assert err['status'] == 'error'
    assert real_session.last_applied_player_seq == 13
    real_session.dispatch_command({'command': 'release_touch', 'player_seq': 15})
    assert real_session.habitat.is_caretaker_touching is False


def test_legacy_load_yields_one_primary_then_population_reload_restores_count(
        real_session, tmp_path):
    session = real_session
    session.step()
    pop_path = tmp_path / 'population-1.5.json'
    ack = session.dispatch_command({'command': 'save_world', 'filepath': str(pop_path),
                                    'player_seq': 20})
    assert ack['status'] == 'ok'
    saved = json.loads(pop_path.read_text())
    assert saved['format_version'] == '1.5'
    assert len(saved['population']['actors']) == 1

    # Step once more, then snapshot a legacy 1.4 single-creature save of the
    # shared world + primary only (the canonical single-session format).
    session.step()
    primary = session.runtime.actors[0]
    legacy_bundle = TerrariumSaveManager.save_to_dict(
        habitat=session.habitat, memory_bank=primary.cognition.memory_bank,
        appearance=primary.cognition.appearance,
        checkpoint_id=str(primary.cognition.brain.checkpoint_identity['checkpoint_id']),
        seed=session.seed, brain=primary.cognition.brain,
        simulation_time=session.simulation_time, is_paused=session.is_paused,
        speed_multiplier=session.speed_multiplier,
        time_since_last_cognition=primary.cognition.time_since_last_cognition,
        last_caretaker_utterance=primary.cognition.last_caretaker_utterance,
        last_mochi_utterance=primary.cognition.last_mochi_utterance,
        last_mochi_utterance_seq=primary.cognition.last_mochi_utterance_seq,
        action_event_seq=primary.cognition.action_event_seq,
        last_applied_player_seq=session.last_applied_player_seq,
        sleep_consolidation_count=primary.cognition.sleep_consolidation_count)
    assert legacy_bundle['format_version'] == '1.4'
    legacy_path = tmp_path / 'legacy-1.4.json'
    legacy_path.write_text(json.dumps(legacy_bundle))

    ack = session.dispatch_command({'command': 'load_world', 'filepath': str(legacy_path),
                                    'player_seq': 21})
    assert ack['status'] == 'ok'
    # ONE real primary, no invented second actor, primary rebound to the
    # restored creature object.
    assert len(session.runtime.actors) == 1
    assert session.runtime.actors[0].id == 'mochi-1'
    assert session.runtime.actors[0].state is session.habitat.primary_creature
    assert session.runtime.actors[0].cognition.decision_history == []
    assert session.habitat.tick == legacy_bundle['tick']
    single = session.get_world_state()
    assert [m.id for m in single.mochlings] == ['mochi-1']

    # Reloading the population save restores IDs and count exactly; the
    # missing mochi-2 owner is freshly constructed from the same checkpoint.
    ack = session.dispatch_command({'command': 'load_world', 'filepath': str(pop_path),
                                    'player_seq': 22})
    assert ack['status'] == 'ok'
    assert [a.id for a in session.runtime.actors] == ['mochi-1', 'mochi-2']
    assert ack['tick'] == saved['tick']
    primary, restored = session.runtime.actors
    assert restored.cognition.brain is not primary.cognition.brain
    assert restored.cognition.memory_bank is not primary.cognition.memory_bank
    record = saved['population']['actors'][0]
    assert restored.state.position == Vec2D(record['physical']['position']['x'],
                                            record['physical']['position']['y'])
    assert len(restored.cognition.memory_bank) == len(record['cognition']['memory_bank']['engrams'])
    assert restored.cognition.brain.context.token_ids == \
        record['cognition']['brain']['context_tokens']
    saved_selector = record['cognition']['brain']['selector_rng']
    assert restored.cognition.brain.action_selector.rng.getstate() == \
        (saved_selector[0], tuple(saved_selector[1]), saved_selector[2])
    assert restored.cognition.time_since_last_cognition == pytest.approx(
        saved['time_since_last_cognition'])
    assert restored.cognition.action_event_seq == record['cognition']['action_event_seq']
    # The restored population continues stepping in the shared world.
    tick = session.habitat.tick
    session.step()
    assert session.habitat.tick == tick + 1
    assert all(a.cognition.brain.device.type == 'cpu' for a in session.runtime.actors)


@pytest.mark.parametrize('path,value', [
    (('population', 'primary_cognition', 'decision_history'), 'invalid'),
    (('population', 'primary_cognition', 'last_decision_latency_ms'), 'nan'),
    (('population', 'actors', 0, 'cognition', 'last_mochi_utterance_seq'), 'invalid'),
    (('population', 'actors', 0, 'cognition', 'appearance', 'body_scale'), 'invalid'),
])
def test_invalid_cognition_metadata_never_commits_world(path, value):
    session = scripted_session()
    session.step()
    before = _save(session)
    corrupt = copy.deepcopy(before)
    corrupt['tick'] += 20
    target = corrupt
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises((ValueError, TypeError)):
        PopulationSaveManager.restore_population(corrupt, session.runtime)
    after = _save(session)
    before.pop('timestamp')
    after.pop('timestamp')
    assert after == before


def test_real_partial_frame_save_preserves_inspection_and_future(tmp_path):
    source = PopulationSession(seed=137, count=2)
    for _ in range(8):
        source.step()
    source.dispatch_command({'command': 'say', 'text': 'How are you?',
                             'mochling_id': 'mochi-2', 'player_seq': 1})
    source.step_physics(.137)
    path = tmp_path / 'population.json'
    source.dispatch_command({'command': 'save_world', 'filepath': str(path)})
    restored = PopulationSession(seed=999, count=2)
    restored.dispatch_command({'command': 'load_world', 'filepath': str(path)})
    for original, loaded in zip(source.actors, restored.actors):
        assert loaded.cognition.brain.get_last_memory_state() == original.cognition.brain.get_last_memory_state()
        assert loaded.cognition.decision_history == original.cognition.decision_history
        assert loaded.cognition.brain.context.token_ids == original.cognition.brain.context.token_ids
    for _ in range(6):
        source.step()
        restored.step()
    expected, actual = _save(source), _save(restored)
    for bundle in (expected, actual):
        bundle.pop('timestamp')
        bundle['population']['primary_cognition'].pop('last_decision_latency_ms')
        for actor in bundle['population']['actors']:
            actor['cognition'].pop('last_decision_latency_ms')
    assert actual == expected


def test_default_target_say_replay_uses_resolved_actor_identity(real_session):
    session = real_session
    command = {'command': 'say', 'text': 'Hello there', 'player_seq': 100}
    first = session.dispatch_command(command)
    contexts = [list(a.cognition.brain.context.token_ids) for a in session.actors]
    assert session.dispatch_command(command) == first
    assert session.dispatch_command(dict(command, mochling_id='mochi-1')) == first
    assert session.dispatch_command(dict(command, mochling_id='mochi-2'))['status'] == 'stale'
    assert [a.cognition.brain.context.token_ids for a in session.actors] == contexts


def test_population_tcp_session_end_to_end():
    """The normal single TerrariumServer drives the shared-world population."""
    real_session = PopulationSession(seed=73, count=2)
    from mochi.terrarium.server import TerrariumServer

    real_session.set_paused(True)
    server = TerrariumServer(session=real_session, host='127.0.0.1',
                             port=0, base_tick_rate=2.5)
    server.start()
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    buffer = ''

    def read_line():
        nonlocal buffer
        while '\n' not in buffer:
            chunk = client.recv(4096).decode('utf-8')
            assert chunk, 'connection closed by server'
            buffer += chunk
        line, buffer = buffer.split('\n', 1)
        return json.loads(line)

    try:
        client.connect(('127.0.0.1', server.port))
        client.settimeout(5.)
        initial = read_line()
        assert initial['protocol_version'] == '1.5'
        assert [m['id'] for m in initial['mochlings']] == ['mochi-1', 'mochi-2']
        assert initial['mochling']['position'] == initial['mochlings'][0]['state']['position']
        assert initial['is_paused'] is True

        # Targeted say over TCP: the ack and the structural broadcast arrive
        # in either order; collect both.
        client.sendall(b'{"command": "say", "text": "Hi friend", '
                       b'"mochling_id": "mochi-2", "player_seq": 30}\n')
        ack = broadcast = None
        for _ in range(4):
            line = read_line()
            if line.get('type') == 'player_ack':
                ack = line
            elif line.get('type') == 'world_state':
                broadcast = line
            if ack is not None and broadcast is not None:
                break
        assert ack is not None and broadcast is not None
        assert ack['status'] == 'ok' and ack['mochling_id'] == 'mochi-2'
        assert ack['player_seq'] == 30 and ack['mochi_response']
        assert [m['id'] for m in broadcast['mochlings']] == ['mochi-1', 'mochi-2']
        assert broadcast['mochlings'][1]['state']['last_utterance']
        assert broadcast['mochlings'][0]['state']['last_utterance'] is None

        # Unknown actor target over TCP: explicit error ack, nothing mutated.
        client.sendall(b'{"command": "touch_mochling", "is_touching": true, '
                       b'"mochling_id": "mochi-9", "player_seq": 31}\n')
        err = read_line()
        while err.get('type') == 'world_state':
            err = read_line()
        assert err['status'] == 'error' and 'mochi-9' in err['message']

        # Resume drives the shared world once for both actors.
        client.sendall(b'{"command": "resume", "player_seq": 32}\n')
        resumed = None
        for _ in range(4):
            line = read_line()
            if line.get('type') == 'world_state' and line['is_paused'] is False:
                resumed = line
                break
        assert resumed is not None
        client.sendall(b'{"command": "pause", "player_seq": 33}\n')
        paused = None
        for _ in range(4):
            line = read_line()
            if line.get('type') == 'player_ack' and line.get('player_seq') == 33:
                paused = line
                break
        assert paused is not None and paused['is_paused'] is True
    finally:
        client.close()
        server.stop()


def test_rename_targets_metadata_only_and_survives_reload():
    session = scripted_session()
    before = _save(session)
    cmd = {'command': 'rename_mochling', 'mochling_id': 'mochi-2',
           'name': 'Žůla-ri', 'player_seq': 1}
    assert session.dispatch_command(cmd)['status'] == 'ok'
    assert [a.name for a in session.actors] == ['Mochling 1', 'Žůla-ri']
    after = _save(session)
    # Only the display name and command receipt change.
    before['population']['actors'][0]['name'] = 'Žůla-ri'
    for bundle in (before, after):
        bundle.pop('timestamp')
        bundle['last_applied_player_seq'] = 1
    assert before == after
    assert session.dispatch_command({**cmd, 'name': 'Stale'})['status'] == 'stale'
    assert session.dispatch_command({**cmd, 'mochling_id': 'absent', 'player_seq': 2})['status'] == 'error'
    assert session.last_applied_player_seq == 1
    restored = scripted_session()
    PopulationSaveManager.restore_population(after, restored.runtime)
    assert restored.get_world_state().mochlings[1].name == 'Žůla-ri'
