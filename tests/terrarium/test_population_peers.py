"""Peer perception and safe peer targeting in one shared world.

All scripted controllers in this module are explicit test fixtures, not
learned social behaviour; the real-controller continuation check uses the
actual trained bridge checkpoint on CPU.
"""
import math
import random
from types import SimpleNamespace

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.entities import ColorType, EntityType, create_food
from mochi.core.geometry import Vec2D
from mochi.memory.bank import EngramMemoryBank
from mochi.perception.encoder import SensoryEncoder
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population import (
    CreatureActor,
    SharedWorldRuntime,
    coarse_color_category,
    create_founders,
    peer_entity_view,
)
from mochi.terrarium.population_persistence import PopulationSaveManager
from mochi.terrarium.population_session import PopulationSession


class ScriptedContext:
    """Minimal rolling-context stand-in with the token-count and append surface."""

    def __init__(self, max_tokens=512):
        self.token_ids = []
        self.max_tokens = max_tokens

    def __len__(self):
        return len(self.token_ids)

    def append_text(self, text, tokenizer):
        self.token_ids.append(len(text))


class ScriptedPeerBrain:
    """Explicitly scripted physical test controller, not a trained Mochling.

    Exposes the serialization surface a real brain carries so scripted
    save/restore fixtures work through the canonical persistence path.
    """

    def __init__(self, action, seed):
        self.action = action
        self.memory_bank = EngramMemoryBank()
        self.context = ScriptedContext()
        self.action_selector = SimpleNamespace(
            rng=random.Random(seed), contact_threshold=.25, reach_distance=1.,
            p_base=.05, w_curiosity=.5, w_hunger=.5, w_harmful=.5, p_max=.3)
        self.checkpoint_identity = {"checkpoint_id": "scripted-peer-fixture",
                                    "sha256": "0" * 64}
        self.model_name = "scripted-ancestor"
        self.ancestor_revision = "main"
        self.memory_enabled = True
        self.memory_min_similarity = .6
        self.max_retrieved_memories = 4
        self.supported_verbs = [ActionVerb.LOOK, ActionVerb.APPROACH, ActionVerb.RETREAT,
                                ActionVerb.EAT, ActionVerb.PUSH, ActionVerb.WAIT]
        self.observations = []

    def decide(self, observation):
        self.observations.append(observation)
        self.action_selector.rng.random()
        return self.action

    def get_last_selection_telemetry(self):
        return {}

    def get_last_memory_state(self):
        return {'engrams_retrieved': []}

    def get_ancestor_hash(self):
        return 'scriptedhash'


class ScriptedSpeechBrain(ScriptedPeerBrain):
    """Speech-surface stub recording the observation its grounded reply used."""

    tokenizer = None

    def generate_grounded_speech(self, observation, **kwargs):
        self.observations.append(observation)
        return 'hello'

    def get_action_probabilities(self, observation):
        raise RuntimeError('scripted fixture has no neural probabilities')


def peer_population(actions=(Action(ActionVerb.WAIT), Action(ActionVerb.WAIT)),
                    positions=(Vec2D(3.5, 3.5), Vec2D(6.5, 3.5)),
                    base_colors=('#FFDFD3', '#FFDFD3'),
                    ids=('mochi-1', 'mochi-2'), seed=42, profile='flat_debug'):
    world = TerrariumHabitat(seed=seed, profile=profile)
    actors = []
    for i, (action, pos, color, aid) in enumerate(zip(actions, positions, base_colors, ids)):
        state = world.primary_creature if i == 0 else CreatureState(position=Vec2D(pos.x, pos.y))
        state.position = Vec2D(pos.x, pos.y)
        brain = ScriptedPeerBrain(action, seed + i)
        cognition = CognitionState(
            brain, brain.memory_bank,
            MochlingAppearance(base_color=color, pattern_seed=seed + i))
        actors.append(CreatureActor(aid, f'Actor {i + 1}', state, cognition))
    return SharedWorldRuntime(world, actors)


def encoded(observation):
    """Plain-python view of the frozen encoder output (neural input surface)."""
    batch = SensoryEncoder().encode([observation])
    return {
        'shapes': batch.shape_ids.tolist(),
        'colors': batch.color_ids.tolist(),
        'spatial': batch.spatial_features.tolist(),
        'mask': batch.entity_mask.tolist(),
        'body': batch.body_vector.tolist(),
        'working': batch.working_vector.tolist(),
        'caretaker': batch.caretaker_vector.tolist(),
        'slots': batch.slot_to_entity_id,
    }


# --- Derived peer views ------------------------------------------------------


def test_coarse_color_category_maps_actual_rendered_coats():
    assert coarse_color_category('#FF0000') is ColorType.RED
    assert coarse_color_category('#FF9AA2') is ColorType.RED        # rose blush
    assert coarse_color_category('#FFDFD3') is ColorType.YELLOW     # cream pastel
    assert coarse_color_category('#5B8DEF') is ColorType.BLUE      # blue coat
    assert coarse_color_category('#A8F0D8') is ColorType.GREEN      # mint coat
    assert coarse_color_category('not-a-color') is ColorType.YELLOW


def test_peer_view_is_phenotype_only_immutable_snapshot():
    population = peer_population(base_colors=('#FFDFD3', '#A8F0D8'))
    actor = population.actors[1]
    view = peer_entity_view(actor)
    assert view.id == 'mochi-2'
    assert view.entity_type is EntityType.CREATURE
    assert view.shape.value == 'circle'
    assert view.color is ColorType.GREEN
    assert view.affordances.is_edible is False
    assert view.affordances.is_movable is False
    assert view.affordances.is_inspectable is True
    snapshot = view.position
    actor.state.position = Vec2D(12.0, 9.0)
    assert view.position == snapshot
    assert 'mochi-2' not in population.habitat.entities


# --- Perception: self/range exclusion, nonleakage, legacy parity ---------------


def test_peer_perception_excludes_self_and_out_of_range_peers():
    population = peer_population()
    obs_a = population.observation_for(population.actors[0])
    obs_b = population.observation_for(population.actors[1])
    assert 'mochi-2' in [e.id for e in obs_a.perceived_entities]
    assert 'mochi-1' in [e.id for e in obs_b.perceived_entities]
    assert 'mochi-1' not in [e.id for e in obs_a.perceived_entities]
    assert 'mochi-2' not in [e.id for e in obs_b.perceived_entities]
    peer = next(e for e in obs_a.perceived_entities if e.id == 'mochi-2')
    assert peer.entity_type is EntityType.CREATURE
    assert peer.is_edible is False and peer.is_movable is False
    assert peer.distance == pytest.approx(3.0)
    # Out of sensory range: the same distance limit as world objects applies.
    population.actors[1].state.position = Vec2D(30.0, 30.0)
    obs_a = population.observation_for(population.actors[0])
    assert 'mochi-2' not in [e.id for e in obs_a.perceived_entities]


def test_single_actor_observation_and_novelty_remain_legacy_identical():
    world = TerrariumHabitat(seed=42)
    brain = ScriptedPeerBrain(Action(ActionVerb.WAIT), 0)
    cognition = CognitionState(brain, brain.memory_bank, MochlingAppearance())
    actor = CreatureActor('mochi-1', 'Actor 1', world.primary_creature, cognition)
    population = SharedWorldRuntime(world, (actor,))
    legacy = world.get_observation(creature=world.primary_creature)
    assert population.observation_for(actor) == legacy
    assert encoded(population.observation_for(actor)) == encoded(legacy)
    legacy_seen = set(world.primary_creature.seen_entity_ids)
    assert world.count_novel_stimuli(world.primary_creature) == len(
        set(world.entities) - legacy_seen)


def test_neural_tensors_carry_phenotype_cues_not_identity_or_labels():
    # Same phenotype and geometry, different actor IDs: identical tensors.
    pop_a = peer_population(ids=('mochi-1', 'mochi-2'))
    pop_b = peer_population(ids=('alpha', 'beta'))
    enc_a = encoded(pop_a.observation_for(pop_a.actors[0]))
    enc_b = encoded(pop_b.observation_for(pop_b.actors[0]))
    for key in ('shapes', 'colors', 'spatial', 'mask', 'body', 'working', 'caretaker'):
        assert enc_a[key] == enc_b[key], key
    # Only the audit slot labels differ; they never feed the controller.
    assert enc_a['slots'] != enc_b['slots']
    assert not {'entity_type', 'is_edible', 'is_movable', 'nutrition', 'name'} & enc_a.keys()
    # A visible phenotype change is an observable cue change.
    cream = peer_population(base_colors=('#FFDFD3', '#FFDFD3'))
    blue = peer_population(base_colors=('#FFDFD3', '#5B8DEF'))
    assert encoded(cream.observation_for(cream.actors[0]))['colors'] != \
        encoded(blue.observation_for(blue.actors[0]))['colors']


# --- Peer LOOK / APPROACH / RETREAT ------------------------------------------


def test_peer_look_succeeds_binds_geometry_and_shares_observation():
    population = peer_population(
        actions=(Action(ActionVerb.LOOK, 'mochi-2'), Action(ActionVerb.WAIT)))
    audits = population.step()
    audit = audits['mochi-1']
    assert audit['executed_action']['status'] == 'success'
    assert audit['executed_action']['verb'] == 'look'
    assert audit['executed_action']['target_id'] == 'mochi-2'
    # Common pre-action observation: the audit record is exactly what the
    # controller decided on, peers included.
    assert audit['observation'] == population.actors[0].cognition.brain.observations[0].to_dict()
    assert 'mochi-2' in [e.id for e in
                        population.actors[0].cognition.brain.observations[0].perceived_entities]
    a = population.actors[0].state
    assert a.heading == pytest.approx(0.0)
    assert 'mochi-2' in a.inspected_entity_ids
    assert a.motor_mode == 'stopped'
    # Once-only shared time/ecology with peers present.
    assert population.habitat.tick == 1
    assert population.habitat.sim_clock == pytest.approx(0.4)


def test_peer_approach_and_retreat_succeed_and_follow_geometry():
    population = peer_population(
        actions=(Action(ActionVerb.APPROACH, 'mochi-2'), Action(ActionVerb.WAIT)))
    population.step()
    a = population.actors[0].state
    assert a.motor_mode == 'walking' and a.motor_target_id == 'mochi-2'
    population.step()
    assert a.position.distance_to(Vec2D(6.5, 3.5)) < 3.0

    population = peer_population(
        actions=(Action(ActionVerb.RETREAT, 'mochi-2'), Action(ActionVerb.WAIT)))
    population.step()
    a = population.actors[0].state
    assert a.motor_mode == 'retreating' and a.motor_target_id == 'mochi-2'
    population.step()
    assert a.position.distance_to(Vec2D(6.5, 3.5)) > 3.0


def test_approach_tracks_moving_peer_current_geometry():
    population = peer_population(
        actions=(Action(ActionVerb.APPROACH, 'mochi-2'), Action(ActionVerb.WAIT)))
    population.step()
    assert population.actors[0].state.motor_mode == 'walking'
    b_pos = Vec2D(3.5, 9.0)  # fixture: the peer relocates perpendicular
    population.actors[1].state.position = b_pos
    distance_before = population.actors[0].state.position.distance_to(b_pos)
    population.step()
    a = population.actors[0].state
    assert a.heading == pytest.approx(math.pi / 2)
    assert a.position.distance_to(b_pos) < distance_before


def test_layered_approach_refreshes_route_when_peer_changes_direction():
    population = peer_population(
        actions=(Action(ActionVerb.APPROACH, 'mochi-2'), Action(ActionVerb.WAIT)),
        positions=(Vec2D(4.5, 12.2), Vec2D(6.5, 12.2)), profile='layered_habitat')
    population.step()
    pursuer = population.actors[0].state
    assert pursuer.current_waypoints[-1][1].x == 6.5
    population.actors[1].state.position = Vec2D(2.5, 12.2)
    before = pursuer.position.x
    population.advance_physics(.05)
    assert pursuer.position.x < before
    assert pursuer.current_waypoints[-1][1] == Vec2D(2.5, 12.2)


def test_microstep_target_snapshots_precede_any_body_movement():
    population = peer_population(
        actions=(Action(ActionVerb.APPROACH, 'mochi-2'),
                 Action(ActionVerb.APPROACH, 'mochi-1')))
    population.step()
    a0, b0 = Vec2D(3.5, 3.5), Vec2D(6.5, 3.5)
    population.advance_physics(0.05)  # exactly one microstep
    step = 0.8 * 0.05
    a1 = population.actors[0].state.position
    b1 = population.actors[1].state.position
    # Each body moved toward the other's start-of-microstep snapshot.
    assert a1.x == pytest.approx(a0.x + step) and a1.y == pytest.approx(a0.y)
    assert b1.x == pytest.approx(b0.x - step) and b1.y == pytest.approx(b0.y)


# --- Safe EAT / PUSH rejection -----------------------------------------------


def test_eat_push_peer_clamp_safely_without_body_mutation():
    positions = (Vec2D(3.5, 3.5), Vec2D(4.5, 3.5))
    population = peer_population(
        actions=(Action(ActionVerb.EAT, 'mochi-2'), Action(ActionVerb.WAIT)),
        positions=positions)
    control = peer_population(actions=(Action(ActionVerb.WAIT), Action(ActionVerb.WAIT)),
                              positions=positions)
    peer = population.actors[1].state
    peer_pos = peer.position
    audits = population.step()
    control.step()
    audit = audits['mochi-1']
    assert audit['executed_action']['verb'] == 'wait'
    assert audit['executed_action']['status'] == 'rejected_not_edible'
    assert audit['outcome']['nutrition_gained'] == 0.0
    assert audit['outcome']['deltas']['reward'] == 0.0
    assert audit['outcome']['deltas']['nutrition_gained'] == 0.0
    assert population.habitat.replenishment_queue == []
    assert peer.position == peer_pos
    # The peer's body evolves only through its own normal WAIT dynamics:
    # identical to the control population where nobody proposed EAT.
    assert peer.body_state.to_dict() == control.actors[1].state.body_state.to_dict()

    population = peer_population(
        actions=(Action(ActionVerb.PUSH, 'mochi-2'), Action(ActionVerb.WAIT)),
        positions=positions)
    peer = population.actors[1].state
    audits = population.step()
    audit = audits['mochi-1']
    assert audit['executed_action']['status'] == 'rejected_not_movable'
    assert audit['outcome']['displacement'] == 0.0
    assert peer.position == Vec2D(4.5, 3.5)


def test_self_targeting_rejects_as_unknown_target():
    population = peer_population(
        actions=(Action(ActionVerb.EAT, 'mochi-1'), Action(ActionVerb.WAIT)))
    audits = population.step()
    assert audits['mochi-1']['executed_action']['status'] == 'rejected_unknown_target'
    assert audits['mochi-1']['executed_action']['verb'] == 'wait'


def test_shared_food_effects_still_mutate_actual_objects_with_peers_present():
    population = peer_population(
        actions=(Action(ActionVerb.EAT, 'red_berry'), Action(ActionVerb.WAIT)))
    population.actors[0].state.position = population.habitat.entities['red_berry'].position
    audits = population.step()
    assert audits['mochi-1']['executed_action']['status'] == 'success'
    assert 'red_berry' not in population.habitat.entities
    assert len(population.habitat.replenishment_queue) == 1


def test_actor_ids_colliding_with_world_objects_fail_before_mutation():
    world = TerrariumHabitat(seed=42)
    brain = ScriptedPeerBrain(Action(ActionVerb.WAIT), 0)
    cognition = CognitionState(brain, brain.memory_bank, MochlingAppearance())
    actor = CreatureActor('red_berry', 'Clash', world.primary_creature, cognition)
    with pytest.raises(ValueError, match='collide'):
        SharedWorldRuntime(world, (actor,))
    assert world.tick == 0 and len(world.entities) == 8
    view = create_food('red_berry', Vec2D(1.0, 1.0))
    with pytest.raises(ValueError, match='collides'):
        world._combined_entities({'red_berry': view})


# --- Novelty and grounded speech share the peer observation --------------------


def test_novelty_counts_each_peer_exactly_once():
    population = peer_population()
    a = population.actors[0].state
    a.seen_entity_ids = set(population.habitat.entities)
    extras = population._actor_views(exclude=population.actors[0])
    assert population.habitat.count_novel_stimuli(a, extra_targets=extras) == 1
    assert 'mochi-2' in a.seen_entity_ids
    extras = population._actor_views(exclude=population.actors[0])
    assert population.habitat.count_novel_stimuli(a, extra_targets=extras) == 0


def test_targeted_speech_uses_peer_inclusive_observation():
    world = TerrariumHabitat(seed=42)
    actors = []
    for i, brain_cls in enumerate((ScriptedSpeechBrain, ScriptedPeerBrain)):
        state = world.primary_creature if i == 0 else CreatureState(position=Vec2D(6.5, 3.5))
        state.position = Vec2D(3.5, 3.5) if i == 0 else Vec2D(6.5, 3.5)
        brain = brain_cls(Action(ActionVerb.WAIT), 42 + i)
        cognition = CognitionState(brain, brain.memory_bank, MochlingAppearance())
        actors.append(CreatureActor(f'mochi-{i + 1}', f'Actor {i + 1}', state, cognition))
    population = SharedWorldRuntime(world, actors)
    session = PopulationSession(population)
    reply = session.handle_say('hello there', actor=population.actors[0])
    assert reply == 'hello'
    speech_observation = population.actors[0].cognition.brain.observations[0]
    assert 'mochi-2' in [e.id for e in speech_observation.perceived_entities]


# --- Serialized continuation with a peer motor target (real controllers) -----


def test_real_two_brain_save_continuation_with_peer_motor_target(tmp_path):
    first = create_founders(seed=42)
    for _ in range(3):
        first.step()
    # Fixture: a peer pursuit resumed mid-flight (scripted motor state, not
    # learned behaviour); continuation below must be exact through the save.
    pursuer = first.actors[1].state
    pursuer.motor_mode = 'walking'
    pursuer.motor_target_id = first.actors[0].id
    first.advance_physics(0.2)
    assert pursuer.motor_mode == 'walking' and pursuer.motor_target_id == 'mochi-1'
    bundle = PopulationSaveManager.save_to_dict(
        runtime=first, seed=42, simulation_time=1.4, is_paused=False,
        speed_multiplier=1.0, last_applied_player_seq=0)
    # The world save never duplicates creature bodies as shared objects.
    actor_ids = {a.id for a in first.actors}
    assert not actor_ids & set(bundle['entities'])
    saved = bundle['population']['actors'][0]['physical']
    assert saved['motor_target_id'] == 'mochi-1' and saved['motor_mode'] == 'walking'

    second = create_founders(seed=42)
    meta = PopulationSaveManager.restore_population(bundle, second)
    PopulationSession(second)._apply_load_meta(meta)
    restored = second.actors[1].state
    assert restored.motor_target_id == 'mochi-1'
    assert restored.motor_mode == 'walking'
    assert restored.position == pursuer.position
    # Derived views resolve the peer motor target again after the load; both
    # runtimes consume identical simulated time to stay exactly parallel.
    peer_before = second.actors[0].state.position
    distance_before = restored.position.distance_to(peer_before)
    first.advance_physics(0.05)
    second.advance_physics(0.05)
    if distance_before > second.habitat.contact_distance:
        assert second.actors[1].state.position.distance_to(peer_before) < distance_before

    for _ in range(3):
        first.step()
        second.step()
    # The audits must be identical in everything the simulation produced. The one
    # intended difference is `timeline_epoch`: restoring a save starts a new timeline
    # in the receiving session, so its audits carry the bumped epoch. That field is
    # session metadata (it also keys the telemetry dedupe), not world state, so it is
    # compared separately rather than excluded silently.
    def _without_epoch(audits):
        return {actor: {key: value for key, value in audit.items()
                        if key != 'timeline_epoch'}
                for actor, audit in audits.items()}
    assert _without_epoch(first.last_step_audits) == _without_epoch(second.last_step_audits)
    first_epochs = {a['timeline_epoch'] for a in first.last_step_audits.values()}
    second_epochs = {a['timeline_epoch'] for a in second.last_step_audits.values()}
    assert len(first_epochs) == 1 and len(second_epochs) == 1
    assert second_epochs.pop() == first_epochs.pop() + 1
    for a, b in zip(first.actors, second.actors):
        assert a.state.position == b.state.position
        assert a.state.motor_target_id == b.state.motor_target_id
        assert a.cognition.action_event_seq == b.cognition.action_event_seq


def test_restore_rejects_non_string_peer_motor_target_before_mutation():
    population = peer_population()
    bundle = PopulationSaveManager.save_to_dict(
        runtime=population, seed=42, simulation_time=0.0, is_paused=False,
        speed_multiplier=1.0, last_applied_player_seq=0)
    bundle['population']['actors'][0]['physical']['motor_target_id'] = 17
    with pytest.raises(ValueError, match='motor_target_id'):
        PopulationSaveManager.restore_population(bundle, population)
    assert population.actors[1].state.motor_target_id is None
    assert population.actors[1].state.motor_mode == 'stopped'
