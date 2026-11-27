"""WS-5: caretaker comfort petting, heritable trait badges, Field Notes milestones.

All fixtures are scripted test controllers (no learned-policy claims); every
milestone assertion checks that the note flips strictly on the real event and
nothing else (a rejected action, a caretaker hand-feed, or a mere load/reset
never earns a note).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.care import care_view, derive_trait_labels
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.genetics import Allele, Genome, LifeRecord
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population import CreatureActor, SharedWorldRuntime
from mochi.terrarium.population_session import (
    COMFORT_ENGRAM_SALIENCE,
    COMFORT_PET_FATIGUE_RELIEF,
    COMFORT_PET_INTERVAL_SECONDS,
    PopulationSession,
)
from tests.terrarium.test_population_transport import RecordedTestBrain

FIELD_NOTE_LABELS = {
    'first_autonomous_meal': 'First Autonomous Meal',
    'toy_time': 'Toy Time',
    'taste_explorer': 'Taste Explorer',
    'new_generation': 'New Generation',
    'newborn_first_meal': 'First Independent Steps',
    'causal_scientist': 'Causal Scientist',
}


class PreviewableTestBrain(RecordedTestBrain):
    """Recorded test controller plus the preview surface the Control Lab reads."""

    def __init__(self, seed=0, action=None):
        super().__init__(seed, action)
        self.steering_config = None
        self.record_pipeline_telemetry = False
        self.memory_reconsolidation_enabled = False
        self.last_memory_state = None
        self.last_pipeline_telemetry = None
        self._pending_forward_trace = None


def _population(seed, plans, brain_cls=RecordedTestBrain):
    """Build one shared world with one actor per (verb, target, position, generation).

    `position` may be an entity id (the actor is placed on that entity) or a
    Vec2D. `generation` 0 means a plain founder life record, >= 1 a newborn.
    """
    world = TerrariumHabitat(seed=seed)
    actors = []
    for i, (verb, target, position, generation) in enumerate(plans):
        if isinstance(position, str):
            position = world.entities[position].position
        brain = brain_cls(seed + i, Action(ActionVerb(verb), target))
        if i == 0:
            state = world.primary_creature
        else:
            state = CreatureState(position=Vec2D(world.creature_pos.x + 2 * i,
                                                world.creature_pos.y))
        state.position = Vec2D(position.x, position.y)
        appearance = MochlingAppearance(pattern_seed=seed + i)
        cognition = CognitionState(brain, brain.memory_bank, appearance)
        life = LifeRecord(genome=Genome.founder_genome(appearance),
                          generation=generation)
        actors.append(CreatureActor(f'mochi-{i + 1}', f'Mochling {i + 1}',
                                    state, cognition, life=life))
    return SharedWorldRuntime(world, actors)


def _session(seed, plans, brain_cls=RecordedTestBrain):
    return PopulationSession(_population(seed, plans, brain_cls))


def _achieved(session) -> dict:
    milestones = session.get_world_state().care['milestones']
    return {m['id']: bool(m['achieved']) for m in milestones}


def _pet(session, actor, seq):
    session.habitat.move_hand(actor.state.position.x, actor.state.position.y)
    return session.dispatch_command({'command': 'touch_mochling', 'is_touching': True,
                                     'mochling_id': actor.id, 'player_seq': seq})


# --- Comfort petting: grounded, rate-limited engrams -------------------------


def test_gentle_pet_writes_one_real_grounded_comfort_engram():
    session = _session(7, [('wait', None, Vec2D(5.0, 5.0), 0),
                           ('wait', None, Vec2D(6.0, 5.0), 0)])
    actor = session.runtime.actors[1]
    other = session.runtime.actors[0]
    bank = actor.cognition.memory_bank
    assert len(bank) == 0

    ack = _pet(session, actor, 1)
    assert ack['status'] == 'ok'
    assert len(bank) == 1
    engram = bank.engrams[-1]
    # A real episodic trace: the touched body's pre-touch state and the
    # caretaker's observable geometry, nothing more.
    body_before = actor.state.body_state
    content = engram.content
    assert content.action_verb == 'wait'  # the organism executed no action
    assert content.social_context == 'caretaker_touch'
    assert content.target_id is None
    assert content.body_state_before == body_before.to_dict()
    outcome = content.outcome_delta
    assert outcome['reward'] == 0.0
    assert outcome['delta_energy'] == 0.0
    assert outcome['delta_hunger'] == 0.0
    assert outcome['delta_fatigue'] == 0.0  # not resting, no relief
    assert outcome['status'] == 'caretaker_touch'
    # Grounded in the actor's own observation: the caretaker-hand geometry slot.
    caretaker = session.habitat.get_observation(creature=actor.state).caretaker
    assert content.perceptual_features[:8] == [0.0] * 8
    assert content.perceptual_features[8] == pytest.approx(caretaker.rel_x / 15.0)
    assert content.perceptual_features[9] == pytest.approx(caretaker.rel_y / 15.0)
    assert content.perceptual_features[10] == pytest.approx(caretaker.distance / 15.0)
    assert engram.metadata.source == 'caretaker_comfort'
    assert engram.metadata.salience == pytest.approx(COMFORT_ENGRAM_SALIENCE)
    # Zero fabricated emotion anywhere in the record.
    record = json.dumps(engram.to_dict()).lower()
    for word in ('happ', 'joy', 'love', 'sad', 'anxiou'):
        assert word not in record
    # Only the touched actor's bank changed.
    assert len(other.cognition.memory_bank) == 0


def test_comfort_pet_is_rate_limited_on_the_deterministic_sim_clock():
    session = _session(9, [('wait', None, Vec2D(5.0, 5.0), 0)])
    actor = session.runtime.actors[0]
    bank = actor.cognition.memory_bank
    assert _pet(session, actor, 1)['status'] == 'ok'
    first = bank.engrams[-1]
    # A second pet inside the window is acknowledged but writes nothing.
    assert _pet(session, actor, 2)['status'] == 'ok'
    assert len(bank) == 1
    # The window is simulated time: advancing the world clock re-opens it.
    session.habitat.sim_clock += COMFORT_PET_INTERVAL_SECONDS
    assert _pet(session, actor, 3)['status'] == 'ok'
    assert len(bank) == 2
    assert bank.engrams[-1].id != first.id
    # Ending the touch never writes anything.
    ack = session.dispatch_command({'command': 'release_touch',
                                    'mochling_id': actor.id, 'player_seq': 4})
    assert ack['status'] == 'ok'
    assert len(bank) == 2


def test_pet_eases_fatigue_only_for_a_resting_or_low_energy_body():
    session = _session(11, [('wait', None, Vec2D(5.0, 5.0), 0)])
    actor = session.runtime.actors[0]
    # Resting body: gentle relief.
    actor.state.is_resting = True
    actor.state.body_state = BodyState(energy=0.9, hunger=0.2, fatigue=0.6,
                                       curiosity=0.4)
    assert _pet(session, actor, 1)['status'] == 'ok'
    assert actor.state.body_state.fatigue == pytest.approx(0.6 - COMFORT_PET_FATIGUE_RELIEF)
    assert actor.state.body_state.energy == pytest.approx(0.9)
    # Relief is clamped at the floor.
    session.habitat.sim_clock += COMFORT_PET_INTERVAL_SECONDS
    actor.state.body_state = BodyState(energy=0.9, hunger=0.2, fatigue=0.02,
                                       curiosity=0.4)
    assert _pet(session, actor, 2)['status'] == 'ok'
    assert actor.state.body_state.fatigue == 0.0
    # Low energy alone qualifies even without the rest reflex.
    session.habitat.sim_clock += COMFORT_PET_INTERVAL_SECONDS
    actor.state.is_resting = False
    actor.state.body_state = BodyState(energy=0.2, hunger=0.2, fatigue=0.5,
                                       curiosity=0.4)
    assert _pet(session, actor, 3)['status'] == 'ok'
    assert actor.state.body_state.fatigue == pytest.approx(0.5 - COMFORT_PET_FATIGUE_RELIEF)
    # An alert, energetic body keeps its fatigue; the engram still records the
    # interaction honestly with a zero delta.
    session.habitat.sim_clock += COMFORT_PET_INTERVAL_SECONDS
    actor.state.body_state = BodyState(energy=0.9, hunger=0.2, fatigue=0.5,
                                       curiosity=0.4)
    assert _pet(session, actor, 4)['status'] == 'ok'
    assert actor.state.body_state.fatigue == pytest.approx(0.5)
    last = actor.cognition.memory_bank.engrams[-1]
    assert last.content.outcome_delta['delta_fatigue'] == 0.0


def test_pet_out_of_range_is_rejected_and_writes_nothing():
    session = _session(13, [('wait', None, Vec2D(5.0, 5.0), 0)])
    actor = session.runtime.actors[0]
    session.habitat.move_hand(1.0, 1.0)
    ack = session.dispatch_command({'command': 'touch_mochling', 'is_touching': True,
                                    'mochling_id': actor.id, 'player_seq': 1})
    assert ack['status'] == 'error'
    assert len(actor.cognition.memory_bank) == 0


# --- Heritable personality trait badges --------------------------------------


def _genome(**factors):
    alleles = {name: (Allele(1.0), Allele(1.0))
               for name in ('curiosity_drive', 'boldness', 'social_affinity')}
    for name, value in factors.items():
        alleles[name] = (Allele(value), Allele(value))
    return Genome((Allele('#FFB7C5'), Allele('#FFB7C5')),
                  (Allele('#6A4C93'), Allele('#6A4C93')),
                  (Allele(1.0), Allele(1.0)), (Allele(1.0), Allele(1.0)),
                  curiosity_drive=alleles['curiosity_drive'],
                  boldness=alleles['boldness'],
                  social_affinity=alleles['social_affinity'])


def test_trait_badges_extreme_high_and_low_genome_factors():
    high = _genome(curiosity_drive=1.15, boldness=1.15, social_affinity=1.15)
    assert derive_trait_labels(high) == ['Curious', 'Bold', 'Social']
    low = _genome(curiosity_drive=0.85, boldness=0.85, social_affinity=0.85)
    assert derive_trait_labels(low) == ['Reflective', 'Cautious', 'Independent']
    mixed = _genome(curiosity_drive=1.15, boldness=0.85)
    assert derive_trait_labels(mixed) == ['Curious', 'Cautious']


def test_trait_badge_thresholds_are_honest_and_heterozygous_means_count():
    # Just inside the meaningfully-differs band: no badge for that locus.
    assert derive_trait_labels(_genome(curiosity_drive=1.04)) == ['Balanced']
    assert derive_trait_labels(_genome(curiosity_drive=0.96)) == ['Balanced']
    # The expressed factor is the allele mean: (1.0, 1.1) -> 1.05 -> Curious.
    genome = _genome()
    genome.curiosity_drive = (Allele(1.0), Allele(1.1))
    assert derive_trait_labels(genome) == ['Curious']
    assert derive_trait_labels(None) == []
    assert derive_trait_labels(object()) == []


def test_care_view_traits_are_additive_and_backward_compatible():
    world = TerrariumHabitat(seed=42)
    bare = care_view(world, [('mochi-1', world.primary_creature)],
                     care_profile='legacy')
    assert 'traits' not in bare['actors'][0]
    with_traits = care_view(
        world, [('mochi-1', world.primary_creature)], care_profile='legacy',
        traits_by_actor={'mochi-1': ['Curious', 'Cautious']})
    assert with_traits['actors'][0]['traits'] == ['Curious', 'Cautious']
    # The row carries a copy, not the caller's live list.
    source = ['Balanced']
    row = care_view(world, [('mochi-1', world.primary_creature)],
                    care_profile='legacy', traits_by_actor={'mochi-1': source})
    assert row['actors'][0]['traits'] == ['Balanced']
    source.append('Curious')
    assert row['actors'][0]['traits'] == ['Balanced']


def test_population_care_view_projects_genome_derived_traits():
    session = _session(15, [('wait', None, Vec2D(5.0, 5.0), 0)])
    actor = session.runtime.actors[0]
    # A neutral founder genome earns the honest Balanced badge only.
    care = session.get_world_state().care
    assert care['actors'][0]['traits'] == ['Balanced']
    # A genome with meaningful factor differences earns its real badges.
    actor.life.genome = _genome(curiosity_drive=1.15, boldness=0.85)
    care = session.get_world_state().care
    assert care['actors'][0]['traits'] == ['Curious', 'Cautious']


# --- Field Notes milestones ---------------------------------------------------


def test_care_view_carries_the_six_unachieved_field_notes():
    session = _session(17, [('wait', None, Vec2D(5.0, 5.0), 0)])
    milestones = session.get_world_state().care['milestones']
    assert [m['id'] for m in milestones] == list(FIELD_NOTE_LABELS)
    assert all(m['label'] == FIELD_NOTE_LABELS[m['id']] for m in milestones)
    assert not any(m['achieved'] for m in milestones)


def test_first_autonomous_meal_fires_on_a_founder_controller_meal_only():
    session = _session(19, [('eat', 'red_berry', 'red_berry', 0)])
    session.step()
    achieved = _achieved(session)
    assert achieved['first_autonomous_meal']
    # A caretaker hand-feed is real food but never an autonomous meal.
    fed = _session(21, [('wait', None, 'red_berry', 0)])
    actor = fed.runtime.actors[0]
    fed.habitat.move_hand(actor.state.position.x, actor.state.position.y)
    ack = fed.dispatch_command({'command': 'hand_feed', 'entity_id': 'red_berry',
                                'mochling_id': actor.id, 'player_seq': 1})
    assert ack['status'] == 'ok'
    fed.step()
    assert not _achieved(fed)['first_autonomous_meal']
    # A rejected EAT proposal never counts either.
    far = _session(23, [('eat', 'red_berry', Vec2D(2.0, 2.0), 0)])
    far.step()
    assert not _achieved(far)['first_autonomous_meal']


def test_toy_time_fires_on_a_successful_controller_push_of_a_toy():
    session = _session(25, [('push', 'blue_star', 'blue_star', 0)])
    session.step()
    assert _achieved(session)['toy_time']
    # Pushing a rooted obstacle fails validation and earns nothing.
    rock = _session(27, [('push', 'yellow_rock', 'yellow_rock', 0)])
    rock.step()
    assert not _achieved(rock)['toy_time']


def test_taste_explorer_requires_two_distinct_edible_item_types():
    session = _session(29, [('eat', 'red_berry', 'red_berry', 0)])
    actor = session.runtime.actors[0]
    session.step()
    assert not _achieved(session)['taste_explorer']
    # A second berry of the same type (red circle) is not a new taste.
    actor.state.position = session.habitat.entities['red_berry_2'].position
    actor.cognition.brain.action = Action(ActionVerb.EAT, 'red_berry_2')
    session.step()
    assert not _achieved(session)['taste_explorer']
    # A green herb (green triangle) completes the honest two-type observation.
    actor.state.position = session.habitat.entities['green_herb'].position
    actor.cognition.brain.action = Action(ActionVerb.EAT, 'green_herb')
    session.step()
    assert _achieved(session)['taste_explorer']


def test_new_generation_and_newborn_first_meal_fire_on_real_lineage_events():
    session = _session(31, [('eat', 'red_berry', 'red_berry', 1)])
    session.step()
    achieved = _achieved(session)
    assert achieved['new_generation']
    assert achieved['newborn_first_meal']
    # A newborn's meal must never be misreported as a founder's first meal.
    assert not achieved['first_autonomous_meal']
    # A founders-only world never reports a new generation.
    founders = _session(33, [('wait', None, Vec2D(5.0, 5.0), 0)])
    founders.step()
    achieved = _achieved(founders)
    assert not achieved['new_generation']
    assert not achieved['newborn_first_meal']


def test_causal_scientist_fires_on_preview_and_experiment_forks():
    session = _session(35, [('wait', None, Vec2D(5.0, 5.0), 0)],
                      brain_cls=PreviewableTestBrain)
    # An invalid direction is rejected and earns nothing.
    bad = session.dispatch_command({'command': 'preview_control_lab',
                                    'direction_id': 'happiness_direction',
                                    'player_seq': 1})
    assert bad['status'] == 'error'
    assert not _achieved(session)['causal_scientist']
    # A real counterfactual preview is the first causal experiment.
    ack = session.dispatch_command({'command': 'preview_control_lab',
                                    'direction_id': 'satiety_action_query',
                                    'alpha': 0.0, 'enabled': False,
                                    'player_seq': 2})
    assert ack['status'] == 'ok'
    assert _achieved(session)['causal_scientist']
    # A snapshot fork earns the same note in a fresh world.
    forked = _session(37, [('wait', None, Vec2D(5.0, 5.0), 0)])
    ack = forked.dispatch_command({'command': 'capture_experiment_snapshot',
                                   'player_seq': 1})
    assert ack['status'] == 'ok'
    assert _achieved(forked)['causal_scientist']


def test_milestones_reset_cleanly_on_reset_world():
    session = _session(39, [('eat', 'red_berry', 'red_berry', 0)],
                       brain_cls=PreviewableTestBrain)
    session.step()
    actor = session.runtime.actors[0]
    actor.state.position = session.habitat.entities['blue_star'].position
    actor.cognition.brain.action = Action(ActionVerb.PUSH, 'blue_star')
    session.step()
    achieved = _achieved(session)
    assert achieved['first_autonomous_meal'] and achieved['toy_time']
    ack = session.dispatch_command({'command': 'preview_control_lab',
                                    'direction_id': 'satiety_action_query',
                                    'alpha': 0.0, 'enabled': False,
                                    'player_seq': 1})
    assert ack['status'] == 'ok'
    assert _achieved(session)['causal_scientist']

    session.reset_world(seed=123)
    assert not any(_achieved(session).values())
    # The comfort-pet rate-limit window belongs to the old world too: a pet in
    # the fresh world writes immediately.
    actor = session.runtime.actors[0]
    assert _pet(session, actor, 2)['status'] == 'ok'
    assert len(actor.cognition.memory_bank) == 1
    # A real event in the new world re-earns its note from scratch.
    actor.state.position = session.habitat.entities['red_berry'].position
    actor.cognition.brain.action = Action(ActionVerb.EAT, 'red_berry')
    session.step()
    assert _achieved(session)['first_autonomous_meal']
    assert not _achieved(session)['toy_time']
