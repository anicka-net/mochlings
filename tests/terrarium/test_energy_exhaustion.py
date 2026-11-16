"""Nonlethal energy exhaustion and passive recovery (cozy-v2 care profile).

Authored physiology, not a learned policy, reward, sleep or death penalty. These
tests pin the exact timing rule, the net (not relabelled) recovery, the
precedence against the fatigue reflex and the nesting ceremony, the honest
proposal/execution audit, and save/archive/reset safety.
"""

import copy
import json
from pathlib import Path

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState, PhysiologyEngine
from mochi.terrarium.care import feeding_offer, hand_feed
from mochi.terrarium.day_cycle import (
    CARE_EXPENSE_SCALES,
    CARE_PROFILE_COZY_V1,
    CARE_PROFILE_COZY_V2,
    CARE_PROFILE_COZY_V3,
    CARE_PROFILE_LEGACY,
    EXHAUSTION_ENTER_ENERGY,
    EXHAUSTION_EXIT_ENERGY,
    EXHAUSTION_MINIMUM_TICKS,
    EXHAUSTION_RECOVERY_ENERGY,
    EXHAUSTION_RESCUE_ENERGY,
    EXHAUSTION_WARNING_ENERGY,
)
from mochi.terrarium.population import SharedWorldRuntime
from tests.terrarium.test_family_transport import saved_state
from tests.terrarium.test_population import scripted_population

ROOT = Path(__file__).resolve().parents[2]


def _runtime(profile=CARE_PROFILE_COZY_V2, action=Action(ActionVerb.APPROACH, 'red_berry')):
    runtime = scripted_population(action)
    runtime.family.care_profile = profile
    return runtime


def _enter_exhaustion(runtime):
    """Two boundaries: the spending decision, then the gate firing."""
    actor = runtime.actors[0]
    runtime.step()
    assert actor.state.body_state.energy == 0.0
    runtime.step()
    assert actor.state.is_exhausted and actor.state.exhausted_ticks == 1
    return actor


def _exhausted_runtime(action=Action(ActionVerb.APPROACH, 'red_berry'), energy=0.05):
    """Actor 0 starts just above zero; one tick of movement takes it to 0."""
    runtime = _runtime(action=action)
    actor = runtime.actors[0]
    actor.state.position = Vec2D(15.0, 10.0)  # outside the nest: no nest bonus
    actor.state.body_state = BodyState(energy=energy, hunger=0.6, fatigue=0.0, curiosity=0.5)
    return runtime


# --------------------------------------------------------------------------
# 1. Transition timing
# --------------------------------------------------------------------------

def test_energy_reaching_zero_still_executes_then_exhausts_on_next_boundary():
    runtime = _exhausted_runtime(energy=0.005)
    actor = runtime.actors[0]
    # Decision that spends the last energy: ordinary validation, normal source.
    first = runtime.step()[actor.id]
    assert actor.state.body_state.energy == 0.0
    assert first['executed_action']['source'] == 'controller'
    assert not first['body_gates']['exhaustion']['active']
    assert first['executed_action']['status'] != 'physiological_exhaustion'
    # Next boundary: the gate fires on the pre-action body.
    second = runtime.step()[actor.id]
    assert second['body_gates']['exhaustion']['active']
    assert second['executed_action']['status'] == 'physiological_exhaustion'
    assert actor.state.is_exhausted and actor.state.exhausted_ticks == 1


def test_enter_threshold_is_the_documented_constant():
    engine = PhysiologyEngine()
    # A WAIT with the cozy-v2 expense scale costs 0.00175 outside the nest
    # (base 0.005 + wait 0.002, scaled by 0.25) and 0.0015 inside it.
    assert EXHAUSTION_ENTER_ENERGY == 0.0
    outside, outside_deltas = engine.step(
        BodyState(energy=0.001), 'wait', expense_scale=CARE_EXPENSE_SCALES[CARE_PROFILE_COZY_V2])
    assert outside.energy == 0.0
    assert outside_deltas['delta_energy_expense'] == pytest.approx(-0.00175)
    inside, inside_deltas = engine.step(
        BodyState(energy=0.001), 'wait', in_nest=True,
        expense_scale=CARE_EXPENSE_SCALES[CARE_PROFILE_COZY_V2])
    assert inside.energy == 0.0
    assert inside_deltas['delta_energy_expense'] == pytest.approx(-0.0015)


# --------------------------------------------------------------------------
# 2. Physically stopped motor, including outstanding routes
# --------------------------------------------------------------------------

def test_exhaustion_stops_the_body_and_clears_outstanding_route():
    runtime = _exhausted_runtime(energy=0.005)
    actor = runtime.actors[0]
    actor.state.motor_mode = 'walking'
    actor.state.motor_target_id = 'red_berry'
    actor.state.motor_velocity = Vec2D(0.8, 0.0)
    actor.state.current_waypoints = [('ground', Vec2D(14.5, 10.0)), ('ground', Vec2D(14.0, 10.0))]
    actor.state.current_waypoint_idx = 1
    runtime.step()  # spends the last energy
    start = actor.state.position
    audit = runtime.step()[actor.id]
    assert audit['body_gates']['exhaustion']['active']
    assert actor.state.motor_mode == 'stopped'
    assert actor.state.motor_target_id is None
    assert actor.state.motor_velocity.norm() == 0
    assert actor.state.current_waypoints == [] and actor.state.current_waypoint_idx == 0
    assert actor.state.position == start


# --------------------------------------------------------------------------
# 3. The neural controller keeps proposing; the audit stays faithful
# --------------------------------------------------------------------------

def test_neural_proposals_continue_and_are_audited_next_to_the_physiological_wait():
    runtime = _exhausted_runtime(energy=0.005)
    actor = _enter_exhaustion(runtime)
    baseline = len(actor.cognition.brain.observations)
    for index in range(3):
        audit = runtime.step()[actor.id]
        # The brain still decided, at the ordinary cadence: one real inference
        # per decision, never fabricated and never skipped.
        assert len(actor.cognition.brain.observations) == baseline + index + 1
        assert audit['proposed_action']['verb'] == 'approach'
        assert audit['proposed_action']['target_id'] == 'red_berry'
        # The body executed a typed WAIT with honest provenance.
        assert audit['executed_action']['verb'] == 'wait'
        assert audit['executed_action']['status'] == 'physiological_exhaustion'
        assert audit['executed_action']['source'] == 'physiology'
        # It is never described as a successful learned response.
        assert audit['executed_action']['status'] != 'success'
        assert audit['outcome']['status'] == 'physiological_exhaustion'


# --------------------------------------------------------------------------
# 4. No experience write, no reward from the overridden proposal
# --------------------------------------------------------------------------

def test_overridden_action_writes_no_engram_and_carries_no_reward_or_nutrition():
    runtime = _exhausted_runtime(energy=0.005)
    actor = _enter_exhaustion(runtime)
    bank_size = len(actor.cognition.memory_bank)
    for _ in range(10):
        audit = runtime.step()[actor.id]
        assert audit['outcome']['memory_written'] is None
        assert audit['outcome']['reward'] == 0.0
        assert audit['outcome']['nutrition_gained'] == 0.0
        assert audit['outcome']['displacement'] == 0.0
        assert len(actor.cognition.memory_bank) == bank_size


# --------------------------------------------------------------------------
# 5. Genuine net recovery (not a relabelled WAIT)
# --------------------------------------------------------------------------

def test_recovery_is_net_positive_after_all_expenses():
    runtime = _exhausted_runtime(energy=0.005)
    actor = _enter_exhaustion(runtime)
    previous = actor.state.body_state.energy
    assert previous == pytest.approx(EXHAUSTION_RECOVERY_ENERGY - 0.00175)
    for _ in range(20):
        audit = runtime.step()[actor.id]
        deltas = audit['outcome']['deltas']
        assert actor.state.body_state.energy > previous
        assert deltas['delta_energy_recovery'] == pytest.approx(EXHAUSTION_RECOVERY_ENERGY)
        assert deltas['delta_energy_expense'] < 0
        assert deltas['delta_energy'] > 0
        previous = actor.state.body_state.energy
    # 20 decisions of pure WAIT would have driven energy to 0 and stayed there
    # without the authored recovery; verify the raw arithmetic explicitly.
    engine = PhysiologyEngine()
    no_recovery, _ = engine.step(BodyState(energy=0.0), 'wait',
                                 expense_scale=CARE_EXPENSE_SCALES[CARE_PROFILE_COZY_V2])
    assert no_recovery.energy == 0.0
    with_recovery, deltas = engine.step(BodyState(energy=0.0), 'wait',
                                        expense_scale=CARE_EXPENSE_SCALES[CARE_PROFILE_COZY_V2],
                                        recovery_energy=EXHAUSTION_RECOVERY_ENERGY)
    # Net = 0.003 gross - 0.00175 ordinary WAIT expense outside the nest.
    assert with_recovery.energy == pytest.approx(0.00125)


def test_recovery_parameter_is_validated_and_defaults_to_zero():
    engine = PhysiologyEngine()
    baseline, deltas = engine.step(BodyState(energy=0.4), 'wait')
    explicit, explicit_deltas = engine.step(BodyState(energy=0.4), 'wait', recovery_energy=0.0)
    assert baseline == explicit and deltas == explicit_deltas
    assert deltas['delta_energy_recovery'] == 0.0
    for bad in (-0.001, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            engine.step(BodyState(energy=0.4), 'wait', recovery_energy=bad)


# --------------------------------------------------------------------------
# 6. Finite release, hysteresis, no chattering
# --------------------------------------------------------------------------

def test_unassisted_release_is_finite_and_uses_the_hysteresis_band():
    runtime = _exhausted_runtime(energy=0.005)
    actor = _enter_exhaustion(runtime)
    ticks = 0
    while actor.state.is_exhausted and ticks < 400:
        runtime.step()
        ticks += 1
    assert not actor.state.is_exhausted, 'a Mochling must never be trapped at zero energy'
    # The release decision itself executes normally (the gate reads the
    # pre-action body), so the post-decision energy is slightly below the exit
    # threshold by exactly one ordinary action expense.
    assert actor.state.body_state.energy >= EXHAUSTION_EXIT_ENERGY - 0.01
    assert ticks >= EXHAUSTION_MINIMUM_TICKS
    # Measured release time: net +0.00125/tick outside the nest, exit at 0.25.
    # The entry tick already banked one recovery step, so 199 more are needed.
    expected = (EXHAUSTION_EXIT_ENERGY - (EXHAUSTION_RECOVERY_ENERGY - 0.00175)) \
        / (EXHAUSTION_RECOVERY_ENERGY - 0.00175)
    assert ticks == pytest.approx(expected, abs=2)
    simulated_seconds = ticks * runtime.interval
    assert 30 <= simulated_seconds <= 120, (
        f'recovery took {simulated_seconds:.1f} simulated seconds, which is outside the '
        'one-to-several-minutes design target')
    # The body is immediately capable again: the next decision executes normally.
    audit = runtime.step()[actor.id]
    assert audit['executed_action']['source'] == 'controller'
    assert not actor.state.is_exhausted


def test_release_never_chatters_back_and_forth():
    runtime = _exhausted_runtime(energy=0.005)
    actor = _enter_exhaustion(runtime)
    transitions = []
    previous = actor.state.is_exhausted
    for _ in range(260):
        runtime.step()
        if actor.state.is_exhausted != previous:
            transitions.append((runtime.habitat.tick, actor.state.is_exhausted))
            previous = actor.state.is_exhausted
    # One release, and no re-entry oscillation inside this window.
    assert transitions and transitions[0][1] is False
    assert len(transitions) <= 2


def test_minimum_exhaustion_duration_is_enforced_independently_of_energy():
    runtime = _exhausted_runtime(energy=0.005)
    actor = _enter_exhaustion(runtime)
    # A fixture above the energy exit threshold but below the player-rescue
    # level: the minimum episode length must still hold.
    actor.state.body_state = BodyState(energy=0.30, hunger=0.1, fatigue=0.0, curiosity=0.5)
    audit = runtime.step()[actor.id]
    assert actor.state.is_exhausted and audit['body_gates']['exhaustion']['active']
    assert actor.state.exhausted_ticks == 2
    for _ in range(EXHAUSTION_MINIMUM_TICKS):
        runtime.step()
    assert not actor.state.is_exhausted and actor.state.exhausted_ticks == 0


# --------------------------------------------------------------------------
# 7. Player rescue by real hand-feeding
# --------------------------------------------------------------------------

def test_hand_feed_rescues_an_exhausted_mochling_through_the_real_resource_path():
    runtime = _exhausted_runtime(energy=0.005)
    actor = _enter_exhaustion(runtime)
    world = runtime.habitat
    berry = world.entities['red_berry']
    # Put a real berry within reach of both the body and the caretaker hand.
    berry.position = actor.state.position.copy() if hasattr(actor.state.position, 'copy') \
        else Vec2D(actor.state.position.x + 0.4, actor.state.position.y)
    world.caretaker_pos = Vec2D(actor.state.position.x, actor.state.position.y)
    offer = feeding_offer(world, actor.state, actor.id, care_profile=CARE_PROFILE_COZY_V2)
    assert offer['exhaustion']['active'] is True
    assert offer['can_feed'] is True
    assert 'hand-feed' in offer['hint']
    energy_before, hunger_before = actor.state.body_state.energy, actor.state.body_state.hunger
    nutrition = berry.affordances.nutrition
    result = hand_feed(world, actor.state, actor.id, berry.id, 1, regrow_at_origin=False,
                       care_profile=CARE_PROFILE_COZY_V2)
    assert result['status'] == 'ok'
    assert actor.state.body_state.energy > energy_before
    assert actor.state.body_state.energy >= EXHAUSTION_EXIT_ENERGY
    assert actor.state.body_state.hunger < hunger_before
    assert actor.state.body_state.energy == pytest.approx(min(1.0, energy_before + nutrition))
    assert actor.state.body_state.energy >= EXHAUSTION_RESCUE_ENERGY
    # A rescue of this size releases immediately at the next boundary, without
    # waiting out the minimum episode length.
    assert actor.state.is_exhausted
    audit = runtime.step()[actor.id]
    assert not actor.state.is_exhausted
    assert audit['executed_action']['source'] == 'controller'


def test_player_warning_never_presents_gross_recovery_as_the_net_rate():
    """The card shows this text verbatim, so it must not overstate recovery."""
    import re as _re
    runtime = _exhausted_runtime(energy=0.005)
    actor = _enter_exhaustion(runtime)
    offer = feeding_offer(runtime.habitat, actor.state, actor.id,
                          care_profile=CARE_PROFILE_COZY_V2)
    warning = offer['warning']
    assert 'hand-feeding is faster' in warning.lower()
    # No numeric rate and no "energy per decision": the gross authored credit is
    # not the net gain once the body pays its own metabolism and WAIT cost.
    assert not _re.search(r'\d+\.\d{2,}', warning), warning
    assert 'energy per decision' not in warning.lower()
    assert 'until 0.25' not in warning.lower()
    # The machine-readable row labels the gross value as gross...
    gross = offer['exhaustion']['gross_recovery_energy_per_decision']
    assert gross == pytest.approx(EXHAUSTION_RECOVERY_ENERGY)
    assert 'gross_recovery_energy_per_decision' in offer['exhaustion']
    assert 'recovery_energy_per_tick' not in offer['exhaustion']
    # ...and the true net gain is strictly smaller than it, by arithmetic.
    engine = PhysiologyEngine()
    body = BodyState(energy=0.5, hunger=0.5, fatigue=0.2, curiosity=0.5)
    for in_nest, expected_net in ((False, 0.00125), (True, 0.0015)):
        after, deltas = engine.step(
            body, 'wait', in_nest=in_nest,
            expense_scale=CARE_EXPENSE_SCALES[CARE_PROFILE_COZY_V2],
            recovery_energy=gross)
        assert deltas['delta_energy_recovery'] == pytest.approx(gross)
        assert deltas['delta_energy'] == pytest.approx(expected_net, abs=5e-5)
        assert deltas['delta_energy'] < gross, 'net must never equal the gross credit'


def test_care_panel_explains_exhaustion_and_warns_before_zero():
    runtime = _exhausted_runtime(energy=0.10)
    actor = runtime.actors[0]
    # Early warning fires while the body is still fully operational.
    offer = feeding_offer(runtime.habitat, actor.state, actor.id,
                          care_profile=CARE_PROFILE_COZY_V2)
    assert offer['exhaustion']['active'] is False
    assert 'critically low' in offer['warning']
    assert actor.state.body_state.energy <= EXHAUSTION_WARNING_ENERGY
    actor.state.body_state = BodyState(energy=0.005, hunger=0.6, fatigue=0.0, curiosity=0.5)
    _enter_exhaustion(runtime)
    offer = feeding_offer(runtime.habitat, actor.state, actor.id,
                          care_profile=CARE_PROFILE_COZY_V2)
    assert offer['exhaustion']['active'] is True
    assert 'exhausted' in offer['warning'].lower()
    assert offer['exhaustion']['exit_energy'] == EXHAUSTION_EXIT_ENERGY


# --------------------------------------------------------------------------
# 8. Independent creatures in one shared world
# --------------------------------------------------------------------------

def test_two_creatures_hold_independent_exhaustion_states():
    runtime = _exhausted_runtime(energy=0.005)
    a, b = runtime.actors
    b.state.body_state = BodyState(energy=0.9, hunger=0.1, fatigue=0.0, curiosity=0.5)
    _enter_exhaustion(runtime)
    for _ in range(10):
        audit = runtime.step()
        assert audit[a.id]['body_gates']['exhaustion']['active']
        assert not audit[b.id]['body_gates']['exhaustion']['active']
        assert audit[b.id]['executed_action']['source'] == 'controller'
    assert a.state.is_exhausted and not b.state.is_exhausted
    assert b.state.body_state.energy > 0.0


# --------------------------------------------------------------------------
# 9-10. Precedence and the sleep boundary
# --------------------------------------------------------------------------

def test_ceremony_outranks_exhaustion_and_exhaustion_outranks_fatigue_rest():
    runtime = _exhausted_runtime(energy=0.005)
    a = runtime.actors[0]
    a.state.body_state = BodyState(energy=0.0, hunger=0.6, fatigue=0.95, curiosity=0.5)
    audit = runtime.step()[a.id]
    assert audit['executed_action']['status'] == 'physiological_exhaustion'
    assert not a.state.is_resting and a.state.rest_ticks == 0

    # A nesting ceremony wins over both body gates.
    runtime.family.pending = {
        'id': 'p1', 'parent_ids': [a.id, runtime.actors[1].id], 'ceremony': True,
        'due_at_sim': 999.0, 'gestation_seconds': 10.0}
    audit = runtime.step()[a.id]
    assert audit['executed_action']['status'] == 'family_ceremony'
    runtime.family.pending = None

    # A rested, non-exhausted actor still gets the fatigue reflex.
    b = runtime.actors[1]
    b.state.body_state = BodyState(energy=0.6, hunger=0.5, fatigue=0.95, curiosity=0.5)
    audit = runtime.step()[b.id]
    assert audit['body_gates']['fatigue_rest']['active']
    assert audit['executed_action']['status'] == 'physiological_rest'


def test_exhaustion_never_becomes_sleep_or_memory_consolidation_at_night():
    runtime = _exhausted_runtime(energy=0.005)
    world = runtime.habitat
    actor = runtime.actors[0]
    world.sim_clock = 110.0  # night
    actor.state.position = Vec2D(world.nest_pos.x, world.nest_pos.y)  # inside the nest
    actor.state.body_state = BodyState(energy=0.005, hunger=0.6, fatigue=0.2, curiosity=0.5)
    _enter_exhaustion(runtime)
    for _ in range(40):  # well past SLEEP_CONSOLIDATION_TICKS (25)
        runtime.step()
        assert not actor.state.is_sleeping
        assert actor.state.sleep_ticks == 0
    assert actor.cognition.sleep_consolidation_count == 0
    assert actor.state.sleep_episode_count == 0
    assert actor.cognition.consolidation_events == []


def test_a_genuine_night_sleeper_still_consolidates_normally():
    """Control: the sleep guard is specific to exhaustion, not a blanket disable."""
    runtime = _runtime(action=Action(ActionVerb.WAIT))
    world = runtime.habitat
    actor = runtime.actors[0]
    world.sim_clock = 110.0
    actor.state.position = Vec2D(world.nest_pos.x, world.nest_pos.y)
    actor.state.body_state = BodyState(energy=0.8, hunger=0.2, fatigue=0.5, curiosity=0.5)
    for _ in range(26):
        runtime.step()
    assert actor.state.sleep_ticks == 26
    assert actor.cognition.sleep_consolidation_count == 1
    assert not actor.state.is_exhausted


# --------------------------------------------------------------------------
# 11. Pausing advances neither recovery nor counters
# --------------------------------------------------------------------------

def test_pause_advances_neither_recovery_nor_exhaustion_counters():
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True, care_profile=CARE_PROFILE_COZY_V2)
    actor = session.actors[0]
    actor.state.body_state = BodyState(energy=0.005, hunger=0.6, fatigue=0.5, curiosity=0.5)
    actor.state.position = Vec2D(15.0, 10.0)
    session.set_paused(True)
    session.step()  # paused: must not advance anything
    assert not actor.state.is_exhausted and actor.state.exhausted_ticks == 0
    assert actor.state.body_state.energy == pytest.approx(0.005)
    session.step(force_step=True)
    assert actor.state.body_state.energy == 0.0
    assert not actor.state.is_exhausted
    session.step(force_step=True)
    assert actor.state.is_exhausted and actor.state.exhausted_ticks == 1
    energy = actor.state.body_state.energy
    ticks = actor.state.exhausted_ticks
    for _ in range(5):
        session.step()  # still paused
    assert actor.state.exhausted_ticks == ticks
    assert actor.state.body_state.energy == pytest.approx(energy)


# --------------------------------------------------------------------------
# 12-14. Persistence, archive/return, birth, reset, invalid saves
# --------------------------------------------------------------------------

@pytest.fixture()
def exhausted_family_session():
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True, care_profile=CARE_PROFILE_COZY_V2)
    session.set_paused(True)
    actor = session.actors[0]
    actor.state.position = Vec2D(15.0, 10.0)
    actor.state.body_state = BodyState(energy=0.005, hunger=0.6, fatigue=0.5, curiosity=0.5)
    session.step(force_step=True)
    session.step(force_step=True)
    assert actor.state.is_exhausted and actor.state.exhausted_ticks >= 1
    return session


def _without_latency(value):
    if isinstance(value, dict):
        return {k: _without_latency(v) for k, v in value.items() if k != 'last_decision_latency_ms'}
    if isinstance(value, list):
        return [_without_latency(v) for v in value]
    return value


def test_save_load_mid_exhaustion_is_deterministic(exhausted_family_session, tmp_path):
    from mochi.terrarium.population_session import PopulationSession
    session = exhausted_family_session
    path = tmp_path / 'exhausted.json'
    session.dispatch_command(dict(command='save_world', filepath=str(path)))
    clone = PopulationSession(seed=77, count=2, habitat_profile='layered_habitat',
                              family_demo=True)
    clone.dispatch_command(dict(command='load_world', filepath=str(path)))
    assert clone.runtime.family.care_profile == CARE_PROFILE_COZY_V2
    for actor, twin in zip(session.actors, clone.actors):
        assert actor.state.is_exhausted == twin.state.is_exhausted
        assert actor.state.exhausted_ticks == twin.state.exhausted_ticks
    for _ in range(6):
        session.step(force_step=True)
        clone.step(force_step=True)
        assert _without_latency(saved_state(session)) == _without_latency(saved_state(clone))


def test_invalid_exhaustion_save_is_rejected_without_partial_live_mutation(
        exhausted_family_session, tmp_path):
    session = exhausted_family_session
    path = tmp_path / 'good.json'
    session.dispatch_command(dict(command='save_world', filepath=str(path)))
    before = _without_latency(saved_state(session))

    def reject(mutate, reason):
        data = json.loads(path.read_text())
        mutate(data)
        bad = tmp_path / 'bad.json'
        bad.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=reason):
            session.dispatch_command(dict(command='load_world', filepath=str(bad)))
        assert _without_latency(saved_state(session)) == before, 'live world must be untouched'

    # The primary creature is serialized through the legacy single-creature path
    # (top-level 'creature'/'day_cycle'); additional actors use population
    # 'physical' blocks. Both paths are exercised.
    def primary_day_cycle(data):
        return data['day_cycle']

    def secondary_physical(data):
        return data['population']['actors'][0]['physical']

    reject(lambda d: primary_day_cycle(d).update(is_exhausted='yes'),
           'is_exhausted must be a boolean')
    reject(lambda d: primary_day_cycle(d).update(exhausted_ticks=-1),
           'exhausted_ticks must be a non-negative integer')
    reject(lambda d: primary_day_cycle(d).update(is_exhausted=False, exhausted_ticks=3),
           'Inactive body exhaustion must have zero exhausted_ticks')
    reject(lambda d: primary_day_cycle(d).update(is_exhausted=True, exhausted_ticks=0),
           'An exhausted body must have at least one gated tick')
    reject(lambda d: primary_day_cycle(d).update(is_exhausted=True, is_resting=True),
           'Exhaustion supersedes body rest')
    reject(lambda d: secondary_physical(d).update(is_exhausted='yes'),
           'is_exhausted must be a boolean')
    reject(lambda d: secondary_physical(d).update(is_exhausted=True, exhausted_ticks=-3),
           'exhausted_ticks must be a non-negative integer')
    reject(lambda d: secondary_physical(d).update(is_exhausted=False, exhausted_ticks=4),
           'inactive body exhaustion must have zero exhausted_ticks')
    reject(lambda d: secondary_physical(d).update(is_exhausted=True, exhausted_ticks=1,
                                                  motor_mode='walking'),
           'exhausted body must have a stopped motor')


def test_exhaustion_is_accepted_only_by_profiles_that_have_the_gate(tmp_path):
    """cozy-v1 refuses exhausted state; cozy-v3, which has the same gate, accepts it.

    The rule is the profile capability, not the literal name "cozy-v2": a profile
    that enables nonlethal exhaustion may carry an exhausted body, and one that
    does not may not pretend to.
    """
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True, care_profile=CARE_PROFILE_COZY_V2)
    session.set_paused(True)
    path = tmp_path / 'good.json'
    session.dispatch_command(dict(command='save_world', filepath=str(path)))
    data = json.loads(path.read_text())
    data['population']['primary']['physical'] = None  # primary state is in day_cycle
    data['day_cycle'].update(is_exhausted=True, exhausted_ticks=1, is_resting=False,
                             rest_ticks=0)

    refused = json.loads(json.dumps(data))
    refused['family']['scenario']['care_profile'] = CARE_PROFILE_COZY_V1
    bad = tmp_path / 'v1-exhausted.json'
    bad.write_text(json.dumps(refused))
    with pytest.raises(ValueError,
                       match='Only a profile with the energy exhaustion gate can'):
        session.dispatch_command(dict(command='load_world', filepath=str(bad)))

    accepted = json.loads(json.dumps(data))
    accepted['family']['scenario']['care_profile'] = CARE_PROFILE_COZY_V3
    good = tmp_path / 'v3-exhausted.json'
    good.write_text(json.dumps(accepted))
    ack = session.dispatch_command(dict(command='load_world', filepath=str(good)))
    assert ack.get('status') == 'ok', ack
    assert session.runtime.family.care_profile == CARE_PROFILE_COZY_V3
    assert session.actors[0].state.is_exhausted


def test_archive_round_trip_keeps_the_creature_actual_exhaustion_state(tmp_path):
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True, care_profile=CARE_PROFILE_COZY_V2)
    session.set_paused(True)
    # The first founder anchors the habitat, so archive a non-primary actor.
    actor = session.actors[1]
    actor.state.position = Vec2D(15.0, 10.0)
    actor.state.body_state = BodyState(energy=0.005, hunger=0.6, fatigue=0.5, curiosity=0.5)
    session.step(force_step=True)
    session.step(force_step=True)
    assert actor.state.is_exhausted and actor.state.exhausted_ticks >= 1
    result = session.dispatch_command(dict(command='archive_mochling', mochling_id=actor.id))
    assert result.get('status') == 'ok', result
    archived = session.runtime.archive[actor.id]
    physical = archived['record']['physical']
    assert physical['is_exhausted'] is True and physical['exhausted_ticks'] >= 1
    energy = actor.state.body_state.energy
    restored = session.dispatch_command(dict(command='restore_mochling', mochling_id=actor.id))
    assert restored.get('status') == 'ok', restored
    back = next(a for a in session.actors if a.id == actor.id)
    assert back.state.is_exhausted is True
    assert back.state.exhausted_ticks == physical['exhausted_ticks']
    assert back.state.body_state.energy == pytest.approx(energy)
    # The restored body is still the same individual: memories and identity intact.
    assert back.name == actor.name


def test_birth_starts_fresh_and_reset_clears_exhaustion(exhausted_family_session):
    session = exhausted_family_session
    actor = session.actors[0]
    assert actor.state.is_exhausted
    session.reset_world(seed=42)
    assert all(not a.state.is_exhausted and a.state.exhausted_ticks == 0 for a in session.actors)
    assert session.runtime.family.care_profile == CARE_PROFILE_COZY_V2


# --------------------------------------------------------------------------
# 15-17. Old profiles unchanged, no model changes
# --------------------------------------------------------------------------

def test_legacy_and_cozy_v1_keep_zero_energy_inert_and_unexhausted():
    for profile in (CARE_PROFILE_LEGACY, CARE_PROFILE_COZY_V1):
        runtime = _runtime(profile=profile)
        actor = runtime.actors[0]
        actor.state.position = Vec2D(15.0, 10.0)
        actor.state.body_state = BodyState(energy=0.0, hunger=0.6, fatigue=0.0, curiosity=0.5)
        for _ in range(5):
            audit = runtime.step()[actor.id]
            assert not actor.state.is_exhausted
            assert actor.state.exhausted_ticks == 0
            assert not audit['body_gates']['exhaustion']['active']
            assert audit['executed_action']['source'] == 'controller'
        assert actor.state.body_state.energy == 0.0


def test_historical_saves_restore_their_own_profile_and_replay_unchanged():
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True, care_profile=CARE_PROFILE_COZY_V2)
    session.dispatch_command(dict(command='load_world', filepath=str(
        ROOT / 'artifacts/family-demo-20261022/newborn-family.json')))
    assert session.runtime.family.care_profile == CARE_PROFILE_LEGACY
    expected = json.loads(
        (ROOT / 'artifacts/care-demo-20261022/newborn-replay.json').read_text())['records']
    for row in expected:
        session.step(force_step=True)
        actor = session.actors[-1]
        audit = session.runtime.last_step_audits[actor.id]
        assert audit['proposed_action'] == row['proposed_action']
        assert {k: audit['executed_action'][k] for k in row['executed_action']} == row['executed_action']
        assert actor.state.body_state.to_dict() == row['body_after']
        assert not actor.state.is_exhausted


def test_cozy_v1_fixture_save_still_restores_as_cozy_v1(tmp_path):
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True, care_profile=CARE_PROFILE_COZY_V2)
    session.runtime.family.care_profile = CARE_PROFILE_COZY_V1
    path = tmp_path / 'v1.json'
    session.dispatch_command(dict(command='save_world', filepath=str(path)))
    clone = PopulationSession(seed=9, count=2, habitat_profile='layered_habitat',
                              family_demo=True)
    clone.dispatch_command(dict(command='load_world', filepath=str(path)))
    assert clone.runtime.family.care_profile == CARE_PROFILE_COZY_V1
    assert all(not a.state.is_exhausted for a in clone.actors)


def test_exhaustion_pipeline_leaves_the_model_untouched():
    """No weights, encoder, selector or checkpoint identity change under the gate."""
    runtime = _exhausted_runtime(energy=0.005)
    actor = runtime.actors[0]
    brain = actor.cognition.brain
    identity = getattr(brain, 'checkpoint_identity', None)
    weights_before = [p.detach().clone() for p in brain.parameters()] \
        if hasattr(brain, 'parameters') else None
    selector_state = copy.deepcopy(brain.action_selector.rng.getstate())
    _enter_exhaustion(runtime)
    runtime.step()
    assert getattr(brain, 'checkpoint_identity', None) == identity
    if weights_before is not None:
        for before, after in zip(weights_before, brain.parameters()):
            assert (before == after.detach()).all()
    # Each decision consumes selector RNG exactly once, as before the gate.
    assert brain.action_selector.rng.getstate() != selector_state


# --------------------------------------------------------------------------
# 18. Real CPU controller integration
# --------------------------------------------------------------------------

def test_real_cpu_family_recovery_trace(tmp_path):
    """Drive a real prepared family until a real controller body is exhausted.

    Uses the frozen mvp-0.11 bridge and the real decision pipeline: the newborn
    starves in the prepared seed-42 scenario, and the gate must stop the body,
    keep the brain proposing, and release it on its own within the design window.
    """
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True, care_profile=CARE_PROFILE_COZY_V2)
    session.set_paused(True)
    assert session.runtime.family.care_profile == CARE_PROFILE_COZY_V2
    session.step(force_step=True)
    session.step(force_step=True)
    pairing = session.dispatch_command(dict(command='pair_mochlings',
                                            parent_a='mochi-1', parent_b='mochi-2'))
    assert pairing.get('status') == 'ok', pairing
    for _ in range(60):
        session.step(force_step=True)
        if any(a.id == 'mochi-3' for a in session.actors):
            break
    assert any(a.id == 'mochi-3' for a in session.actors), 'child was not born'
    child = next(a for a in session.actors if a.id == 'mochi-3')
    rows = []
    entered_at = None
    released_at = None
    release_snapshot = None
    for _ in range(400):
        session.step(force_step=True)
        audit = session.runtime.last_step_audits[child.id]
        rows.append(audit)
        if entered_at is None and audit['body_gates']['exhaustion']['active']:
            entered_at = audit['tick']
        elif entered_at is not None and released_at is None \
                and not audit['body_gates']['exhaustion']['active']:
            released_at = audit['tick']
            # Release-time energy is SNAPSHOTTED here, at the event, and never
            # re-read from the live body afterwards (reading it later records a
            # different quantity: the energy at the end of the follow-up).
            release_snapshot = {
                'gate_energy_before_release_action': round(
                    float(audit['outcome']['body_state_after']['energy'])
                    - float(audit['outcome']['deltas']['delta_energy']), 6),
                'energy_after_release_action': round(
                    float(audit['outcome']['body_state_after']['energy']), 6),
            }
            break
    release_snapshot_copy = dict(release_snapshot)
    # Regenerate the terminal-energy reading the old harness used to report as
    # "release energy", so the regression is explicit rather than asserted blind.
    for _ in range(20):
        session.step(force_step=True)
    terminal_energy = round(float(child.state.body_state.energy), 6)
    (tmp_path / 'real-cpu-exhaustion-trace.json').write_text(json.dumps({
        'checkpoint': getattr(child.cognition.brain, 'checkpoint_identity', None),
        'care_profile': session.runtime.family.care_profile,
        'entered_at_tick': entered_at, 'released_at_tick': released_at,
        'recovery_decisions': None if released_at is None else released_at - entered_at,
        'recovery_sim_seconds': None if released_at is None else
            round((released_at - entered_at) * session.runtime.interval, 2),
        'release_energy': release_snapshot,
        'energy_at_end_of_followup': terminal_energy,
        'rows': [{k: row[k] for k in ('tick', 'proposed_action', 'executed_action',
                                      'body_gates')} for row in rows],
    }, indent=1))
    assert entered_at is not None, 'the real newborn never hit zero energy'
    assert released_at is not None, 'the real newborn was never released'
    while_exhausted = [r for r in rows
                       if entered_at <= r['tick'] < released_at]
    assert while_exhausted, 'no exhausted decisions captured'
    for row in while_exhausted:
        assert row['executed_action']['verb'] == 'wait'
        assert row['executed_action']['source'] == 'physiology'
        assert row['outcome']['memory_written'] is None
        assert row['outcome']['deltas']['delta_energy'] > 0
    # The neural controller really kept deciding throughout.
    assert all(row['proposed_action']['verb'] for row in while_exhausted)
    # The recorded release energy is the value captured at the release event: it
    # cannot be overwritten by later trajectory changes, and it is not the
    # end-of-follow-up value.
    assert release_snapshot == release_snapshot_copy, 'snapshot mutated after capture'
    assert release_snapshot['energy_after_release_action'] >= EXHAUSTION_EXIT_ENERGY - 0.01
    assert release_snapshot['energy_after_release_action'] \
        == pytest.approx(EXHAUSTION_EXIT_ENERGY, abs=0.01)
    assert release_snapshot['gate_energy_before_release_action'] >= EXHAUSTION_EXIT_ENERGY
    # Regression for the measurement defect: the post-release loop changes energy,
    # so a value read after it (0.09 in the real trace) is a DIFFERENT quantity.
    assert terminal_energy != release_snapshot['energy_after_release_action'], \
        'the follow-up window must have changed energy for this check to be meaningful'
    assert terminal_energy < release_snapshot['energy_after_release_action']


# --------------------------------------------------------------------------
# 19-21. Review findings: profile honesty, carried counters, legacy fallback
# --------------------------------------------------------------------------

def test_legacy_and_cozy_v1_care_views_never_promise_exhaustion():
    """A world without the gate must not warn about it or advertise a rescue."""
    for profile in (CARE_PROFILE_LEGACY, CARE_PROFILE_COZY_V1):
        runtime = _runtime(profile=profile)
        actor = runtime.actors[0]
        actor.state.body_state = BodyState(energy=0.02, hunger=0.6, fatigue=0.0, curiosity=0.5)
        offer = feeding_offer(runtime.habitat, actor.state, actor.id, care_profile=profile)
        assert offer['exhaustion']['enabled'] is False
        assert offer['exhaustion']['active'] is False
        assert offer['exhaustion']['gross_recovery_energy_per_decision'] == 0.0
        assert 'warning' not in offer
        assert 'Exhausted' not in offer['reason']
    runtime = _runtime(profile=CARE_PROFILE_COZY_V2)
    actor = runtime.actors[0]
    actor.state.body_state = BodyState(energy=0.02, hunger=0.6, fatigue=0.0, curiosity=0.5)
    offer = feeding_offer(runtime.habitat, actor.state, actor.id,
                          care_profile=CARE_PROFILE_COZY_V2)
    assert offer['exhaustion']['enabled'] is True
    assert 'critically low' in offer['warning']


def test_exhausted_descendant_survives_a_world_reset_return_save_and_load(tmp_path):
    """Episode counters are not world-age-bounded: a carried episode must restore.

    The bug this covers: an exhausted descendant archived by `reset_world()` keeps
    its gated-tick count while the world tick restarts at zero, so a world-tick
    bound would reject the return, its save and its re-archive.
    """
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True, care_profile=CARE_PROFILE_COZY_V2)
    session.set_paused(True)
    session.step(force_step=True)
    session.step(force_step=True)
    pairing = session.dispatch_command(dict(command='pair_mochlings',
                                            parent_a='mochi-1', parent_b='mochi-2'))
    assert pairing.get('status') == 'ok', pairing
    for _ in range(40):
        session.step(force_step=True)
        if any(a.id == 'mochi-3' for a in session.actors):
            break
    descendant = next(a for a in session.actors if a.id == 'mochi-3')
    assert descendant.id not in session.runtime.family.founder_ids
    # Give the child a real history first so memory/identity preservation is a
    # meaningful assertion rather than a comparison of two empty banks.
    for _ in range(12):
        session.step(force_step=True)
    assert len(descendant.cognition.memory_bank) > 0
    descendant.state.position = Vec2D(15.0, 10.0)
    descendant.state.body_state = BodyState(energy=0.005, hunger=0.6, fatigue=0.5, curiosity=0.5)
    session.step(force_step=True)
    session.step(force_step=True)
    for _ in range(30):
        session.step(force_step=True)
    assert descendant.state.is_exhausted
    carried = descendant.state.exhausted_ticks
    assert carried >= 30
    # The player archives the exhausted descendant, then resets the world.
    archived = session.dispatch_command(dict(command='archive_mochling',
                                              mochling_id=descendant.id))
    assert archived.get('status') == 'ok', archived
    session.reset_world(seed=42)
    assert session.habitat.tick == 0
    assert descendant.id in session.runtime.archive, \
        "the archived descendant must survive the world reset"
    assert carried > session.habitat.tick, "precondition: counter exceeds the new world"

    entry_before = copy.deepcopy(session.runtime.archive[descendant.id])
    record_before = entry_before['record']
    returned = session.dispatch_command(dict(command='restore_mochling',
                                              mochling_id=descendant.id))
    assert returned.get('status') == 'ok', returned
    back = next(a for a in session.actors if a.id == descendant.id)
    assert back.state.is_exhausted is True
    assert back.state.exhausted_ticks == carried, "the carried episode must be preserved"
    # Identity, genome and memories survive the archive/reset/return cycle: the
    # creature is the same individual, not a rebuilt shell.
    assert back.id == descendant.id
    assert back.name == record_before['name']
    assert back.life.genome.to_dict() == entry_before['life']['genome']
    archived_engrams = record_before['cognition']['memory_bank']['engrams']
    assert archived_engrams, 'the archived record must carry real engrams'
    assert len(back.cognition.memory_bank) == len(archived_engrams)
    assert [e.id for e in back.cognition.memory_bank.engrams] == [e['id'] for e in archived_engrams]
    assert back.state.body_state.to_dict() == record_before['physical']['body_state']

    path = tmp_path / 'carried.json'
    saved = session.dispatch_command(dict(command='save_world', filepath=str(path)))
    assert saved.get('status') == 'ok', saved
    clone = PopulationSession(seed=7, count=2, habitat_profile='layered_habitat',
                              family_demo=True)
    loaded = clone.dispatch_command(dict(command='load_world', filepath=str(path)))
    assert loaded.get('status') == 'ok', loaded
    twin = next(a for a in clone.actors if a.id == descendant.id)
    assert twin.state.is_exhausted is True and twin.state.exhausted_ticks == carried
    # Deterministic continuation after the cross-reset return: the live session
    # and a fresh session loaded from its save agree for several decisions.
    for _ in range(5):
        session.step(force_step=True)
        clone.step(force_step=True)
        assert _without_latency(saved_state(session)) == _without_latency(saved_state(clone))

    # Re-archive and re-return the same carried episode.
    again = session.dispatch_command(dict(command='archive_mochling',
                                          mochling_id=descendant.id))
    assert again.get('status') == 'ok', again
    record = session.runtime.archive[descendant.id]['record']['physical']
    assert record['is_exhausted'] is True
    assert record['exhausted_ticks'] >= carried
    # The archive validator runs on LOAD, so a save of the re-archived carried
    # episode must also load into a fresh, younger world.
    path2 = tmp_path / 'rearchived.json'
    saved2 = session.dispatch_command(dict(command='save_world', filepath=str(path2)))
    assert saved2.get('status') == 'ok', saved2
    clone2 = PopulationSession(seed=11, count=2, habitat_profile='layered_habitat',
                               family_demo=True)
    loaded2 = clone2.dispatch_command(dict(command='load_world', filepath=str(path2)))
    assert loaded2.get('status') == 'ok', loaded2
    archived_twin = clone2.runtime.archive[descendant.id]['record']['physical']
    assert archived_twin['is_exhausted'] is True
    assert archived_twin['exhausted_ticks'] >= carried
    assert clone2.habitat.tick < archived_twin['exhausted_ticks'], \
        'the load must work even though the counter exceeds the new world tick'
    once_more = session.dispatch_command(dict(command='restore_mochling',
                                              mochling_id=descendant.id))
    assert once_more.get('status') == 'ok', once_more


def test_historical_save_without_day_cycle_clears_live_exhaustion(tmp_path):
    """Loading an old save into an exhausted session must not inherit the gate."""
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True, care_profile=CARE_PROFILE_COZY_V2)
    session.set_paused(True)
    actor = session.actors[0]
    actor.state.position = Vec2D(15.0, 10.0)
    actor.state.body_state = BodyState(energy=0.005, hunger=0.6, fatigue=0.5, curiosity=0.5)
    session.step(force_step=True)
    session.step(force_step=True)
    assert actor.state.is_exhausted
    # The historical fixture carries a legacy profile and no day_cycle block.
    result = session.dispatch_command(dict(command='load_world', filepath=str(
        ROOT / 'artifacts/family-demo-20261022/newborn-family.json')))
    assert result.get('status') == 'ok', result
    assert session.runtime.family.care_profile == CARE_PROFILE_LEGACY
    assert all(not a.state.is_exhausted and a.state.exhausted_ticks == 0
               for a in session.actors)
    for _ in range(3):
        session.step(force_step=True)
        for a in session.actors:
            assert not a.state.is_exhausted


def test_recovered_from_exhaustion_is_derived_from_the_audit_not_from_energy():
    """The panel's release transition is authoritative, not a low energy number."""
    from mochi.terrarium.session import build_mochling_state_view
    runtime = _exhausted_runtime(energy=0.005)
    actor = _enter_exhaustion(runtime)
    view = build_mochling_state_view(runtime.habitat, actor.state, actor.cognition)
    assert view.is_exhausted is True
    assert view.recovered_from_exhaustion is False
    # Low energy, never exhausted: not a recovery.
    plain = _runtime()
    plain_actor = plain.actors[0]
    plain_actor.state.body_state = BodyState(energy=0.02, hunger=0.6, fatigue=0.0, curiosity=0.5)
    plain.step()
    plain_view = build_mochling_state_view(plain.habitat, plain_actor.state,
                                           plain_actor.cognition)
    assert plain_view.is_exhausted is False
    assert plain_view.recovered_from_exhaustion is False
    # A player rescue releases the body: this exact frame is a release transition.
    actor.state.body_state = BodyState(energy=0.45, hunger=0.2, fatigue=0.0, curiosity=0.5)
    runtime.step()
    released = build_mochling_state_view(runtime.habitat, actor.state, actor.cognition)
    assert released.is_exhausted is False
    assert released.recovered_from_exhaustion is True
    runtime.step()
    later = build_mochling_state_view(runtime.habitat, actor.state, actor.cognition)
    assert later.recovered_from_exhaustion is False, "the release label lasts one decision"
    assert later.is_exhausted is False
