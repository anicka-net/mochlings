"""Cozy rest is authored physiology; fixture overrides are not learned behavior."""
import json
from pathlib import Path

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState, PhysiologyEngine
from tests.terrarium.test_population import scripted_population
from tests.terrarium.test_family_transport import saved_state

ROOT = Path(__file__).resolve().parents[2]


def test_expense_scaling_preserves_full_food_benefit_and_default_baseline():
    engine = PhysiologyEngine()
    body = BodyState(energy=.2, hunger=.8, fatigue=.5, curiosity=.6)
    for verb in ActionVerb:
        normal, _ = engine.step(body, verb.value, nutrition_gained=.4)
        explicit, _ = engine.step(body, verb.value, nutrition_gained=.4, expense_scale=1.)
        assert normal == explicit
        cozy, _ = engine.step(body, verb.value, nutrition_gained=.4, expense_scale=.25)
        assert cozy.energy == pytest.approx(body.energy + .4 - (body.energy + .4 - normal.energy) * .25)
        assert cozy.hunger == pytest.approx(body.hunger - .6 + .005 * 1.5 * .25)
        assert cozy.fatigue == normal.fatigue and cozy.curiosity == normal.curiosity
    for scale in (0, -1, 2, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            engine.step(body, 'wait', expense_scale=scale)


def test_body_rest_holds_minimum_duration_and_never_credits_the_brain():
    runtime = scripted_population(Action(ActionVerb.APPROACH, 'red_berry'))
    runtime.family.care_profile = 'cozy-v1'
    a, b = runtime.actors
    a.state.body_state = BodyState(fatigue=.95)
    b.state.body_state = BodyState(fatigue=0)
    start = a.state.position
    for index in range(25):
        audit = runtime.step()[a.id]
        assert audit['proposed_action']['verb'] == 'approach'
        assert audit['executed_action']['verb'] == 'wait'
        assert audit['executed_action']['status'] == 'physiological_rest'
        assert audit['executed_action']['source'] == 'physiology'
        assert audit['outcome']['memory_written'] is None
        assert audit['outcome']['reward'] == audit['outcome']['nutrition_gained'] == 0
        assert a.state.is_resting and a.state.rest_ticks == index + 1
        assert a.state.position == start and a.state.motor_velocity.norm() == 0
        assert len(a.cognition.memory_bank) == 0
    assert not b.state.is_resting  # physically independent
    assert a.state.body_state.fatigue == 0
    audit = runtime.step()[a.id]
    assert not a.state.is_resting and a.state.rest_ticks == 0
    assert audit['executed_action']['source'] == 'controller'
    assert len(a.cognition.brain.observations) == 26  # inference was never fabricated/skipped


def test_hysteresis_waits_for_actual_fatigue_recovery_after_minimum():
    runtime = scripted_population(Action(ActionVerb.APPROACH, 'red_berry'))
    runtime.family.care_profile = 'cozy-v1'
    a = runtime.actors[0]
    a.state.position = Vec2D(15, 10)  # explicit fixture outside nest
    a.state.body_state = BodyState(fatigue=.95)
    a.state.physiology.fatigue_recovery = .001  # deliberately slow fixture
    for _ in range(26):
        runtime.step()
    assert a.state.is_resting and a.state.rest_ticks == 26
    assert a.state.body_state.fatigue > .25
    a.state.body_state = BodyState(fatigue=.25)
    runtime.step()
    assert not a.state.is_resting and a.state.rest_ticks == 0


def test_daytime_rest_is_not_sleep_and_legacy_has_no_fatigue_gate():
    # The fatigue reflex is a cozy-family body gate: legacy has none, cozy-v1 and
    # its successor cozy-v2 both keep it.
    for profile in ('legacy', 'cozy-v1', 'cozy-v2'):
        rest_enabled = profile != 'legacy'
        runtime = scripted_population(Action(ActionVerb.LOOK, 'red_berry'))
        runtime.family.care_profile = profile
        actor = runtime.actors[0]
        actor.state.body_state = BodyState(fatigue=.95)
        audit = runtime.step()[actor.id]
        assert actor.state.is_resting == rest_enabled
        assert not actor.state.is_exhausted
        assert not actor.state.is_sleeping
        assert actor.cognition.sleep_consolidation_count == 0
        assert audit['executed_action']['source'] == ('physiology' if rest_enabled else 'controller')


def test_original_saved_newborn_stays_legacy_and_matches_twelve_recorded_decisions():
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat', family_demo=True)
    # A fresh family demo selects the successor profile; the historical save
    # below must still restore its OWN recorded profile rather than upgrade.
    assert session.runtime.family.care_profile == 'cozy-v2'
    session.dispatch_command(dict(command='load_world', filepath=str(
        ROOT / 'artifacts/family-demo-20261022/newborn-family.json')))
    assert session.runtime.family.care_profile == 'legacy'
    expected = json.loads((ROOT / 'artifacts/care-demo-20261022/newborn-replay.json').read_text())['records']
    for row in expected:
        session.step(force_step=True)
        actor = session.actors[-1]
        audit = session.runtime.last_step_audits[actor.id]
        assert audit['proposed_action'] == row['proposed_action']
        assert {k: audit['executed_action'][k] for k in row['executed_action']} == row['executed_action']
        assert audit['model_inputs']['selection_telemetry'] == row['selection']
        assert audit['model_inputs']['encoded_sensory_batch']['slot_to_entity_id'][0] == row['slots']
        assert actor.state.body_state.to_dict() == row['body_after']
        assert not actor.state.is_resting


def test_primary_and_secondary_mid_sleep_save_continue_once_and_reset(tmp_path):
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat', family_demo=True)
    session.set_paused(True)
    # Explicit physical fixture to exercise the sleep boundary with ACTUAL brains.
    session.habitat.sim_clock = session.simulation_time = 110
    for actor in session.actors:
        actor.state.position = Vec2D(25, 12.2)  # outside nest, no teleport in product
        actor.state.body_state = BodyState(energy=.8, hunger=.2, fatigue=.95)
    for _ in range(24):
        session.step(force_step=True)
    assert all(a.state.is_resting and a.state.rest_ticks == a.state.sleep_ticks == 24 for a in session.actors)
    assert all(a.cognition.sleep_consolidation_count == 0 for a in session.actors)
    path = tmp_path / 'sleep24.json'
    session.dispatch_command(dict(command='save_world', filepath=str(path)))
    clone = PopulationSession(seed=77, count=2, habitat_profile='layered_habitat', family_demo=True)
    clone.dispatch_command(dict(command='load_world', filepath=str(path)))

    def without_latency(value):
        if isinstance(value, dict):
            return {k: without_latency(v) for k,v in value.items() if k != 'last_decision_latency_ms'}
        if isinstance(value, list):
            return [without_latency(v) for v in value]
        return value

    for _ in range(3):
        session.step(force_step=True)
        clone.step(force_step=True)
        assert without_latency(saved_state(session)) == without_latency(saved_state(clone))
    assert all(a.cognition.sleep_consolidation_count == 1 for a in session.actors)
    assert all(a.state.sleep_episode_count == 1 for a in session.actors)
    assert all(not a.state.is_resting and a.state.rest_ticks == 0 for a in session.actors)
    session.reset_world(seed=42)
    assert session.runtime.family.care_profile == 'cozy-v2'
    assert all(not a.state.is_resting and a.state.rest_ticks == 0 for a in session.actors)
