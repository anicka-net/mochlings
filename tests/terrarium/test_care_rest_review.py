"""Integration review: physical rest must be reproducible and save states coherent."""
import copy

import pytest
from mochi.actions.schema import Action, ActionVerb
from mochi.core.physiology import BodyState
from tests.terrarium.test_family_transport import saved_state
from tests.terrarium.test_population import scripted_population


def test_rest_audit_records_the_world_pacing_rule():
    runtime = scripted_population(Action(ActionVerb.APPROACH, 'red_berry'))
    runtime.family.care_profile = 'cozy-v1'
    runtime.actors[0].state.body_state = BodyState(fatigue=.95)
    audit = runtime.step()['mochi-1']
    assert audit['proposed_action']['verb'] == 'approach'
    assert audit['executed_action']['verb'] == 'wait'
    assert audit['executed_action']['source'] == 'physiology'
    assert audit['world_state']['configuration']['care_profile'] == 'cozy-v1'
    assert audit['world_state']['configuration']['expense_scale'] == .25
    assert audit['outcome']['memory_written'] is None


def test_incoherent_rest_flags_reject_before_any_live_mutation():
    from mochi.terrarium.population_session import PopulationSession
    from mochi.terrarium.population_persistence import PopulationSaveManager
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat', family_demo=True)
    baseline = saved_state(session)
    variants = []
    legacy_active = copy.deepcopy(baseline)
    legacy_active['family']['scenario']['care_profile'] = 'legacy'
    legacy_active['day_cycle'].update(is_resting=True, rest_ticks=0)
    variants.append(legacy_active)
    primary_inactive = copy.deepcopy(baseline)
    primary_inactive['day_cycle'].update(is_resting=False, rest_ticks=3)
    variants.append(primary_inactive)
    secondary_inactive = copy.deepcopy(baseline)
    secondary_inactive['population']['actors'][0]['physical'].update(is_resting=False, rest_ticks=3)
    variants.append(secondary_inactive)
    for corrupted in variants:
        with pytest.raises(ValueError):
            PopulationSaveManager.restore_population(corrupted, session.runtime, checkpoint_path=session.checkpoint_path)
        assert saved_state(session) == baseline
