"""Reversible collection and honest world-owned nesting ceremony."""
import copy
import json
from pathlib import Path

import pytest

from mochi.actions.schema import ActionStatus
from mochi.terrarium.population_persistence import PopulationSaveManager
from mochi.terrarium.population_session import PopulationSession
from tests.terrarium.test_family import make_eligible
from tests.terrarium.test_family_transport import saved_state


def family_with_child():
    session = PopulationSession(checkpoint_path=Path(__file__).resolve().parents[2] / 'checkpoints/grounding/childes_mvp011_bridge.pt', seed=42, count=2, habitat_profile='layered_habitat', family_demo=True, max_creatures=3)
    session.is_paused = True
    session.step(force_step=True)
    session.step(force_step=True)
    assert session.dispatch_command({'command': 'pair_mochlings', 'parent_a': 'mochi-1', 'parent_b': 'mochi-2'})['status'] == 'ok'
    for _ in range(20):
        session.step(force_step=True)
    assert len(session.actors) == 3
    return session


def command(session, verb, aid, seq=0):
    return session.dispatch_command({'command': verb, 'mochling_id': aid, 'player_seq': seq})


def test_real_archive_freezes_state_persists_and_returns_without_duplicate_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session = family_with_child()
    child = session.actors[1]
    assert len(child.cognition.memory_bank.engrams) > 0
    assert command(session, 'archive_mochling', child.id, 1)['status'] == 'ok'
    assert len(session.actors) == 2
    snapshot = copy.deepcopy(session.runtime.archive[child.id])
    autosave = json.loads(next((tmp_path / 'saves/collections').glob('*.json')).read_text())
    assert autosave['archive'][0] == snapshot
    assert 'weights' not in snapshot['record']['cognition']['brain']
    for _ in range(3):
        session.step(force_step=True)
    assert session.runtime.archive[child.id] == snapshot
    bundle = saved_state(session)
    # Loading dormant records validates lightweight shells and constructs no dormant brain.
    construct = PopulationSaveManager._construct_actor
    calls = []
    def tracked(record, runtime, checkpoint):
        calls.append(record['id'])
        return construct(record, runtime, checkpoint)
    monkeypatch.setattr(PopulationSaveManager, '_construct_actor', tracked)
    PopulationSaveManager.restore_population(bundle, session.runtime, checkpoint_path=session.checkpoint_path)
    assert calls == []
    assert session.runtime.archive[child.id] == snapshot
    assert command(session, 'restore_mochling', child.id, 2)['status'] == 'ok'
    assert calls == [child.id]
    returned = session.actors[-1]
    assert returned.name == child.name
    assert returned.state.body_state == child.state.body_state
    assert returned.life.to_dict() == child.life.to_dict()
    assert returned.cognition.brain.context.token_ids == child.cognition.brain.context.token_ids
    assert returned.cognition.brain.action_selector.rng.getstate() == child.cognition.brain.action_selector.rng.getstate()
    assert [e.to_dict() for e in returned.cognition.memory_bank.engrams] == [e.to_dict() for e in child.cognition.memory_bank.engrams]
    assert returned.state.motor_mode == 'stopped'
    assert returned.state.position == session.habitat.topology.settle_position(session.habitat.nest_pos)
    assert not session.runtime.archive
    assert len(list((tmp_path / 'saves/collections').glob('*.json'))) == 2
    assert command(session, 'restore_mochling', child.id)['status'] == 'error'
    assert command(session, 'archive_mochling', 'mochi-1')['status'] == 'error'


def test_archive_write_failure_and_corrupt_record_are_atomic(tmp_path, monkeypatch):
    import mochi.terrarium.collection as collection
    monkeypatch.chdir(tmp_path)
    session = family_with_child()
    baseline = saved_state(session)
    with monkeypatch.context() as patch:
        patch.setattr(collection.os, 'replace', lambda *args: (_ for _ in ()).throw(OSError('Disk full')))
        assert command(session, 'archive_mochling', 'mochi-3', 1)['status'] == 'error'
    assert saved_state(session) == baseline
    assert command(session, 'archive_mochling', 'mochi-3', 1)['status'] == 'ok'
    baseline = saved_state(session)
    for corrupt in ('identity', 'duplicate', 'genome', 'offset', 'missing_record'):
        bad = copy.deepcopy(baseline)
        entry = bad['archive'][0]
        if corrupt == 'identity':
            entry['record']['cognition']['brain']['checkpoint_identity']['sha256'] = '0' * 64
        elif corrupt == 'duplicate':
            entry['record']['id'] = 'mochi-1'
        elif corrupt == 'genome':
            entry['life']['generation'] = 99
        elif corrupt == 'offset':
            entry['record']['cognition']['time_since_last_cognition'] = -1
        else:
            entry.pop('record')
        with pytest.raises(ValueError):
            PopulationSaveManager.restore_population(bad, session.runtime, checkpoint_path=session.checkpoint_path)
        assert saved_state(session) == baseline


def test_archive_parent_allows_second_generation_and_collection_survives_reset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session = family_with_child()
    assert command(session, 'archive_mochling', 'mochi-2')['status'] == 'ok'
    child = session.actors[-1]
    # Explicit test fixture: adult, eligible bodies and elapsed cooldown.
    child.life.age_seconds = 60.0
    child.cognition.appearance.body_scale = 1.0
    make_eligible(session.runtime)
    session.runtime.family.cooldown_until_sim = session.habitat.sim_clock
    assert session.runtime.request_pair('mochi-1', 'mochi-3')['status'] == 'ok'
    assert command(session, 'restore_mochling', 'mochi-2')['status'] == 'error'
    for _ in range(20):
        session.step(force_step=True)
    assert session.actors[-1].id == 'mochi-4'
    assert session.actors[-1].life.generation == 2
    assert session.actors[-1].life.parent_ids == ('mochi-1', 'mochi-3')
    assert command(session, 'restore_mochling', 'mochi-2')['status'] == 'error'
    bundle = saved_state(session)
    PopulationSaveManager.restore_population(bundle, session.runtime, checkpoint_path=session.checkpoint_path)
    session.reset_world()
    assert [a.id for a in session.actors] == ['mochi-1', 'mochi-2']
    assert set(session.runtime.archive) == {'mochi-3', 'mochi-4'}
    assert session.runtime.family.next_actor_number == 5
    assert session.runtime.family.birth_counter == 2
    bundle = saved_state(session)
    PopulationSaveManager.restore_population(bundle, session.runtime, checkpoint_path=session.checkpoint_path)
    assert set(session.runtime.archive) == {'mochi-3', 'mochi-4'}


def test_ceremony_is_physical_pause_without_neural_credit_and_replays():
    session = PopulationSession(checkpoint_path=Path(__file__).resolve().parents[2] / 'checkpoints/grounding/childes_mvp011_bridge.pt', seed=42, count=2, habitat_profile='layered_habitat', family_demo=True)
    session.step(); session.step()
    assert session.runtime.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    positions = [copy.deepcopy(a.state.position) for a in session.actors]
    pending = session.runtime.family_view()['pending_birth']
    assert pending['ceremony'] and pending['progress'] == 0
    bundle = saved_state(session)
    audits = session.runtime.step()
    assert [a.state.position for a in session.actors] == positions
    for audit in audits.values():
        assert audit['executed_action']['source'] == 'family'
        assert audit['executed_action']['verb'] == 'wait'
        assert audit['outcome']['status'] == ActionStatus.FAMILY_CEREMONY.value
        assert audit['outcome']['memory_written'] is None
        assert audit['outcome']['deltas']['reward'] == 0
    expected = [a.state.body_state for a in session.actors]
    PopulationSaveManager.restore_population(bundle, session.runtime, checkpoint_path=session.checkpoint_path)
    session.runtime.step()
    assert [a.state.body_state for a in session.actors] == expected
    # Old pending saves remain the original unforced countdown.
    bundle['family']['pending'].pop('ceremony')
    PopulationSaveManager.restore_population(bundle, session.runtime, checkpoint_path=session.checkpoint_path)
    assert not session.runtime.family_view()['pending_birth']['ceremony']
    assert all(audit['executed_action']['source'] != 'family' for audit in session.runtime.step().values())
