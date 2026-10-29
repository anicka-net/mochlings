"""Typed family commands and real-controller population transport integration."""
import copy
import json

import pytest

from mochi.terrarium.protocol import PairMochlingsCommand, WorldState, parse_player_command


def test_pair_command_accepts_only_parent_ids_and_sequence():
    data = {'command': 'pair_mochlings', 'parent_a': 'mochi-1', 'parent_b': 'mochi-2', 'player_seq': 7}
    command = parse_player_command(json.dumps(data))
    assert command == PairMochlingsCommand('mochi-1', 'mochi-2', 7)
    for patch in ({'parent_a': None}, {'parent_b': 2}, {'parent_a': ''},
                  {'parent_b': ' mochi-2'}, {'parent_b': 'mochi-1'},
                  {'player_seq': True}, {'player_seq': 7.2}, {'player_seq': '7'},
                  {'player_seq': -1}, {'genome': {}}, {'energy': 1},
                  {'mochling_id': 'mochi-1'}):
        with pytest.raises(ValueError):
            parse_player_command(dict(data, **patch))


def test_optional_family_snapshot_fields_round_trip_without_changing_legacy():
    from pathlib import Path
    fixture = Path(__file__).resolve().parents[2] / 'terrarium/fixtures/population_state.json'
    frame = json.loads(fixture.read_text())
    frame['family'] = {'pairs': [], 'events': [], 'count': 2, 'cap': 3, 'pending_birth': None}
    frame['mochlings'][0]['lineage'] = {'parent_ids': [], 'generation': 0, 'stage': 'adult'}
    parsed = WorldState.from_dict(copy.deepcopy(frame)).to_dict()
    assert parsed['family'] == frame['family']
    assert parsed['mochlings'][0]['lineage'] == frame['mochlings'][0]['lineage']
    frame.pop('family')
    parsed = WorldState.from_dict(frame)
    assert 'family' not in parsed.to_dict()


@pytest.fixture
def family_session():
    from mochi.terrarium.population_session import PopulationSession
    return PopulationSession(seed=42, count=2, habitat_profile='layered_habitat', family_demo=True)


def saved_state(session):
    from mochi.terrarium.population_persistence import PopulationSaveManager
    bundle = PopulationSaveManager.save_to_dict(
        session.runtime, seed=session.seed, simulation_time=session.simulation_time,
        is_paused=session.is_paused, speed_multiplier=session.speed_multiplier,
        last_applied_player_seq=session.last_applied_player_seq)
    bundle.pop('timestamp')
    return bundle


def test_initial_meals_make_pairing_reachable_and_pending_save_resumes(family_session, tmp_path):
    from mochi.terrarium.population_session import PopulationSession
    session = family_session
    # Prepared spatial scenario, actual unmodified learned decisions: no body,
    # motor, action, or model-output override makes these meals happen.
    for _ in range(2):
        session.step()
    assert session.runtime.family_view()['pairs'][0]['ready']
    command = {'command': 'pair_mochlings', 'parent_a': 'mochi-2', 'parent_b': 'mochi-1', 'player_seq': 7}
    accepted = session.dispatch_command(command)
    assert accepted['status'] == 'ok'
    assert session.dispatch_command(command)['status'] == 'stale'
    for _ in range(7):
        session.step()
    path = tmp_path / 'pending.json'
    session.dispatch_command({'command': 'save_world', 'filepath': str(path)})
    restored = PopulationSession(seed=999, count=2, habitat_profile='layered_habitat')
    restored.dispatch_command({'command': 'load_world', 'filepath': str(path)})
    for _ in range(13):
        session.step()
        restored.step()
    child = session.actors[-1]
    assert child.life.parent_ids == ('mochi-2', 'mochi-1')
    assert child.life.age_seconds == 0
    assert child.cognition.action_event_seq == len(child.cognition.memory_bank) == 0
    assert child.cognition.brain.context.token_ids == []
    assert len(session.actors) == len(restored.actors) == 3
    assert session.habitat.is_in_nest(child.state)
    for _ in range(4):
        session.step()
        restored.step()
    first, second = saved_state(session), saved_state(restored)
    def normalize(value):
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items() if k != 'last_decision_latency_ms'}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        return value
    assert normalize(first) == normalize(second)
    assert len([e for e in session.runtime.family.events if e['kind'] == 'birth']) == 1
    assert session.dispatch_command(command)['status'] == 'stale'
    session.reset_world(seed=42)
    assert len(session.actors) == 2
    assert not session.runtime.family.events and session.runtime.family.pending is None


def test_legacy_family_migration_survives_step_resave_reload_and_reset(family_session):
    from mochi.terrarium.population_persistence import PopulationSaveManager
    session = family_session
    old = saved_state(session)
    del old['family']
    old['creature']['appearance']['body_scale'] = .91
    old['population']['actors'][0]['cognition']['appearance']['body_scale'] = .88
    old['population']['actors'][0]['physical']['physiology']['base_metabolism'] = .007
    PopulationSaveManager.restore_population(old, session.runtime, checkpoint_path=session.checkpoint_path)
    session.step()
    assert session.actors[0].cognition.appearance.body_scale == .91
    assert session.actors[1].cognition.appearance.body_scale == .88
    assert session.actors[1].state.physiology.base_metabolism == .007
    lineage = session.get_world_state().mochlings[1].lineage
    assert lineage['traits']['metabolic_rate'] is None and not lineage['inheritance']
    migrated = saved_state(session)
    PopulationSaveManager.restore_population(migrated, session.runtime, checkpoint_path=session.checkpoint_path)
    assert session.actors[1].cognition.appearance.body_scale == .88
    legacy = saved_state(session)
    legacy['format_version'] = '1.4'
    legacy.pop('population')
    legacy.pop('family')
    meta = PopulationSaveManager.restore_population(legacy, session.runtime)
    session._apply_load_meta(meta)
    session.reset_world(seed=17)
    assert len(session.actors) == 1
    assert session.actors[0].cognition.appearance.body_scale == .91


def test_family_restore_rejects_primary_physiology_and_duplicate_pending_parents(family_session):
    from mochi.terrarium.population_persistence import PopulationSaveManager
    session = family_session
    original = saved_state(session)
    corrupt = copy.deepcopy(original)
    corrupt['habitat_configuration']['physiology']['base_metabolism'] = .1
    with pytest.raises(ValueError):
        PopulationSaveManager.restore_population(corrupt, session.runtime)
    assert saved_state(session) == original
    corrupt = copy.deepcopy(original)
    corrupt['family']['pending'] = {'id': 'birth-1', 'parent_ids': ['mochi-1', 'mochi-1'], 'due_at_sim': 8}
    with pytest.raises(ValueError):
        PopulationSaveManager.restore_population(corrupt, session.runtime)
    assert saved_state(session) == original


def test_inheritance_origin_and_checkpoint_provenance_are_validated(family_session):
    from mochi.terrarium.population_persistence import PopulationSaveManager
    session = family_session
    for _ in range(2):
        session.step()
    session.dispatch_command({'command': 'pair_mochlings', 'parent_a': 'mochi-1', 'parent_b': 'mochi-2'})
    session.set_paused(True)
    before = saved_state(session)
    session.step_physics(20)
    assert saved_state(session) == before  # pause ages nobody and delivers no birth
    for _ in range(20):
        session.step(force_step=True)
    before = saved_state(session)
    corrupt = copy.deepcopy(before)
    alleles = corrupt['family']['actor_records']['mochi-3']['genome']['metabolic_rate']
    alleles[1] = copy.deepcopy(alleles[0])
    # Keep physiology consistent with that forged same-parent genotype, so the
    # one-from-each-parent gate, rather than a numerical mismatch, must reject it.
    corrupt['population']['actors'][-1]['physical']['physiology']['base_metabolism'] = .005 * alleles[0]['value']
    with pytest.raises(ValueError, match='each parent'):
        PopulationSaveManager.restore_population(corrupt, session.runtime)
    assert saved_state(session) == before
    corrupt = copy.deepcopy(before)
    corrupt['family']['scenario']['ancestor_name'] = 'unrelated/model'
    with pytest.raises(ValueError, match='ancestor'):
        PopulationSaveManager.restore_population(corrupt, session.runtime)
    assert saved_state(session) == before
    portable = copy.deepcopy(before)
    portable['family']['scenario']['checkpoint_path'] = '/missing/on/this/machine.pt'
    meta = PopulationSaveManager.restore_population(portable, session.runtime,
                                                    checkpoint_path=session.checkpoint_path)
    session._apply_load_meta(meta)
    assert session.runtime.family.checkpoint_path == str(session.checkpoint_path)


def test_family_demo_cli_requires_two_founders():
    """`--family-demo` alone now starts two founders; an explicit other count still fails.

    The scenario is only meaningful with two founders. Requiring the player to type
    `--creatures 2` was the first thing a new player hit, so the flag now implies the
    count it needs, while an explicit `--creatures 1` or `3` is still refused rather
    than silently overridden.
    """
    from mochi.terrarium.cli import parse_args
    args = parse_args(['--offline', '--creatures', '2', '--family-demo'])
    assert args.family_demo and args.creatures == 2
    implied = parse_args(['--family-demo'])
    assert implied.family_demo and implied.creatures == 2
    assert parse_args([]).creatures == 1
    assert parse_args(['--creatures', '3']).creatures == 3
    with pytest.raises(SystemExit):
        parse_args(['--family-demo', '--creatures', '1'])
    with pytest.raises(SystemExit):
        parse_args(['--family-demo', '--creatures', '3'])
