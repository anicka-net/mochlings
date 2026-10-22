"""Player feeding consumes resources without impersonating the learned controller."""
import copy
from pathlib import Path

import pytest

from mochi.core.geometry import Vec2D
from mochi.terrarium.protocol import HandFeedCommand, parse_player_command


def test_hand_feed_schema_rejects_body_overrides_and_bad_ids():
    data = dict(command='hand_feed', entity_id='berry', mochling_id='mochi-3', player_seq=9)
    assert parse_player_command(data) == HandFeedCommand('berry', 'mochi-3', 9)
    for patch in ({'entity_id': None}, {'entity_id': ''}, {'entity_id': 4},
                  {'mochling_id': ''}, {'mochling_id': 7}, {'energy': 1},
                  {'player_seq': True}, {'player_seq': -1}, {'player_seq': 2.5},
                  {'player_seq': '7'}):
        with pytest.raises(ValueError):
            parse_player_command(dict(data, **patch))
    with pytest.raises(ValueError):
        HandFeedCommand(None)


def test_real_newborn_can_be_hand_fed_without_a_neural_meal_or_memory(tmp_path):
    from mochi.terrarium.population_session import PopulationSession
    from tests.terrarium.test_family_transport import saved_state

    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat', family_demo=True)
    save = Path(__file__).resolve().parents[2] / 'artifacts/family-demo-20261022/newborn-family.json'
    session.dispatch_command(dict(command='load_world', filepath=str(save)))
    child = session.actors[-1]
    pos = child.state.position
    food = session.dispatch_command(dict(command='spawn_object', kind='food', shape='circle', color='red',
                                        x=pos.x + .5, y=pos.y))['entity_id']
    command = dict(command='hand_feed', entity_id=food, mochling_id=child.id, player_seq=100)
    before = saved_state(session)
    assert session.dispatch_command(command)['status'] == 'error'  # hand still distant
    assert saved_state(session) == before
    session.dispatch_command(dict(command='move_hand', x=pos.x, y=pos.y))
    # Invalid actor/food attempts must leave body, RNG, sequence and world intact.
    before = saved_state(session)
    for patch in ({'mochling_id': 'absent'}, {'entity_id': 'nest'}, {'entity_id': 'absent'}):
        assert session.dispatch_command(dict(command, **patch))['status'] == 'error'
        assert saved_state(session) == before
    parents = [a.state.body_state for a in session.actors[:2]]
    before_body = child.state.body_state
    ack = session.dispatch_command(command)
    assert ack['status'] == 'ok' and ack['event']['source'] == 'caretaker'
    assert ack['event']['body_before'] == before_body.to_dict()
    assert child.state.body_state.energy == pytest.approx(before_body.energy + .4)
    assert child.state.body_state.hunger == pytest.approx(before_body.hunger - .6)
    assert [a.state.body_state for a in session.actors[:2]] == parents
    assert food not in session.habitat.entities
    assert len(session.habitat.replenishment_queue) == len(before['replenishment_queue']) + 1
    assert session.habitat.tick == before['tick']
    assert child.cognition.action_event_seq == len(child.cognition.memory_bank) == 0
    assert child.cognition.brain.context.token_ids == [] and not child.cognition.decision_history
    fed = saved_state(session)
    assert session.dispatch_command(command)['status'] == 'stale'
    assert saved_state(session) == fed
    view = session.get_world_state().to_dict()
    assert view['care']['events'][-1] == ack['event']
    path = tmp_path / 'fed.json'
    session.dispatch_command(dict(command='save_world', filepath=str(path)))
    session.dispatch_command(dict(command='load_world', filepath=str(path)))
    assert saved_state(session) == fed
    # Malformed event data is rejected atomically; old saves clear destination history.
    from mochi.terrarium.population_persistence import PopulationSaveManager
    corrupt = copy.deepcopy(fed)
    corrupt['care_events'][0]['body_after']['energy'] = float('nan')
    with pytest.raises(ValueError):
        PopulationSaveManager.restore_population(corrupt, session.runtime, checkpoint_path=session.checkpoint_path)
    assert saved_state(session) == fed
    legacy = copy.deepcopy(fed)
    legacy.pop('care_events')
    PopulationSaveManager.restore_population(legacy, session.runtime, checkpoint_path=session.checkpoint_path)
    assert session.habitat.care_events == []
    session.reset_world(seed=42)
    assert session.habitat.care_events == []


def test_hand_feed_single_actor_range_fullness_and_bounded_events():
    from mochi.terrarium.care import hand_feed
    from mochi.terrarium.habitat import TerrariumHabitat
    from mochi.core.physiology import BodyState
    habitat = TerrariumHabitat(seed=42)
    actor = habitat.primary_creature
    habitat.caretaker_pos = actor.position
    for number in range(26):
        actor.body_state = BodyState(energy=.4, hunger=.8)
        food = habitat.spawn_entity(kind='food', shape='circle', color='red',
                                    x=actor.position.x + .5, y=actor.position.y)
        assert hand_feed(habitat, actor, 'mochi-1', food, number, regrow_at_origin=False)['status'] == 'ok'
    assert len(habitat.care_events) == 24
    assert habitat.care_events[0]['player_seq'] == 2
    actor.body_state = BodyState(energy=1, hunger=0)
    assert hand_feed(habitat, actor, 'mochi-1', food, 27, regrow_at_origin=False)['status'] == 'error'


def test_single_session_dispatch_and_snapshot_use_the_same_physical_care_path():
    from mochi.terrarium.session import TerrariumSession
    session = TerrariumSession(seed=42)
    pos = session.habitat.creature_pos
    session.dispatch_command(dict(command='move_hand', x=pos.x, y=pos.y))
    food = session.dispatch_command(dict(command='spawn_object', kind='food', shape='circle',
                                        color='red', x=pos.x + .5, y=pos.y))['entity_id']
    command = dict(command='hand_feed', entity_id=food, player_seq=10)
    assert session.dispatch_command(dict(command, mochling_id='absent'))['status'] == 'error'
    assert session.dispatch_command(command)['status'] == 'ok'
    assert session.dispatch_command(command)['status'] == 'stale'
    assert session.get_world_state().care['events'][-1]['mochling_id'] == 'mochi-1'


def test_paused_hand_motion_publishes_readiness_before_the_player_can_feed():
    import json
    import socket
    from mochi.terrarium.session import TerrariumSession
    from mochi.terrarium.server import TerrariumServer

    session = TerrariumSession(seed=42)
    session.set_paused(True)
    pos = session.habitat.creature_pos
    food = session.habitat.spawn_entity(kind='food', shape='circle', color='red', x=pos.x + .5, y=pos.y)
    session.habitat.caretaker_pos = Vec2D(20, 14)
    server = TerrariumServer(session, port=0)
    server.start()
    try:
        with socket.create_connection(('127.0.0.1', server.port), timeout=5) as sock:
            with sock.makefile('r') as frames:
                def until(predicate):
                    for _ in range(20):
                        value = json.loads(frames.readline())
                        if predicate(value):
                            return value
                    raise AssertionError('Expected world snapshot missing')
                initial = until(lambda f: f.get('type') == 'world_state')
                assert not initial['care']['actors'][0]['can_feed']
                sock.sendall((json.dumps(dict(command='move_hand', x=pos.x, y=pos.y, player_seq=1)) + '\n').encode())
                ready = until(lambda f: f.get('type') == 'world_state' and f['care']['actors'][0]['can_feed'])
                assert ready['tick'] == initial['tick']
                sock.sendall((json.dumps(dict(command='hand_feed', entity_id=food, player_seq=2)) + '\n').encode())
                fed = until(lambda f: f.get('type') == 'world_state' and f.get('care', {}).get('events'))
                assert fed['tick'] == initial['tick']
                assert fed['care']['events'][-1]['source'] == 'caretaker'
    finally:
        server.stop()
