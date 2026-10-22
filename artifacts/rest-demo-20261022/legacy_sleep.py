"""180 simulated seconds diagnosing legacy sleep eligibility, NOT an autonomy test.

The caretaker moves existing berries and its hand using normal player commands,
then clicks hand_feed. This is an engineering play-loop/save test, not a human
playtest or evidence of learned self-maintenance. No new food is spawned.
"""
import json
import time
from pathlib import Path

from mochi.terrarium.population_session import PopulationSession

ROOT = Path(__file__).resolve().parents[2]


def run():
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat', family_demo=True)
    session.dispatch_command(dict(command='load_world', filepath=str(
        ROOT / 'artifacts/family-demo-20261022/newborn-family.json')))
    seq = session.last_applied_player_seq
    commands = []

    def command(name, **fields):
        nonlocal seq
        seq += 1
        payload = dict(command=name, player_seq=seq, **fields)
        ack = session.dispatch_command(payload)
        assert ack['status'] == 'ok', (payload, ack)
        commands.append(payload)
        return ack

    stats = {a.id: dict(hand_feeds=0, neural_meals=0, minimum_energy=1., night_ticks=0, night_nest_ticks=0, night_nest_wait_ticks=0, max_sleep_ticks=0) for a in session.actors}
    start = time.perf_counter()
    for step in range(450):
        for actor in session.actors:
            if actor.state.body_state.energy >= .45:
                continue
            candidates = [e for e in session.habitat.entities.values() if e.affordances.is_edible]
            if not candidates:
                continue
            food = min(candidates, key=lambda e: (e.position.distance_to(actor.state.position), e.id))
            pos = actor.state.position
            command('move_object', entity_id=food.id, x=pos.x + .5, y=pos.y)
            command('move_hand', x=pos.x, y=pos.y)
            ack = command('hand_feed', entity_id=food.id, mochling_id=actor.id)
            assert ack['event']['source'] == 'caretaker'
            stats[actor.id]['hand_feeds'] += 1
        session.step(force_step=True)
        for actor in session.actors:
            row = stats[actor.id]
            row['minimum_energy'] = min(row['minimum_energy'], actor.state.body_state.energy)
            from mochi.terrarium.day_cycle import is_night
            from mochi.actions.schema import ActionVerb
            night = is_night(session.simulation_time, session.habitat.day_length)
            row['night_ticks'] += int(night)
            row['night_nest_ticks'] += int(night and session.habitat.is_in_nest(actor.state))
            row['night_nest_wait_ticks'] += int(night and session.habitat.is_in_nest(actor.state) and session.runtime.last_step_audits[actor.id]['executed_action']['verb'] == 'wait')
            row['max_sleep_ticks'] = max(row['max_sleep_ticks'], actor.state.sleep_ticks)

            row['neural_meals'] += int(session.runtime.last_step_audits[actor.id]['outcome']['nutrition_gained'] > 0)
        if step == 224:
            path = '/tmp/mochi-rest-20261022/midpoint-family.json'
            command('save_world', filepath=path)
            from tests.terrarium.test_family_transport import saved_state
            before = saved_state(session)
            command('load_world', filepath=path)
            assert saved_state(session) == before
            seq = session.last_applied_player_seq
    for actor in session.actors:
        row = stats[actor.id]
        row.update(end_body=actor.state.body_state.to_dict(), memory_count=len(actor.cognition.memory_bank),
                   sleep_episodes=actor.state.sleep_episode_count)
        assert row['minimum_energy'] > 0
        assert row['memory_count'] <= 50
    assert len(session.habitat.care_events) <= 24
    result = dict(seed=42, simulated_seconds=180, world_steps=450,
                  elapsed_seconds=time.perf_counter() - start, actors=stats,
                  caretaker_commands=len(commands), active_entities=len(session.habitat.entities),
                  regrowth_queue=len(session.habitat.replenishment_queue),
                  retained_care_events=len(session.habitat.care_events),
                  midpoint_save_reload_equal=True, autonomous_care_accepted=False,
                  human_ten_minute_playtest=False, scenario='scripted caretaker moves existing food; real neural controllers unchanged')
    print(json.dumps(result, indent=2), flush=True)
    Path('/tmp/mochi-rest-20261022/caretaker-commands.json').write_text(json.dumps(commands, indent=2))


if __name__ == '__main__':
    run()
