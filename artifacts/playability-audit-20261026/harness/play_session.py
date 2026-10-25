"""Real playthrough: fresh family demo, real CPU controllers, player-visible stream.

Prints a per-decision, player-visible timeline (what the client would receive)
for a fresh seed-42 family world, then reports what the player could understand.
"""
import json
import time
from pathlib import Path

from mochi.terrarium.population_session import PopulationSession

OUT = Path('/tmp/mochi-audit')
OUT.mkdir(parents=True, exist_ok=True)


def snapshot(session):
    ws = session.get_world_state()
    rows = []
    for env in ws.mochlings:
        s = env.state
        rows.append(dict(
            id=env.id, name=env.name,
            x=round(s.position['x'], 2), y=round(s.position['y'], 2),
            proposal=f"{s.action['verb']}->{s.action['target_id']}",
            status=s.action_status, source=s.execution_source,
            executed=(s.executed_action or {}).get('verb'),
            energy=round(s.body['energy'], 3), hunger=round(s.body['hunger'], 3),
            fatigue=round(s.body['fatigue'], 3), curiosity=round(s.body['curiosity'], 3),
            sleeping=s.is_sleeping, resting=s.is_resting, rest_ticks=s.rest_ticks,
            memories=s.memory_bank_count, motor=s.motor_mode,
            lineage=(env.lineage or {}).get('stage'),
        ))
    return dict(tick=ws.tick, sim_time=ws.sim_time, paused=ws.is_paused,
                night=ws.day_cycle.is_night if ws.day_cycle else None,
                illumination=round(ws.day_cycle.illumination, 2) if ws.day_cycle else None,
                actors=rows,
                family_stage=(ws.family or {}).get('stage'),
                family_pending=bool((ws.family or {}).get('pending')),
                care=[dict(id=c['mochling_id'], can_feed=c['can_feed'], reason=c['reason'],
                           cue=c['cue'], rest=c['rest']) for c in (ws.care or {}).get('actors', [])])


def cmd(session, seq, name, **fields):
    seq += 1
    ack = session.dispatch_command(dict(command=name, player_seq=seq, **fields))
    return seq, ack


def main():
    started = time.perf_counter()
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True)
    print('initial:', json.dumps(snapshot(session)['actors'], indent=1))
    seq = session.last_applied_player_seq

    # Player action 1: pause, then step twice (both founders approach/eat berries).
    seq, ack = cmd(session, seq, 'pause')
    print('pause ack', ack['status'])
    for _ in range(2):
        seq, ack = cmd(session, seq, 'step')
        print('step', json.dumps(snapshot(session)['actors']))
    print('family view before pair:', json.dumps(session.get_world_state().family, indent=1))

    seq, ack = cmd(session, seq, 'pair_mochlings', parent_a='mochi-1', parent_b='mochi-2')
    print('pair ack:', json.dumps(ack, indent=1))
    for i in range(22):
        seq, ack = cmd(session, seq, 'step')
        snap = snapshot(session)
        if i % 5 == 0 or snap['family_stage']:
            print(i, json.dumps(snap['actors']), 'stage=', snap['family_stage'])

    print('=== unattended run, 200 decisions, player does nothing ===')
    timeline = []
    for i in range(200):
        session.step(force_step=True)
        snap = snapshot(session)
        timeline.append(snap)
        if i % 10 == 0:
            print(i, f"t={snap['sim_time']:.1f}", 'night' if snap['night'] else 'day',
                  json.dumps([{k: a[k] for k in ('id', 'name', 'proposal', 'status', 'executed',
                                                 'energy', 'fatigue', 'sleeping', 'resting')}
                              for a in snap['actors']]))
    (OUT / 'unattended-timeline.json').write_text(json.dumps(timeline, indent=1))

    # Summaries a player would care about.
    verbs = {}
    statuses = {}
    divergence = 0
    for snap in timeline:
        for a in snap['actors']:
            prop = a['proposal'].split('->')[0]
            verbs[prop] = verbs.get(prop, 0) + 1
            statuses[a['status']] = statuses.get(a['status'], 0) + 1
            if a['source'] != 'controller':
                divergence += 1
    print('proposed verbs:', verbs)
    print('execution statuses:', statuses)
    print('non-controller executions:', divergence)
    print('final:', json.dumps(snapshot(session)['actors'], indent=1))
    print('sleep episodes:', [a.state.sleep_episode_count for a in session.actors],
          'consolidations:', [a.cognition.sleep_consolidation_count for a in session.actors])
    print('elapsed', time.perf_counter() - started)


if __name__ == '__main__':
    main()
