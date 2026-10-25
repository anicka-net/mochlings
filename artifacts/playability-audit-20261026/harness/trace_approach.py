"""Trace what the player sees when a 'successful' APPROACH produces no travel."""
import json
from pathlib import Path

from mochi.terrarium.population_session import PopulationSession

OUT = Path('/tmp/mochi-audit')


def cmd(session, seq, name, **fields):
    seq += 1
    ack = session.dispatch_command(dict(command=name, player_seq=seq, **fields))
    assert ack['status'] == 'ok', (name, ack)
    return seq


def main():
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True)
    seq = session.last_applied_player_seq
    seq = cmd(session, seq, 'pause')
    for _ in range(2):
        seq = cmd(session, seq, 'step')
    seq = cmd(session, seq, 'pair_mochlings', parent_a='mochi-1', parent_b='mochi-2')
    for _ in range(22):
        seq = cmd(session, seq, 'step')

    trace = []
    for i in range(200):
        session.step(force_step=True)
        rows = []
        for actor in session.actors:
            st = actor.state
            tgt = st.motor_target_id
            entity = session.habitat.entities.get(tgt) if tgt else None
            rows.append(dict(
                id=actor.id, x=round(st.position.x, 3), y=round(st.position.y, 3),
                motor=st.motor_mode, target=tgt,
                target_pos=(round(entity.position.x, 2), round(entity.position.y, 2)) if entity else None,
                target_dist=round(st.position.distance_to(entity.position), 3) if entity else None,
                waypoints=[(round(p.x, 2), round(p.y, 2)) for _, p in st.current_waypoints],
                wp_idx=st.current_waypoint_idx,
                vel=(round(st.motor_velocity.x, 2), round(st.motor_velocity.y, 2)),
                proposal=f"{st.working_state.last_action}",
                status=session.runtime.last_step_audits[actor.id]['executed_action']['status'],
                executed=session.runtime.last_step_audits[actor.id]['executed_action']['verb'],
                source=session.runtime.last_step_audits[actor.id]['executed_action']['source'],
                energy=round(st.body_state.energy, 3),
            ))
        trace.append(dict(i=i, tick=session.habitat.tick, rows=rows))
    (OUT / 'approach-trace.json').write_text(json.dumps(trace, indent=1))
    for row in trace:
        c = [r for r in row['rows'] if r['id'] == 'mochi-3'][0]
        if 100 <= row['i'] <= 140:
            print(row['i'], c['x'], c['y'], c['executed'], c['status'], 'tgt', c['target'],
                  c['target_pos'], 'dist', c['target_dist'], 'wp', c['waypoints'], 'idx', c['wp_idx'],
                  'vel', c['vel'])


if __name__ == '__main__':
    main()
