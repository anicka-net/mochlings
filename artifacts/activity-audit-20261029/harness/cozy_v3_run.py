"""Re-run the five audit seeds through the real `cozy-v3` care profile.

The pacing_probe monkeypatched constants inside one experiment process. This run uses the
shipped profile path instead (`PopulationSession(..., care_profile='cozy-v3')`), so the numbers
here are the ones the opt-in profile actually produces. Compare with
pacing_probe.json['variants']['move+rec']: that probe configured the same two changes.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, '/tmp/wt-main')

from mochi.terrarium.day_cycle import CARE_PROFILE_COZY_V3, care_pacing
from mochi.terrarium.population_session import PopulationSession

OUT = Path('/tmp/wt-main/artifacts/activity-audit-20261029/cozy_v3.json')
SEEDS = (151, 152, 153, 154, 155)
DECISIONS = 1200
FOUNDERS = ('mochi-1', 'mochi-2')


def prepare(session):
    seq = session.last_applied_player_seq
    def cmd(name, **fields):
        nonlocal seq
        seq += 1
        ack = session.dispatch_command(dict(command=name, player_seq=seq, **fields))
        assert ack.get('status') == 'ok', (name, ack)
    cmd('pause')
    for _ in range(2):
        cmd('step')
    cmd('pair_mochlings', parent_a='mochi-1', parent_b='mochi-2')
    for _ in range(22):
        cmd('step')
    cmd('resume')


def run(seed):
    session = PopulationSession(seed=seed, count=2, habitat_profile='layered_habitat',
                                family_demo=True, care_profile=CARE_PROFILE_COZY_V3)
    assert session.runtime.family.care_profile == CARE_PROFILE_COZY_V3
    prepare(session)
    rows = []
    for _ in range(DECISIONS):
        session.step(force_step=True)
        for actor_id, audit in (session.runtime.last_step_audits or {}).items():
            state = next(a for a in session.actors if a.id == actor_id).state
            gates = audit.get('body_gates') or {}
            gate = 'exhaustion' if (gates.get('exhaustion') or {}).get('active') else (
                'fatigue_rest' if (gates.get('fatigue_rest') or {}).get('active') else None)
            rows.append({'seed': seed, 'actor': actor_id, 'child': actor_id not in FOUNDERS,
                         'gate': gate, 'source': audit.get('execution_source'),
                         'energy': state.body_state.energy,
                         'nutrition': (audit.get('outcome') or {}).get('nutrition_gained'),
                         'pos': (state.position.x, state.position.y),
                         'motor': state.motor_mode})
    return rows


def summarize(rows):
    by_actor = {}
    for row in rows:
        by_actor.setdefault((row['seed'], row['actor']), []).append(row)
    out = {}
    for (seed, actor_id), rs in by_actor.items():
        n = len(rs)
        exhausted = sum(1 for r in rs if r['gate'] == 'exhaustion')
        rest = sum(1 for r in rs if r['gate'] == 'fatigue_rest')
        moved = sum(1 for r in rs if r['motor'] in ('walking', 'retreating'))
        meals = sum(1 for r in rs if (r['nutrition'] or 0) > 0)
        distance = sum(((rs[i - 1]['pos'][0] - rs[i]['pos'][0]) ** 2
                        + (rs[i - 1]['pos'][1] - rs[i]['pos'][1]) ** 2) ** 0.5 for i in range(1, n))
        episodes = sum(1 for i, r in enumerate(rs)
                       if r['gate'] == 'exhaustion' and (i == 0 or rs[i - 1]['gate'] != 'exhaustion'))
        out[f'{seed}/{actor_id}'] = {
            'exhaustion_share': round(exhausted / n, 4), 'rest_share': round(rest / n, 4),
            'free_share': round(1 - (exhausted + rest) / n, 4),
            'moving_share': round(moved / n, 4), 'meals': meals, 'distance': round(distance, 2),
            'exhaustion_episodes': episodes, 'final_energy': round(rs[-1]['energy'], 3),
            'child': rs[0]['child'],
        }
    return out


result = {'profile': CARE_PROFILE_COZY_V3, 'pacing': care_pacing(CARE_PROFILE_COZY_V3),
          'seeds': list(SEEDS), 'decisions': DECISIONS, 'per_actor': {}}
all_rows = []
for seed in SEEDS:
    all_rows.extend(run(seed))
    print(f'seed {seed}: ok', flush=True)
summary = summarize(all_rows)
result['per_actor'] = summary
result['pooled'] = {'founder': {}, 'child': {}}
keys = ('exhaustion_share', 'rest_share', 'free_share', 'moving_share', 'meals', 'distance',
        'exhaustion_episodes')
for role in ('founder', 'child'):
    actors = [v for v in summary.values() if v['child'] == (role == 'child')]
    for key in keys:
        result['pooled'][role][key] = round(statistics.mean(a[key] for a in actors), 4)
probe = json.loads((OUT.parent / 'pacing_probe.json').read_text())
result['probe_move_plus_rec'] = probe['variants']['move+rec']['pooled']
OUT.write_text(json.dumps(result, indent=1, sort_keys=True))
print('founder', result['pooled']['founder'])
print('child  ', result['pooled']['child'])
print('probe move+rec:', {r: probe['variants']['move+rec']['pooled'][r] for r in ('founder', 'child')})
print('wrote', OUT)
