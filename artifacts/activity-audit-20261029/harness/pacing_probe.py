"""Cheap decisive probe: does changing one authored pacing constant shorten the exhaustion freeze?

NOT a shipped change. This mutates pacing constants in the experiment process only, then re-runs
the same five audit seeds and reports the activity shares the playtest complained about. The
controller is the frozen mvp-0.11 checkpoint in every variant; only authored body/economy numbers
move. No learning, memory, reward or language semantics are touched.

Variants
--------
base      cozy-v2 unchanged (recomputed here so every variant shares one code path)
rec       EXHAUSTION_RECOVERY_ENERGY 0.0030 -> 0.0045   (net +0.00325/tick, episode ~77 ticks)
exit      EXHAUSTION_EXIT_ENERGY    0.25   -> 0.15     (net +0.00125/tick, episode ~120 ticks)
move      movement_energy_cost      0.02   -> 0.012    (active burn 0.00625 -> 0.00425/tick)
move+rec  movement and recovery changes together
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, '/tmp/wt-main')

import mochi.terrarium.population as pop
from mochi.terrarium.population_session import PopulationSession

OUT = Path('/tmp/wt-main/artifacts/activity-audit-20261029/pacing_probe.json')
SEEDS = (151, 152, 153, 154, 155)
DECISIONS = 1200
FOUNDERS = ('mochi-1', 'mochi-2')

BASE_RECOVERY = 0.0030
BASE_EXIT = 0.25
BASE_MOVEMENT = 0.02

VARIANT_SETTINGS = {
    'base':      dict(recovery=BASE_RECOVERY, exit=BASE_EXIT, movement=BASE_MOVEMENT),
    'rec':       dict(recovery=0.0045, exit=BASE_EXIT, movement=BASE_MOVEMENT),
    'exit':      dict(recovery=BASE_RECOVERY, exit=0.15, movement=BASE_MOVEMENT),
    'move':      dict(recovery=BASE_RECOVERY, exit=BASE_EXIT, movement=0.012),
    'move+rec':  dict(recovery=0.0045, exit=BASE_EXIT, movement=0.012),
}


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


def run(seed, settings):
    pop.EXHAUSTION_RECOVERY_ENERGY = settings['recovery']
    pop.EXHAUSTION_EXIT_ENERGY = settings['exit']
    session = PopulationSession(seed=seed, count=2, habitat_profile='layered_habitat', family_demo=True)
    for actor in session.actors:
        actor.state.physiology.movement_energy_cost = settings['movement']
    prepare(session)
    rows = []
    for _ in range(DECISIONS):
        session.step(force_step=True)
        for actor_id, audit in (session.runtime.last_step_audits or {}).items():
            state = next(a for a in session.actors if a.id == actor_id).state
            gates = audit.get('body_gates') or {}
            gate = 'exhaustion' if (gates.get('exhaustion') or {}).get('active') else (
                'fatigue_rest' if (gates.get('fatigue_rest') or {}).get('active') else None)
            rows.append({
                'seed': seed, 'actor': actor_id, 'child': actor_id not in FOUNDERS,
                'gate': gate,
                'source': audit.get('execution_source'),
                'energy': state.body_state.energy,
                'nutrition': (audit.get('outcome') or {}).get('nutrition_gained'),
                'pos': (state.position.x, state.position.y),
                'motor': state.motor_mode,
            })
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
        controller = sum(1 for r in rs if r['source'] == 'controller')
        moved = sum(1 for r in rs if r['motor'] in ('walking', 'retreating'))
        meals = sum(1 for r in rs if (r['nutrition'] or 0) > 0)
        distance = sum(((rs[i - 1]['pos'][0] - rs[i]['pos'][0]) ** 2
                        + (rs[i - 1]['pos'][1] - rs[i]['pos'][1]) ** 2) ** 0.5 for i in range(1, n))
        episodes = sum(1 for i, r in enumerate(rs)
                       if r['gate'] == 'exhaustion' and (i == 0 or rs[i - 1]['gate'] != 'exhaustion'))
        out[f'{seed}/{actor_id}'] = {
            'decisions': n, 'controller_share': round(controller / n, 4),
            'exhaustion_share': round(exhausted / n, 4), 'rest_share': round(rest / n, 4),
            'free_share': round(1 - (exhausted + rest) / n, 4),
            'moving_share': round(moved / n, 4), 'meals': meals, 'distance': round(distance, 2),
            'exhaustion_episodes': episodes, 'final_energy': round(rs[-1]['energy'], 3),
            'child': rs[0]['child'],
        }
    return out


result = {'seeds': list(SEEDS), 'decisions': DECISIONS,
          'baseline_constants': {'EXHAUSTION_RECOVERY_ENERGY': BASE_RECOVERY,
                                 'EXHAUSTION_EXIT_ENERGY': BASE_EXIT,
                                 'movement_energy_cost': BASE_MOVEMENT},
          'variants': {}}

for variant, settings in VARIANT_SETTINGS.items():
    rows = []
    for seed in SEEDS:
        rows.extend(run(seed, settings))
        print(f'{variant} seed {seed}: ok', flush=True)
    summary = summarize(rows)
    pooled = {'founder': {}, 'child': {}}
    keys = ('controller_share', 'exhaustion_share', 'rest_share', 'free_share',
            'moving_share', 'meals', 'distance', 'exhaustion_episodes')
    for role in ('founder', 'child'):
        actors = [v for v in summary.values() if v['child'] == (role == 'child')]
        for key in keys:
            pooled[role][key] = round(statistics.mean(a[key] for a in actors), 4)
    result['variants'][variant] = {'settings': settings, 'per_actor': summary, 'pooled': pooled}
    print(f'{variant}: founder free={pooled["founder"]["free_share"]} '
          f'exhausted={pooled["founder"]["exhaustion_share"]} meals={pooled["founder"]["meals"]} | '
          f'child free={pooled["child"]["free_share"]} exhausted={pooled["child"]["exhaustion_share"]} '
          f'meals={pooled["child"]["meals"]}', flush=True)

OUT.write_text(json.dumps(result, indent=1, sort_keys=True))
print('wrote', OUT)
