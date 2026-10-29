"""Does the retrieved engram set carry food valence, and does it pick the chosen target?

Complements the trace audit: traces record only engram *counts*, so this run reads the live
retrieval state each decision and resolves the retrieved ids back to their engram content.
Two seeds (151, 152), 1,200 decisions, frozen checkpoint, no caretaker commands.
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, '/tmp/wt-main')

from mochi.terrarium.population_session import PopulationSession

OUT = Path('/tmp/wt-main/artifacts/activity-audit-20261029/memory_cue.json')
SEEDS = (151, 152)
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


def kind_of(target_id):
    if not target_id:
        return 'unknown'
    if target_id.startswith('mochi'):
        return 'peer'
    if 'berry' in target_id or 'herb' in target_id:
        return 'food'
    return target_id


result = {'seeds': list(SEEDS), 'decisions': DECISIONS, 'per_actor': {}}
for seed in SEEDS:
    session = PopulationSession(seed=seed, count=2, habitat_profile='layered_habitat',
                                family_demo=True)
    prepare(session)
    rows = []
    for _ in range(DECISIONS):
        session.step(force_step=True)
        for actor in session.actors:
            brain = actor.cognition.brain
            mem = brain.get_last_memory_state() or {}
            tel = brain.get_last_selection_telemetry() or {}
            bank = {e.id: e for e in actor.cognition.memory_bank.engrams}
            retrieved = [bank[m['id']] for m in mem.get('engrams_retrieved', []) if m['id'] in bank]
            rows.append({
                'actor': actor.id,
                'targets': [e.content.target_id for e in retrieved],
                'verbs': [e.content.action_verb for e in retrieved],
                'rewards': [round(e.content.outcome_delta.get('reward', 0.0), 2) for e in retrieved],
                'proposed_target': tel.get('selected_target_id'),
                'proposed_verb': tel.get('selected_verb'),
            })
    for actor_id in ('mochi-1', 'mochi-2', 'mochi-3'):
        sub = [r for r in rows if r['actor'] == actor_id and r['targets']]
        kinds = collections.Counter()
        for r in sub:
            for target, reward in zip(r['targets'], r['rewards']):
                kinds[(kind_of(target), reward)] += 1
        matched = sum(1 for r in sub
                      if r['proposed_target'] and r['proposed_target'] in r['targets'])
        result['per_actor'][f'{seed}/{actor_id}'] = {
            'child': actor_id not in FOUNDERS,
            'decisions_with_retrieval': len(sub),
            'chosen_target_was_retrieved': matched,
            'chosen_target_was_retrieved_share': round(matched / max(1, len(sub)), 4),
            'retrieved_kind_and_reward': {f'{k[0]}|{k[1]}': v for k, v in kinds.most_common()},
            'has_positive_food_retrieval': any(k[0] == 'food' and k[1] > 0 for k in kinds),
            'first_rows': sub[:3],
        }
    print(f'seed {seed}: ok', flush=True)

OUT.write_text(json.dumps(result, indent=1, sort_keys=True))
for key, value in result['per_actor'].items():
    print(key, 'retrieval', value['decisions_with_retrieval'],
          'chosen_target_retrieved', value['chosen_target_was_retrieved_share'],
          'positive food retrieval', value['has_positive_food_retrieval'],
          value['retrieved_kind_and_reward'])
print('wrote', OUT)
