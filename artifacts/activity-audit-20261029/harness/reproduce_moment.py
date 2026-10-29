"""Reproduce the playtest moment: default seed 42, the exact default family-demo world.

The player reported tick ~560 / sim 224 s (560 x 0.4 s = 224 s), an actor whose neural proposal was
APPROACH with probability near 1.00 that executed WAIT from the physiology source with outcome
physiological exhaustion, plus "Contact: yes | Age: 0 ticks" in the Science panel.

This harness runs the same default world (seed 42, two founders, cozy-v2, no caretaker commands),
records every decision, and extracts the rows that match that signature. It also records the
working-state `ticks_since_action` of every gated tick so the "Age" reading can be checked against
the counter it actually renders.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, '/tmp/wt-main')

from mochi.terrarium.population_session import PopulationSession

OUT = Path('/tmp/wt-main/artifacts/activity-audit-20261029/moment-seed42.json')
DECISIONS = 620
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


session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat', family_demo=True)
prepare(session)
rows = []
for _ in range(DECISIONS):
    session.step(force_step=True)
    for actor_id, audit in (session.runtime.last_step_audits or {}).items():
        actor = next(a for a in session.actors if a.id == actor_id)
        state = actor.state
        brain = actor.cognition.brain
        tel = brain.get_last_selection_telemetry() or {}
        gates = audit.get('body_gates') or {}
        executed = audit.get('executed_action') or {}
        rows.append({
            'tick': audit.get('tick'),
            'actor': actor_id,
            'name': actor.name,
            'raw': {k: round(float(v), 4) for k, v in (tel.get('raw_verb_probs') or {}).items()},
            'post_mask': {k: round(float(v), 4) for k, v in (tel.get('post_mask_verb_probs') or {}).items()},
            'mask': {k: bool(v) for k, v in (tel.get('valid_verb_mask') or {}).items()},
            'proposed': (audit.get('proposed_action') or {}).get('verb'),
            'proposed_target': (audit.get('proposed_action') or {}).get('target_id'),
            'executed': executed.get('verb'),
            'status': executed.get('status'),
            # the audit carries the honest provenance inside the executed action; the
            # per-actor `execution_source` key only exists on the envelope view
            'source': executed.get('source'),
            'gate': ('exhaustion' if (gates.get('exhaustion') or {}).get('active')
                     else 'fatigue_rest' if (gates.get('fatigue_rest') or {}).get('active') else None),
            'energy': round(state.body_state.energy, 4),
            'hunger': round(state.body_state.hunger, 4),
            'fatigue': round(state.body_state.fatigue, 4),
            'position': {"x": round(state.position.x, 3), "y": round(state.position.y, 3)},
            'ticks_since_action': state.working_state.ticks_since_action,
            'contact_state': state.working_state.contact_state,
            'last_action': state.working_state.last_action.value if state.working_state.last_action else None,
            'last_outcome_status': (state.working_state.last_outcome_status.value
                                    if state.working_state.last_outcome_status else None),
            'engram_count': len(actor.cognition.memory_bank),
        })

matches = [r for r in rows
           if r['gate'] == 'exhaustion' and r['proposed'] == 'approach'
           and (r['raw'] or {}).get('approach', 0.0) >= 0.99]
# The playtest frame also showed "Contact: yes"; record how often that co-occurs.
matches_at_contact = [r for r in matches if r['contact_state']]
gated_rows = [r for r in rows if r['gate'] == 'exhaustion']
result = {
    'seed': 42, 'decisions': DECISIONS, 'rows': len(rows),
    'exhausted_rows': sum(1 for r in rows if r['gate'] == 'exhaustion'),
    'exhausted_approach_high_rows': len(matches),
    'exhausted_at_contact_rows': sum(1 for r in gated_rows if r['contact_state']),
    'exhausted_approach_high_at_contact_rows': len(matches_at_contact),
    'ticks_since_action_when_gated': sorted({r['ticks_since_action'] for r in rows if r['gate']}),
    'matches': matches[:12],
    'per_actor': {},
}
for actor_id in sorted({r['actor'] for r in rows}):
    sub = [r for r in rows if r['actor'] == actor_id]
    result['per_actor'][actor_id] = {
        'name': sub[0]['name'],
        'exhaustion_share': round(sum(1 for r in sub if r['gate'] == 'exhaustion') / len(sub), 4),
        'rest_share': round(sum(1 for r in sub if r['gate'] == 'fatigue_rest') / len(sub), 4),
        'first_exhaustion_tick': next((r['tick'] for r in sub if r['gate'] == 'exhaustion'), None),
        'final_energy': sub[-1]['energy'],
        'engram_count': sub[-1]['engram_count'],
    }

OUT.write_text(json.dumps(result, indent=1, sort_keys=True))
print('rows', result['rows'], 'exhausted', result['exhausted_rows'],
      'high-approach exhausted', result['exhausted_approach_high_rows'],
      'exhausted at contact', result['exhausted_at_contact_rows'],
      'high-approach exhausted at contact', result['exhausted_approach_high_at_contact_rows'])
print('ticks_since_action values while gated:', result['ticks_since_action_when_gated'])
for k, v in result['per_actor'].items():
    print(k, v)
for r in result['matches'][:6]:
    print(r['tick'], r['actor'], r['raw'], r['post_mask'], r['mask'], '->', r['executed'], r['status'],
          r['source'], 'gate', r['gate'], 'E', r['energy'], 'tsa', r['ticks_since_action'])
print('wrote', OUT)
