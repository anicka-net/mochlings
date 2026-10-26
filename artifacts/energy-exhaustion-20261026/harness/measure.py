"""Measure nonlethal energy exhaustion with the real CPU controller.

Produces three text artefacts under this directory:

  real-cpu-recovery-trace.json  - a real family demo where a real newborn reaches
                                  zero energy, is gated, recovers passively and is
                                  released; every decision row is recorded.
  profile-comparison.json       - the same zero-energy fixture under legacy,
                                  cozy-v1 and cozy-v2, showing that the historical
                                  profiles are untouched and only cozy-v2 gates.
  godot-before-after.txt        - written by the shell recipe in NOTES.md, not here.

No training, no weight changes: the frozen mvp-0.11 bridge decides every tick.

Run:
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH=. .venv/bin/python \
    artifacts/energy-exhaustion-20261026/harness/measure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mochi.core.geometry import Vec2D  # noqa: E402
from mochi.core.physiology import BodyState  # noqa: E402
from mochi.terrarium.day_cycle import (  # noqa: E402
    CARE_PROFILE_COZY_V1, CARE_PROFILE_COZY_V2, CARE_PROFILE_LEGACY, EXHAUSTION_EXIT_ENERGY,
)


def _row(audit):
    """Compact per-decision row: proposal, execution, energy terms, gate state."""
    gates = audit['body_gates']
    return {
        'tick': audit['tick'],
        'proposed': {'verb': audit['proposed_action']['verb'],
                     'target_id': audit['proposed_action']['target_id']},
        'executed': {'verb': audit['executed_action']['verb'],
                     'status': audit['executed_action']['status'],
                     'source': audit['executed_action']['source']},
        'energy_delta': audit['outcome']['deltas'].get('delta_energy'),
        'recovery': audit['outcome']['deltas'].get('delta_energy_recovery'),
        'expense': audit['outcome']['deltas'].get('delta_energy_expense'),
        'memory_written': audit['outcome'].get('memory_written'),
        'gates': gates,
    }


def _sample_post_rows(rows, stride=5):
    """Compress the follow-up windows without losing the transition evidence.

    Every gated decision of the primary episode is kept verbatim elsewhere; this
    only compacts the post-release observation, keeping every row adjacent to an
    `exhausted` state change (the actual episodes) plus a fixed stride sample.
    The summary statistics are computed from the FULL list, never the sample.
    """
    keep = set()
    for index, row in enumerate(rows):
        changed = (index == 0
                   or row['exhausted'] != rows[index - 1]['exhausted']
                   or (index > 0 and index + 1 < len(rows)
                       and rows[index + 1]['exhausted'] != row['exhausted']))
        if changed or index % stride == 0:
            keep.add(index)
    return [rows[i] for i in sorted(keep)]


def real_cpu_trace():
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat',
                                family_demo=True)
    session.set_paused(True)
    session.step(force_step=True)
    session.step(force_step=True)
    pairing = session.dispatch_command(dict(command='pair_mochlings',
                                            parent_a='mochi-1', parent_b='mochi-2'))
    born_at = None
    for _ in range(80):
        session.step(force_step=True)
        if any(a.id == 'mochi-3' for a in session.actors):
            born_at = session.habitat.tick
            break
    child = next(a for a in session.actors if a.id == 'mochi-3')
    rows, entered, released = [], None, None
    # Energy at the release event must be SNAPSHOTTED here, before any further
    # decisions run. Reading it after the post-release follow-up loop records the
    # terminal energy of that loop instead (0.09 rather than 0.2493), which is a
    # different quantity with a different name.
    release_energy = None
    for _ in range(500):
        session.step(force_step=True)
        audit = session.runtime.last_step_audits[child.id]
        rows.append(_row(audit))
        if entered is None and audit['body_gates']['exhaustion']['active']:
            entered = audit['tick']
        elif entered is not None and released is None \
                and not audit['body_gates']['exhaustion']['active']:
            released = audit['tick']
            after_action = float(audit['outcome']['body_state_after']['energy'])
            spent = float(audit['outcome']['deltas']['delta_energy'])
            release_energy = {
                # What the gate saw on the pre-action body when it released.
                'gate_energy_before_release_action': round(after_action - spent, 6),
                # What the body actually holds once it acts again.
                'energy_after_release_action': round(after_action, 6),
            }
            release_snapshot_copy = dict(release_energy)
            break
    gated = [r for r in rows if entered is not None and entered <= r['tick'] < (released or 0)]
    # Post-release behaviour: does an unassisted release immediately collapse back?
    # The task requires this to be measured rather than assumed.
    post = []
    reentry_at = None
    episodes = 0
    was_exhausted = False
    for _ in range(400):
        session.step(force_step=True)
        audit = session.runtime.last_step_audits[child.id]
        active = audit['body_gates']['exhaustion']['active']
        if active and not was_exhausted:
            episodes += 1
            if reentry_at is None:
                reentry_at = audit['tick']
        was_exhausted = active
        post.append({'tick': audit['tick'],
                     'energy': round(child.state.body_state.energy, 5),
                     'exhausted': active,
                     'proposed': audit['proposed_action']['verb'],
                     'status': audit['executed_action']['status']})
    # Integrity guard: the follow-up loop must not be able to change the release
    # snapshot. Re-read it after 400 more decisions and insist it is byte-identical
    # to the value captured at the event.
    assert release_energy is not None, 'release event was never captured'
    assert release_energy == release_snapshot_copy, 'release snapshot was mutated'
    terminal_energy = round(float(child.state.body_state.energy), 6)
    if terminal_energy == release_energy['energy_after_release_action']:
        print('[note] terminal energy happens to equal the release energy; '
              'the snapshot is still taken at the event, not read afterwards')

    return {
        'checkpoint': getattr(child.cognition.brain, 'checkpoint_identity', None),
        'care_profile': session.runtime.family.care_profile,
        'seed': session.seed,
        'child_born_at_tick': born_at,
        'entered_at_tick': entered,
        'released_at_tick': released,
        'gated_decisions': len(gated),
        'recovery_sim_seconds': None if released is None else
            round((released - entered) * session.runtime.interval, 2),
        # Release-time quantities, each named for the moment it describes.
        'release_energy': release_energy,
        'energy_at_end_of_followup': terminal_energy,
        'proposals_while_gated': sorted({r['proposed']['verb'] for r in gated}),
        'executed_while_gated': sorted({r['executed']['verb'] for r in gated}),
        'sources_while_gated': sorted({r['executed']['source'] for r in gated}),
        'engram_writes_while_gated': sum(r['memory_written'] is not None for r in gated),
        'energy_monotone_while_gated': all(r['energy_delta'] > 0 for r in gated),
        'rows': rows,
        'post_release_400_decisions': {
            'reentry_at_tick': reentry_at,
            'decisions_until_reentry': None if reentry_at is None else reentry_at - released,
            'exhaustion_episodes': episodes,
            'min_energy': min(r['energy'] for r in post),
            'max_energy': max(r['energy'] for r in post),
            'sampling': ('transition-adjacent rows plus every 5th row; summary '
                         'statistics use the full 400-decision window'),
            'full_rows_observed': len(post),
            'rows': _sample_post_rows(post),
        },
    }


def profile_comparison():
    """Fixture: a body at zero energy, five decisions, per care profile."""
    from tests.terrarium.test_population import scripted_population
    from mochi.actions.schema import Action, ActionVerb
    out = {}
    for profile in (CARE_PROFILE_LEGACY, CARE_PROFILE_COZY_V1, CARE_PROFILE_COZY_V2):
        runtime = scripted_population(Action(ActionVerb.APPROACH, 'red_berry'))
        runtime.family.care_profile = profile
        actor = runtime.actors[0]
        actor.state.position = Vec2D(15.0, 10.0)
        actor.state.body_state = BodyState(energy=0.0, hunger=0.6, fatigue=0.0, curiosity=0.5)
        rows = []
        for _ in range(5):
            audit = runtime.step()[actor.id]
            rows.append({
                'tick': audit['tick'],
                'proposed': audit['proposed_action']['verb'],
                'executed': audit['executed_action']['verb'],
                'status': audit['executed_action']['status'],
                'source': audit['executed_action']['source'],
                'energy': round(actor.state.body_state.energy, 5),
                'exhausted': actor.state.is_exhausted,
            })
        out[profile] = rows
    out['summary'] = {
        'legacy_energy_stays_zero': all(r['energy'] == 0.0 for r in out[CARE_PROFILE_LEGACY]),
        'cozy_v1_energy_stays_zero': all(r['energy'] == 0.0 for r in out[CARE_PROFILE_COZY_V1]),
        'legacy_and_v1_sources': sorted({r['source'] for p in (CARE_PROFILE_LEGACY, CARE_PROFILE_COZY_V1)
                                        for r in out[p]}),
        'cozy_v2_recovers': out[CARE_PROFILE_COZY_V2][-1]['energy'] > 0.0,
        'cozy_v2_gated': all(r['exhausted'] for r in out[CARE_PROFILE_COZY_V2]),
        'cozy_v2_exit_energy': EXHAUSTION_EXIT_ENERGY,
    }
    return out


def main():
    trace = real_cpu_trace()
    (OUT / 'real-cpu-recovery-trace.json').write_text(json.dumps(trace, indent=1))
    comparison = profile_comparison()
    (OUT / 'profile-comparison.json').write_text(json.dumps(comparison, indent=1))
    print(json.dumps({
        'entered_at_tick': trace['entered_at_tick'],
        'released_at_tick': trace['released_at_tick'],
        'gated_decisions': trace['gated_decisions'],
        'recovery_sim_seconds': trace['recovery_sim_seconds'],
        'release_energy': trace['release_energy'],
        'energy_at_end_of_followup': trace['energy_at_end_of_followup'],
        'proposals': trace['proposals_while_gated'],
        'executed': trace['executed_while_gated'],
        'sources': trace['sources_while_gated'],
        'engram_writes_while_gated': trace['engram_writes_while_gated'],
        'energy_monotone': trace['energy_monotone_while_gated'],
        'post_release': {k: v for k, v in trace['post_release_400_decisions'].items()
                         if k != 'rows'},
    }, indent=1))
    print(json.dumps(comparison['summary'], indent=1))


if __name__ == '__main__':
    main()
