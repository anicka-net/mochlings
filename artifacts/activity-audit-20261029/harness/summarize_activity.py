"""Trace-only tables for the activity diagnosis (no model re-run; reads traces/*.json).

Writes summary.json with every number the report cites:
  - per-role medians of the activity shares
  - exhaustion episode table (start, length, entry/exit energy, active gap after it)
  - energy ledger by expense class
  - free-decision stall share and contact-with-food verb composition
  - controller non-success reasons, and the targets those rejected proposals named
  - approach target composition and the most approached ids
  - verb transition matrix (controller -> controller)
"""
import collections
import gzip
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
TRACES = sorted((HERE / 'traces').glob('seed-*.json.gz'))
SUCCESS = 'success'
FOUNDERS = ('mochi-1', 'mochi-2')


def dist(a, b):
    return ((a['x'] - b['x']) ** 2 + (a['y'] - b['y']) ** 2) ** 0.5


def load():
    for path in TRACES:
        yield json.loads(gzip.decompress(path.read_bytes()))


def per_actor(rows, actor_id):
    rs = sorted(rows[actor_id], key=lambda r: r['t'])
    n = len(rs)
    exhausted = sum(1 for r in rs if r['gate'] == 'exhaustion')
    rest = sum(1 for r in rs if r['gate'] == 'fatigue_rest')
    free = [r for r in rs if r['gate'] is None]
    controller = sum(1 for r in rs if r['src'] == 'controller')
    moving = sum(1 for r in rs if r['motor'] in ('walking', 'retreating'))
    distance = sum(dist(rs[i - 1], rs[i]) for i in range(1, n))
    meals = sum(1 for r in rs if float(r.get('nutrition') or 0) > 0)
    # a free decision is a stall when the body did not move on the interval it started
    # and the decision produced no nutrition and no successful manipulation
    stalls = 0
    for i, row in enumerate(rs):
        if row['gate'] is not None:
            continue
        following = rs[i + 1] if i + 1 < n else None
        moved = following is not None and dist(row, following) > 0.01
        progressed = (float(row.get('nutrition') or 0) > 0
                      or (row['ev'] in ('push', 'look') and str(row.get('st') or '').lower() == SUCCESS))
        if not moved and not progressed:
            stalls += 1
    # exhaustion episodes
    episodes = []
    current = None
    for i, row in enumerate(rs):
        if row['gate'] == 'exhaustion':
            if current is None:
                current = {'start': row['t'], 'length': 0, 'entry_energy': row['energy'],
                           'exit_energy': row['energy'], 'active_gap_after': 0}
            current['length'] += 1
            current['exit_energy'] = row['energy']
        elif current is not None:
            episodes.append(current)
            current = None
    if current is not None:
        episodes.append(current)
    for j, episode in enumerate(episodes):
        start = episode['start'] + episode['length']
        stop = episodes[j + 1]['start'] if j + 1 < len(episodes) else rs[-1]['t'] + 1
        episode['active_gap_after'] = sum(1 for r in rs if start <= r['t'] < stop and r['gate'] is None)
    food_contact = collections.Counter(r['pv'] for r in free if r['contact_is_food'])
    return {
        'decisions': n,
        'controller_share': round(controller / n, 4),
        'exhaustion_share': round(exhausted / n, 4),
        'rest_share': round(rest / n, 4),
        'free_share': round(len(free) / n, 4),
        'moving_share': round(moving / n, 4),
        'free_moving_share': round(sum(1 for r in free if r['motor'] in ('walking', 'retreating')) / max(1, len(free)), 4),
        'free_stall_share': round(stalls / max(1, len(free)), 4),
        'distance': round(distance, 2),
        'meals': meals,
        'meals_per_100_free': round(100.0 * meals / max(1, len(free)), 2),
        'exhaustion_episodes': len(episodes),
        'episodes': episodes,
        'at_food_free_decisions': sum(food_contact.values()),
        'at_food_verbs': dict(food_contact),
        'child': actor_id not in FOUNDERS,
    }


def ledger(rows):
    out = collections.Counter()
    for actor_id, rs in rows.items():
        for r in rs:
            deltas = r.get('deltas') or {}
            out['expense'] += float(deltas.get('delta_energy_expense') or 0)
            out['recovery'] += float(deltas.get('delta_energy_recovery') or 0)
            out['net'] += float(deltas.get('delta_energy') or 0)
            if r['ev'] == 'eat' and float(deltas.get('delta_energy') or 0) > 0:
                out['intake'] += float(deltas.get('delta_energy') or 0)
            if r['src'] == 'controller' and r['ev'] in ('approach', 'retreat'):
                out['movement_expense'] += float(deltas.get('delta_energy_expense') or 0)
            if r['gate'] == 'exhaustion':
                out['exhaustion_net'] += float(deltas.get('delta_energy') or 0)
            if r['gate'] == 'fatigue_rest':
                out['rest_net'] += float(deltas.get('delta_energy') or 0)
    return {k: round(v, 3) for k, v in out.items()}


summary = {'seeds': [], 'per_actor': {}, 'pooled': {}, 'ledger': {}, 'rejections': {},
           'approach_targets': {}, 'transitions': {}, 'verb_energy': {}}

non_success = collections.Counter()
rejected_targets = collections.Counter()
approach_cat = collections.Counter()
approach_ids = collections.Counter()
transitions = collections.Counter()
verb_energy = collections.defaultdict(list)
all_rows = []

for trace in load():
    seed = trace['seed'] if 'seed' in trace else None
    summary['seeds'].append(seed)
    rows = trace['streams']
    all_rows.append(rows)
    for actor_id, rs in rows.items():
        summary['per_actor'][f'{seed}/{actor_id}'] = per_actor(rows, actor_id)
        rs = sorted(rs, key=lambda r: r['t'])
        for r in rs:
            status = str(r.get('st') or '').lower()
            if r['src'] == 'controller' and status != SUCCESS:
                non_success[(r['pv'], status)] += 1
                if r['pv'] == 'eat' and status == 'rejected_not_edible':
                    rejected_targets[r['pt']] += 1
            if r['pv'] == 'approach' and r['pt']:
                kind = ('peer' if r['pt'].startswith('mochi')
                        else 'food' if r['pt_edible'] else 'inedible_object')
                approach_cat[kind] += 1
                approach_ids[r['pt']] += 1
            deltas = r.get('deltas') or {}
            verb_energy[(r['gate'] or 'free', r['ev'])].append(float(deltas.get('delta_energy') or 0))
        for a, b in zip(rs, rs[1:]):
            if a['src'] == 'controller' and b['src'] == 'controller':
                transitions[(a['ev'], b['ev'])] += 1

keys = ('controller_share', 'exhaustion_share', 'rest_share', 'free_share', 'moving_share',
        'free_moving_share', 'free_stall_share', 'distance', 'meals', 'meals_per_100_free',
        'exhaustion_episodes', 'at_food_free_decisions')
for role in ('founder', 'child'):
    actors = [v for v in summary['per_actor'].values() if v['child'] == (role == 'child')]
    summary['pooled'][role] = {k: {
        'median': round(statistics.median(a[k] for a in actors), 4),
        'min': round(min(a[k] for a in actors), 4),
        'max': round(max(a[k] for a in actors), 4),
    } for k in keys}

ledgers = {'founder': collections.Counter(), 'child': collections.Counter()}
for rows in all_rows:
    ledgers['founder'].update(ledger({k: v for k, v in rows.items() if k in FOUNDERS}))
    ledgers['child'].update(ledger({k: v for k, v in rows.items() if k not in FOUNDERS}))
summary['ledger'] = {role: {k: round(v, 3) for k, v in c.items()} for role, c in ledgers.items()}

summary['rejections'] = {
    'by_proposal_and_status': {f'{k[0]}|{k[1]}': v for k, v in non_success.most_common()},
    'eat_not_edible_targets': rejected_targets.most_common(10),
}
total_approach = sum(approach_cat.values())
summary['approach_targets'] = {
    'composition': {k: round(v / total_approach, 4) for k, v in approach_cat.items()},
    'most_approached': approach_ids.most_common(10),
}
verbs = ('approach', 'retreat', 'eat', 'look', 'wait', 'push')
summary['transitions'] = {f'{a}->{b}': round(transitions[(a, b)] / max(1, sum(transitions[(a, x)] for x in verbs)), 4)
                          for a in verbs for b in verbs}
summary['verb_energy'] = {f'{k[0]}|{k[1]}': {'n': len(v), 'mean_delta_energy': round(statistics.mean(v), 5)}
                          for k, v in sorted(verb_energy.items())}

(HERE / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
print(json.dumps(summary['pooled'], indent=1))
print('ledger founder', summary['ledger']['founder'])
print('ledger child', summary['ledger']['child'])
print('approach composition', summary['approach_targets']['composition'])
print('rejections', summary['rejections']['by_proposal_and_status'])
print('wrote', HERE / 'summary.json')
