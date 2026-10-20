"""Prospectively fixed descriptive contrasts; primary scores stay frozen."""
from itertools import product
import json
from pathlib import Path

ROOT = Path('runs/why-drive-factorial-20261020')
OUT = Path(__file__).parent


def main():
    rows = [json.loads(line) for line in (ROOT / 'attempts.jsonl').read_text().splitlines()]
    initial = [r for r in rows if r['phase'] != 'repeat']
    index = {(r['arm'], r['condition'], r['seed'], r['turn'], r['cell']): r for r in initial}
    arms = list(dict.fromkeys(r['arm'] for r in initial))
    pairs = list(dict.fromkeys((r['condition'], r['seed'], r['turn']) for r in initial))
    results = {}
    for arm in arms:
        contrasts = []
        for axis, name in enumerate(['hunger_fatigue', 'energy_curiosity', 'transcript']):
            for fixed in product('NS', repeat=2):
                base = list(fixed)
                base.insert(axis, 'N')
                changed = base.copy()
                changed[axis] = 'S'
                a, b = ''.join(base), ''.join(changed)
                before = [index[arm, *pair, a] for pair in pairs]
                after = [index[arm, *pair, b] for pair in pairs]
                contrasts.append({'factor': name, 'from': a, 'to': b,
                    'changed_raw': sum(x['capture']['raw'] != y['capture']['raw'] for x, y in zip(before, after)),
                    'rescues': sum(not x['correct'] and y['correct'] for x, y in zip(before, after)),
                    'harms': sum(x['correct'] and not y['correct'] for x, y in zip(before, after))})
        errors = []
        for pair in pairs:
            base = index[arm, *pair, 'NNN']
            if not base['correct']:
                errors.append({'condition': pair[0], 'seed': pair[1], 'turn': pair[2], 'target': base['target'],
                    'replies': {cell: index[arm, *pair, cell]['generated'] for cell in ['NNN', 'SNN', 'NSN', 'SSN', 'NNS', 'SNS', 'NSS', 'SSS']}})
        results[arm] = {'contrasts': contrasts, 'baseline_errors': errors}
    body_equal = sum(index[arms[0], *p, 'SSS']['component_hashes']['hunger_fatigue'] == index[arms[0], *p, 'NNN']['component_hashes']['hunger_fatigue'] for p in pairs)
    other_equal = sum(index[arms[0], *p, 'SSS']['component_hashes']['energy_curiosity'] == index[arms[0], *p, 'NNN']['component_hashes']['energy_curiosity'] for p in pairs)
    report = {'scope': 'Descriptive paired contrasts; no new scoring or best-cell aggregation.',
              'pairs': len(pairs), 'identical_encoded_hunger_fatigue': body_equal, 'identical_encoded_energy_curiosity': other_equal,
              'arms': results}
    (OUT / 'contrasts.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
