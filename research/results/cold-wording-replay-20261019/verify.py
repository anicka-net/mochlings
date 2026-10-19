"""Independent full-cohort coverage, parsing, grading and paired-effect audit."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from mochi.experiments.terrarium_dialogue import equivalent

PLAN = Path('research/tasks/cold-wording-replay-20261019.json')
ROOT = Path('runs/cold-wording-replay-20261019')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def main():
    p = json.loads(PLAN.read_text())
    tokenizer = AutoTokenizer.from_pretrained(p['ancestor'], local_files_only=True)
    fixture = json.loads(Path(p['fixture']).read_text())
    cases = {5*i+j: (ep, t) for i, ep in enumerate(fixture) for j, t in enumerate(ep['turns'])}
    selected = {}
    training = [r for name in p['training_rows'] for r in json.loads(Path(name).read_text())]
    for kind in p['kind_counts']:
        counts = Counter(r['question'] for r in training if r['kind'] == kind)
        ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:2]
        assert [list(v) for v in ranked] == p['selection_counts'][kind]
        selected[kind] = [q for q, count in ranked]
    records = [json.loads(line) for line in (ROOT / 'attempts.jsonl').read_text().splitlines()]
    archives = {a: json.loads(Path(name).read_text()) for a, name in p['archives'].items()}
    repeat = {next(i for i, (ep, t) in cases.items() if t['kind'] == kind) for kind in selected}
    indexed = {(r['phase'], r['arm'], r['flat_turn'], r['condition']): r for r in records}
    assert len(indexed) == len(records) == 1506
    expected = set()
    for phase in ['controls', 'familiar', 'repeat']:
        for arm in p['heads']:
            for i in (repeat if phase == 'repeat' else cases):
                conditions = ['original'] if phase != 'familiar' else []
                if phase != 'controls':
                    conditions += ['familiar1', 'familiar2']
                expected.update((phase, arm, i, c) for c in conditions)
    assert set(indexed) == expected

    def check(r):
        ep, turn = cases[r['flat_turn']]
        assert r['kind'] == turn['kind'] and r['seed'] == ep['seed']
        target = 'Why what?' if turn['kind'] == 'why' else turn['target']
        assert r['target'] == target
        question = turn['question'] if r['condition'] == 'original' else selected[turn['kind']][int(r['condition'][-1])-1]
        assert r['current_question'] == question and r['previous_question'] == ''
        assert r['input_token_ids'] == tokenizer.encode(f'Caretaker: {question}\nMochi:', add_special_tokens=False)[-p['context_max_tokens']:]
        assert r['digest'] == digest({'observation': turn['observation'], 'memories': turn['memories'],
            'input_token_ids': r['input_token_ids'], 'current_question': question, 'previous_question': ''})
        raw = r['capture']['raw']
        assert len(raw) == 1 and r['generated'] == (raw[0].split('\n')[0].strip() or '...')
        assert r['correct'] == equivalent(r['generated'], target)
        ids = r['capture']['token_ids'][:]
        assert 1 <= len(ids) <= 16
        if ids[-1] == tokenizer.eos_token_id:
            ids.pop()
        assert tokenizer.decode(ids, skip_special_tokens=True).strip() == raw[0]
        assert len(r['capture']['memory']) == bool(turn['memories'])
        original = indexed['controls', r['arm'], r['flat_turn'], 'original']
        assert r['capture']['first_inputs']['sensory'] == original['capture']['first_inputs']['sensory']
        assert r['capture']['memory'] == original['capture']['memory']
        if r['phase'] == 'controls':
            archive = archives[r['arm']][r['flat_turn']]
            assert (archive['seed'], archive['family']) == (ep['seed'], ep['family'])
            old = archive['turns'][0]
            assert all(r[k] == old[k] for k in ['generated', 'correct', 'kind', 'target'])
            assert old['question'] == question
        if r['phase'] == 'repeat':
            old = indexed['controls' if r['condition'] == 'original' else 'familiar', r['arm'], r['flat_turn'], r['condition']]
            assert all(r[k] == old[k] for k in r if k not in ['phase', 'seconds'])

    for r in records:
        check(r)
    for field in ['input_token_ids', 'current_question', 'target', 'correct']:
        broken = deepcopy(records[0])
        if field == 'input_token_ids':
            broken[field].append(999)
        elif field == 'correct':
            broken[field] = not broken[field]
        else:
            broken[field] += ' tampered'
        try:
            check(broken)
        except AssertionError:
            pass
        else:
            raise AssertionError('Tampered field accepted: ' + field)
    summary = {}
    changes = []
    for arm in p['heads']:
        result = {}
        for kind in ['all'] + sorted(selected):
            indices = [i for i, (ep, t) in cases.items() if kind == 'all' or t['kind'] == kind]
            by_condition = {c: [indexed['controls' if c == 'original' else 'familiar', arm, i, c] for i in indices]
                            for c in ['original', 'familiar1', 'familiar2']}
            result[kind] = {'total': len(indices), 'correct': {c: sum(r['correct'] for r in v) for c, v in by_condition.items()},
                'unique_input_digests': {c: len({r['digest'] for r in v}) for c, v in by_condition.items()}}
            for c in ['familiar1', 'familiar2']:
                pairs = list(zip(by_condition['original'], by_condition[c], strict=True))
                result[kind][c] = {'rescues': sum(not a['correct'] and b['correct'] for a, b in pairs),
                    'harms': sum(a['correct'] and not b['correct'] for a, b in pairs)}
            result[kind]['both_familiar_correct'] = sum(all(by_condition[c][j]['correct'] for c in ['familiar1', 'familiar2']) for j in range(len(indices)))
            result[kind]['neither_familiar_correct'] = sum(not any(by_condition[c][j]['correct'] for c in ['familiar1', 'familiar2']) for j in range(len(indices)))
        assert result['all']['correct']['original'] == p['original_correct'][arm]
        summary[arm] = result
        for i, (ep, t) in cases.items():
            vals = [indexed[phase, arm, i, c] for phase, c in [('controls', 'original'), ('familiar', 'familiar1'), ('familiar', 'familiar2')]]
            if len({r['generated'] for r in vals}) > 1:
                changes.append({'arm': arm, 'flat_turn': i, 'kind': t['kind'], 'target': vals[0]['target'],
                    'replies': [{'condition': r['condition'], 'question': r['current_question'], 'generated': r['generated'], 'correct': r['correct']} for r in vals]})
    # Across heads, the same condition must use the same physical and query inputs.
    for i in cases:
        for phase, conditions in [('controls', ['original']), ('familiar', ['familiar1', 'familiar2'])]:
            for condition in conditions:
                a, b = [indexed[phase, arm, i, condition] for arm in p['heads']]
                assert all(a[k] == b[k] for k in ['input_token_ids', 'digest', 'target'])
                assert a['capture']['first_inputs'] == b['capture']['first_inputs']
                assert a['capture']['memory'] == b['capture']['memory']
    for name, expected_hash in p['input_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected_hash, name
    assert hashlib.sha256(Path(p['reserved_path']).read_bytes()).hexdigest() == p['reserved_sha256']
    receipt = json.loads((ROOT / 'execution.json').read_text())
    assert receipt['calls'] == 1506 and receipt['protocol_sha256'] == hashlib.sha256(PLAN.read_bytes()).hexdigest()
    assert len(receipt['receipts']) == 6
    for arm in p['heads']:
        receipts = [r for r in receipt['receipts'] if r['arm'] == arm]
        assert len({r['parameter_sha256'] for r in receipts}) == 1 and all(r['unchanged'] for r in receipts)
        assert [r['calls'] for r in receipts] == [240, 480, 33]
    out = Path(__file__).parent
    (out / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (out / 'changes.json').write_text(json.dumps(changes, indent=2)+'\n')
    (out / 'validation.json').write_text(json.dumps({'calls': 1506, 'original_controls': 480, 'clean_repeats': 66,
        'source_and_reserved_hashes_match': True, 'tamper_rejections': 4,
        'protocol_sha256': receipt['protocol_sha256'], 'raw_sha256': hashlib.sha256((ROOT/'attempts.jsonl').read_bytes()).hexdigest()}, indent=2)+'\n')
    print({a: s['all'] for a, s in summary.items()})


if __name__ == '__main__':
    main()
