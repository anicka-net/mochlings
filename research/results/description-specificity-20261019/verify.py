"""Independent reconstruction of the frozen description-specificity schedule."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from mochi.experiments.terrarium_dialogue import equivalent

PLAN = Path('research/tasks/description-specificity-20261019.json')
ROOT = Path('runs/description-specificity-20261019')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = json.loads(PLAN.read_text())
    tokenizer = AutoTokenizer.from_pretrained(p['ancestor'], local_files_only=True)
    fixture = json.loads(Path(p['fixture']).read_text())
    cases = {i*5+j: (episode, turn) for i, episode in enumerate(fixture)
             for j, turn in enumerate(episode['turns']) if turn['kind'] == 'see'}
    assert list(cases) == p['flat_turns'] and len(cases) == 16
    counts = Counter(row['question'] for name in p['training_rows']
                     for row in json.loads(Path(name).read_text())
                     if row['kind'] == 'see')
    ranked = sorted(((q,n) for q,n in counts.items() if 'shape' in q.lower()
                    and ('color' in q.lower() or 'colour' in q.lower())), key=lambda v: (-v[1],v[0]))[:2]
    assert [list(v) for v in ranked] == p['specific_selection']
    assert [list(v) for v in sorted(counts.items(),key=lambda v: (-v[1],v[0]))[:2]] == p['generic_selection']
    old = {(r['arm'],r['flat_turn'],r['condition']): r
           for r in map(json.loads,Path(p['prior_attempts']).read_text().splitlines()) if r['phase'] != 'repeat'}
    records = list(map(json.loads,(ROOT/'attempts.jsonl').read_text().splitlines()))
    index = {(r['phase'],r['arm'],r['flat_turn'],r['condition']): r for r in records}
    names = ['original','familiar1','familiar2','specific1','specific2']
    expected = [(phase,arm,i,c) for phase in ['controls','specific','repeat'] for arm in p['heads']
                for i in cases for c in (names[:3] if phase == 'controls' else names[3:] if phase == 'specific' else names)]
    assert list(index) == expected and len(index) == len(records) == 320

    def check(r):
        ep,t = cases[r['flat_turn']]
        assert r['kind'] == 'see' and r['seed'] == ep['seed'] and r['target'] == t['target']
        questions = [t['question']] + [q for q,n in p['generic_selection']] + [q for q,n in ranked]
        q = questions[names.index(r['condition'])]
        assert r['current_question'] == q and r['previous_question'] == ''
        tokens = tokenizer.encode(f'Caretaker: {q}\nMochi:',add_special_tokens=False)[-p['context_max_tokens']:]
        assert r['input_token_ids'] == tokens
        payload = {'observation':t['observation'],'memories':t['memories'],'input_token_ids':tokens,
                   'current_question':q,'previous_question':''}
        assert r['digest'] == hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        capture = r['capture']
        assert len(capture['raw']) == 1
        raw = capture['raw'][0]
        assert r['generated'] == (raw.split('\n')[0].strip() or '...')
        assert r['correct'] == equivalent(r['generated'],t['target'])
        decision = capture['token_ids'][:]
        assert 1 <= len(decision) <= 16
        assert decision[-1] == tokenizer.eos_token_id, 'Non-EOS termination must be reported'
        assert tokenizer.decode(decision[:-1],skip_special_tokens=True).strip() == raw
        assert len(capture['memory']) == bool(t['memories'])
        original = index['controls',r['arm'],r['flat_turn'],'original']
        assert capture['first_inputs']['sensory'] == original['capture']['first_inputs']['sensory']
        assert capture['memory'] == original['capture']['memory']
        if r['phase'] == 'controls':
            prior = old[r['arm'],r['flat_turn'],r['condition']]
            assert all(r[k] == prior[k] for k in ['seed','kind','target','generated','correct','input_token_ids',
                                                'current_question','previous_question','digest','capture'])
        if r['phase'] == 'repeat':
            prior = index['controls' if r['condition'] in names[:3] else 'specific',r['arm'],r['flat_turn'],r['condition']]
            assert all(r[k] == prior[k] for k in r if k not in ['phase','seconds'])

    for row in records:
        check(row)
    for field in ['input_token_ids','current_question','target','correct','capture']:
        row = deepcopy(records[0])
        if field == 'input_token_ids': row[field].append(999)
        elif field == 'correct': row[field] = not row[field]
        elif field == 'capture': row[field]['token_ids'][0] = tokenizer.eos_token_id
        else: row[field] += ' tampered'
        try:
            check(row)
        except AssertionError:
            pass
        else:
            raise AssertionError('Tampering accepted: '+field)
    summary = {}
    for arm in p['heads']:
        by_condition = {c:[index['controls' if c in names[:3] else 'specific',arm,i,c] for i in cases] for c in names}
        summary[arm] = {'total':16,'correct':{c:sum(r['correct'] for r in rows) for c,rows in by_condition.items()},
                        'unique_digests':{c:len({r['digest'] for r in rows}) for c,rows in by_condition.items()},'paired':{}}
        for c in names[3:]:
            summary[arm]['paired'][c] = {}
            for base in names[:3]:
                pairs = list(zip(by_condition[base],by_condition[c],strict=True))
                summary[arm]['paired'][c][base] = {
                    'rescues':sum(not a['correct'] and b['correct'] for a,b in pairs),
                    'harms':sum(a['correct'] and not b['correct'] for a,b in pairs)}
    for i in cases:
        for c in names:
            a,b = [index['controls' if c in names[:3] else 'specific',arm,i,c] for arm in p['heads']]
            assert all(a[k] == b[k] for k in ['input_token_ids','digest','target'])
            assert a['capture']['first_inputs'] == b['capture']['first_inputs']
            assert a['capture']['memory'] == b['capture']['memory']
    for name,digest in p['input_sha256'].items():
        assert sha(name) == digest,name
    assert sha(p['reserved_path']) == p['reserved_sha256']
    receipt = json.loads((ROOT/'execution.json').read_text())
    assert receipt['calls'] == 320 and receipt['protocol_sha256'] == sha(PLAN)
    assert receipt['seconds'] < p['wall_seconds']
    assert receipt['all_prior_controls_match'] == 96 and receipt['clean_repeats_exact'] == 160
    assert len(receipt['receipts']) == 6
    for arm in p['heads']:
        loads = [r for r in receipt['receipts'] if r['arm'] == arm]
        assert [r['calls'] for r in loads] == [48,32,80]
        assert len({r['parameter_sha256'] for r in loads}) == 1 and all(r['unchanged'] for r in loads)
    out = Path(__file__).parent
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'validation.json').write_text(json.dumps({'calls':320,'exact_prior_controls':96,'clean_repeats':160,
        'tamper_rejections':5,'all_eos':True,'input_and_reserved_hashes_match':True,
        'raw_sha256':sha(ROOT/'attempts.jsonl'),'protocol_sha256':sha(PLAN)},indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
