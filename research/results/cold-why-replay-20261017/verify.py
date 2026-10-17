"""Independent record/digest/score recount with a corrupted-record control."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path('runs/cold-why-replay-20261017')
PLAN = Path('research/tasks/cold-why-replay-20261017.json')
p = json.loads(PLAN.read_text())
fixtures = json.loads(Path(p['fixture']).read_text())
cases = {5*i+j:(ep,t) for i,ep in enumerate(fixtures) for j,t in enumerate(ep['turns']) if t['kind']=='why'}


def check(row, question):
    ep, turn = cases[row['flat_turn']]
    assert row['seed']==ep['seed'] and row['target']=='Why what?'
    assert row['current_question']==question and row['previous_question']==''
    assert row['generated']==(row['raw'].split('\n')[0].strip() or '...')
    normalized = ' '.join(row['generated'].lower().strip().rstrip('.!?').split())
    assert row['correct']==(normalized=='why what')
    payload = {'observation':turn['observation'], 'memories':turn['memories'],
               'input_token_ids':row['input_token_ids'], 'current_question':question, 'previous_question':''}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',',':')).encode()).hexdigest()
    assert row['digest']==digest


result, expected_attempts = {}, {}
for arm in p['heads']:
    original = json.loads((ROOT/f'{arm}-original.json').read_text())
    familiar = json.loads((ROOT/f'{arm}-familiar.json').read_text())
    repeat = json.loads((ROOT/f'{arm}-repeat.json').read_text())
    for phase, records in [('original',original),('familiar',familiar),('repeat',repeat)]:
        for row in records:
            key = (arm,phase,row['flat_turn'],row['current_question'])
            assert key not in expected_attempts
            expected_attempts[key] = row
    archive = [t for ep in json.loads(Path(p['archives'][arm]).read_text()) for t in ep['turns']]
    assert len(original)==32 and {r['flat_turn'] for r in original}==set(cases)
    assert len(familiar)==64 and {(r['flat_turn'],r['current_question']) for r in familiar}=={(i,q) for i in cases for q in p['familiar_questions']}
    for row in original:
        check(row,cases[row['flat_turn']][1]['question'])
        assert row['generated']==archive[row['flat_turn']]['generated']
        assert row['correct']==archive[row['flat_turn']]['correct']
    for row in familiar:
        check(row,row['current_question'])
    for row in repeat:
        reference = next(r for r in original+familiar if r['flat_turn']==row['flat_turn'] and r['current_question']==row['current_question'])
        assert all(row[k]==reference[k] for k in row if k!='seconds')
    assert len(repeat)==12
    assert {(r['flat_turn'],r['current_question']) for r in repeat} == {
        (i,q) for i in list(cases)[:4] for q in [cases[i][1]['question'],*p['familiar_questions']]}
    assert any(r['correct'] for r in original) and any(not r['correct'] for r in original)
    corrupted = copy.deepcopy(original[0])
    corrupted['input_token_ids'][0] += 1
    try:
        check(corrupted,corrupted['current_question'])
    except AssertionError:
        pass
    else:
        raise AssertionError('Corrupted input tokens were accepted')
    by_phrase = {}
    for question in p['familiar_questions']:
        paired = [(a,b) for a in original for b in familiar if a['flat_turn']==b['flat_turn'] and b['current_question']==question]
        assert len(paired)==32
        by_phrase[question] = {'correct':sum(b['correct'] for a,b in paired),
                              'rescues':sum(not a['correct'] and b['correct'] for a,b in paired),
                              'harms':sum(a['correct'] and not b['correct'] for a,b in paired)}
    result[arm] = {'original_correct':sum(r['correct'] for r in original), 'by_familiar_phrase':by_phrase,
                   'accepted_and_rejected_archive_controls_present':True, 'corrupted_input_digest_rejected':True}
attempts = [json.loads(line) for line in (ROOT/'attempts.jsonl').read_text().splitlines()]
assert len(attempts)==len(expected_attempts)==216
for row in attempts:
    key = (row['arm'],row['phase'],row['flat_turn'],row['current_question'])
    reference = expected_attempts.pop(key)
    assert row['raw']==[reference['raw']]
    assert all(row[k]==reference[k] for k in ['generated','input_token_ids','digest','previous_question'])
assert not expected_attempts
for name,digest in p['input_sha256'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
output = {'all_216_attempts_accounted_for':True,'all_input_files_unchanged':True,
          'arms':result,'claim_boundary':'Wording-only local replay, not a generalization result or model fix.'}
Path(__file__).with_name('recount.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output,indent=2))
