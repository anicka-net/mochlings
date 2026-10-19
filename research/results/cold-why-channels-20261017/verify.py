"""Independent factorial coverage, input-invariance and outcome recount."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

PLAN = Path('research/tasks/cold-why-channels-20261017.json')
ROOT = Path('runs/cold-why-channels-20261017')
p = json.loads(PLAN.read_text())
fixture = json.loads(Path(p['fixture']).read_text())
cases = {5*i+j:(ep,t) for i,ep in enumerate(fixture) for j,t in enumerate(ep['turns']) if t['kind']=='why'}


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def check(row):
    ep,turn = cases[row['flat_turn']]
    assert row['seed']==ep['seed'] and row['target']=='Why what?' and row['previous_question']==''
    familiar = row['familiar_question']
    assert (row['cell']=='OO' and familiar is None) or familiar in p['familiar_questions']
    text = turn['question'] if row['cell'][0]=='O' else familiar
    feature = turn['question'] if row['cell'][1]=='O' else familiar
    assert row['current_question']==row['text_question']==text and row['feature_question']==feature
    assert all(len(values)==1 for values in row['capture'].values())
    assert row['generated']==(row['capture']['raw'][0].split('\n')[0].strip() or '...')
    assert row['correct']==(' '.join(row['generated'].lower().strip().rstrip('.!?').split())=='why what')
    common = {'observation':turn['observation'],'memories':turn['memories'],
              'input_token_ids':row['input_token_ids'],'previous_question':''}
    assert row['digest']==digest({**common,'current_question':text})
    assert row['channel_digest']==digest({**common,'text_question':text,'feature_question':feature})


all_rows, summary, input_hashes = [], {}, {}
for phase in ['controls','mixed','repeat']:
    for arm in p['heads']:
        rows = json.loads((ROOT/f'{arm}-{phase}.json').read_text())
        selected = list(cases)[:p['repeat_cases']] if phase=='repeat' else list(cases)
        specifications = [('OO',None)] if phase!='mixed' else []
        specifications += [(cell,q) for q in p['familiar_questions'] for cell in
                           (['FF'] if phase=='controls' else ['FO','OF'] if phase=='mixed' else ['FF','FO','OF'])]
        assert len(rows)==len(selected)*len(specifications)
        assert {(r['flat_turn'],r['cell'],r['familiar_question']) for r in rows}=={
            (i,cell,q) for i in selected for cell,q in specifications}
        for row in rows:
            assert row['arm']==arm and row['phase']==phase
            check(row)
            if phase=='controls':
                source_phase = 'original' if row['cell']=='OO' else 'familiar'
                previous = json.loads((Path(p['previous_root'])/f'{arm}-{source_phase}.json').read_text())
                reference = next(r for r in previous if r['flat_turn']==row['flat_turn'] and r['current_question']==row['text_question'])
                assert all(row[k]==reference[k] for k in ['generated','correct','input_token_ids','digest'])
                assert row['capture']['raw']==[reference['raw']]
            if phase=='repeat':
                reference = next(r for r in all_rows if all(r[k]==row[k] for k in ['arm','flat_turn','cell','familiar_question']))
                assert all(row[k]==reference[k] for k in row if k not in ['seconds','phase'])
        all_rows.extend(rows)
attempts = [json.loads(line) for line in (ROOT/'attempts.jsonl').read_text().splitlines()]
assert attempts==all_rows and len(all_rows)==504
primary = [r for r in all_rows if r['phase']!='repeat']
for arm in p['heads']:
    records = [r for r in primary if r['arm']==arm]
    oo = {r['flat_turn']:r for r in records if r['cell']=='OO'}
    assert sum(r['correct'] for r in oo.values()) in [24,8]
    result = {}
    for q in p['familiar_questions']:
        grouped = {(r['flat_turn'],r['cell']):r for r in records if r['familiar_question']==q}
        transfers = Counter()
        for i in cases:
            cells = {'OO':oo[i],**{cell:grouped[i,cell] for cell in ['FF','FO','OF']}}
            assert len({r['capture']['sensory'][0] for r in cells.values()})==1
            for a,b in [('OO','OF'),('FO','FF')]:
                assert cells[a]['input_token_ids']==cells[b]['input_token_ids']
                assert cells[a]['capture']['first_hidden']==cells[b]['capture']['first_hidden']
            for a,b in [('OO','FO'),('OF','FF')]:
                assert cells[a]['capture']['words']==cells[b]['capture']['words']
            assert cells['OO']['capture']['first_hidden']!=cells['FF']['capture']['first_hidden']
            assert cells['OO']['capture']['words']!=cells['FF']['capture']['words']
            for cell,row in cells.items():
                key = (i,row['text_question'],row['feature_question'])
                values = (row['capture']['sensory'],row['capture']['first_hidden'],row['capture']['words'],row['input_token_ids'])
                if key in input_hashes: assert input_hashes[key]==values
                input_hashes[key] = values
            if not cells['OO']['correct'] and cells['FF']['correct']:
                a,b = cells['FO']['correct'],cells['OF']['correct']
                transfers['both_singly_sufficient' if a and b else 'text_only_sufficient' if a else 'features_only_sufficient' if b else 'joint_required'] += 1
        result[q] = {'correct':{'OO':sum(r['correct'] for r in oo.values()),**{
                       cell:sum(grouped[i,cell]['correct'] for i in cases) for cell in ['FF','FO','OF']}},
                     'OO_failed_FF_passed_transfer':dict(transfers)}
    summary[arm] = result
corrupt = copy.deepcopy(primary[0]);corrupt['feature_question'] += ' tampered'
try:
    check(corrupt)
except AssertionError:
    pass
else:
    raise AssertionError('Corrupted feature-channel record accepted')
for name,expected in p['input_sha256'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected
output = {'all_504_attempts_accounted_for':True,'actual_input_tensor_factorial_invariants_pass':True,
          'all_192_concordant_controls_match_previous':True,
          'identical_first_inputs_across_heads':True,'both_channels_actually_vary':True,
          'corrupted_feature_record_rejected':True,'all_input_files_unchanged':True,
          'arms':summary,'scope':'Consumed cold Why input-channel interventions; mixed inputs are OOD. No global locus, model fix or generalization claim.'}
Path(__file__).with_name('recount.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output,indent=2))
