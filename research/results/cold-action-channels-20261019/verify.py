"""Independent factorial coverage, invariance, grading and paired-effect audit."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from mochi.experiments.terrarium_dialogue import equivalent

HERE = Path(__file__).parent
PLAN = Path('research/tasks/cold-action-channels-20261019.json')
ROOT = Path('runs/cold-action-channels-20261019')
p = json.loads(PLAN.read_text())
fixture = json.loads(Path(p['fixture']).read_text())
cases = {5*i+j:(ep,t) for i,ep in enumerate(fixture) for j,t in enumerate(ep['turns'])
         if t['kind'] in ['tried','happened']}
assert len(cases)==32
assert Counter(t['kind'] for ep,t in cases.values())=={'tried':16,'happened':16}
old_plan = json.loads(Path('research/tasks/cold-action-feature-replay-20261017.json').read_text())
assert p['familiar_questions']==old_plan['familiar_questions']
training = json.loads(Path('runs/language-coverage-20261016/contrast-rows.json').read_text())
for kind in p['familiar_questions']:
    counts = sorted(Counter(t['question'] for t in training if t['kind']==kind).items(),key=lambda x:(-x[1],x[0]))[:2]
    assert [list(c) for c in counts]==p['selection_counts'][kind]
    assert [q for q,n in counts]==p['familiar_questions'][kind]


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def check(row):
    ep,turn = cases[row['flat_turn']]
    assert row['seed']==ep['seed'] and row['target']==turn['target'] and row['kind']==turn['kind']
    familiar = row['familiar_question']
    assert (row['cell']=='OO' and familiar is None) or (
        row['cell'] in ['OF','FO','FF'] and familiar in p['familiar_questions'][turn['kind']])
    text = turn['question'] if row['cell'][0]=='O' else familiar
    feature = turn['question'] if row['cell'][1]=='O' else familiar
    assert row['current_question']==row['text_question']==text and row['feature_question']==feature
    assert row['previous_question']==''
    assert all(len(values)==1 for values in row['capture'].values())
    assert row['generated']==(row['capture']['raw'][0].split('\n')[0].strip() or '...')
    assert row['correct']==equivalent(row['generated'],turn['target'])
    common = {'observation':turn['observation'],'memories':turn['memories'],
              'input_token_ids':row['input_token_ids'],'previous_question':''}
    assert row['digest']==digest({**common,'current_question':text})
    assert row['channel_digest']==digest({**common,'text_question':text,'feature_question':feature})


all_rows = []
for phase in ['controls','mixed','repeat']:
    for arm in p['heads']:
        rows = json.loads((ROOT/f'{arm}-{phase}.json').read_text())
        selected = list(cases)[:p['repeat_cases']] if phase=='repeat' else list(cases)
        expected = {(i,cell,q) for i in selected for cell,q in
                    ([('OO',None)] if phase!='mixed' else [])+
                    [(cell,q) for q in p['familiar_questions'][cases[i][1]['kind']] for cell in
                     (['OF'] if phase=='controls' else ['FO','FF'] if phase=='mixed' else ['OF','FO','FF'])]}
        assert len(rows)==len(expected)
        assert {(r['flat_turn'],r['cell'],r['familiar_question']) for r in rows}==expected
        for row in rows:
            assert row['arm']==arm and row['phase']==phase
            check(row)
            if phase=='controls':
                source_phase = 'controls' if row['cell']=='OO' else 'mixed'
                archive = json.loads((Path(p['previous_root'])/f'{arm}-{source_phase}.json').read_text())
                old = next(r for r in archive if all(row[k]==r[k] for k in ['flat_turn','cell','familiar_question']))
                assert all(row[k]==old[k] for k in row if k not in ['seconds','phase'])
            if phase=='repeat':
                old = next(r for r in all_rows if all(row[k]==r[k] for k in ['arm','flat_turn','cell','familiar_question']))
                assert all(row[k]==old[k] for k in row if k not in ['phase','seconds'])
        all_rows.extend(rows)
attempts = [json.loads(line) for line in (ROOT/'attempts.jsonl').read_text().splitlines()]
assert attempts==all_rows and len(all_rows)==504
primary = [r for r in all_rows if r['phase']!='repeat']
original = {(r['arm'],r['flat_turn']):r for r in primary if r['cell']=='OO'}
summary, input_hashes = {}, {}
for arm,expected in [('baseline',25),('novel',19)]:
    assert sum(original[arm,i]['correct'] for i in cases)==expected
    arm_summary = {}
    for kind in ['tried','happened']:
        indices = [i for i,(ep,t) in cases.items() if t['kind']==kind]
        arm_summary[kind] = {'original_correct':sum(original[arm,i]['correct'] for i in indices),'phrases':[]}
        for phrase in p['familiar_questions'][kind]:
            grouped = {(r['flat_turn'],r['cell']):r for r in primary
                       if r['arm']==arm and r['familiar_question']==phrase}
            assert len(grouped)==48
            transfer = Counter()
            result = {'question':phrase,'cells':{}}
            for i in indices:
                cells = {'OO':original[arm,i],**{cell:grouped[i,cell] for cell in ['OF','FO','FF']}}
                assert len({r['capture']['sensory'][0] for r in cells.values()})==1
                for a,b in [('OO','OF'),('FO','FF')]:
                    assert cells[a]['input_token_ids']==cells[b]['input_token_ids']
                    assert cells[a]['capture']['first_hidden']==cells[b]['capture']['first_hidden']
                for a,b in [('OO','FO'),('OF','FF')]:
                    assert cells[a]['capture']['words']==cells[b]['capture']['words']
                assert cells['OO']['input_token_ids']!=cells['FF']['input_token_ids']
                assert cells['OO']['capture']['first_hidden']!=cells['FF']['capture']['first_hidden']
                assert cells['OO']['capture']['words']!=cells['FF']['capture']['words']
                for cell,row in cells.items():
                    key = (i,row['text_question'],row['feature_question'])
                    values = (row['input_token_ids'],row['capture']['sensory'],row['capture']['first_hidden'],row['capture']['words'])
                    if key in input_hashes: assert input_hashes[key]==values
                    input_hashes[key] = values
                if not cells['OO']['correct'] and cells['FF']['correct']:
                    text,features = cells['FO']['correct'],cells['OF']['correct']
                    transfer['both_singly_sufficient' if text and features else 'text_only_sufficient' if text else
                             'feature_only_sufficient' if features else 'joint_required'] += 1
            for cell in ['OF','FO','FF']:
                selected_rows = [grouped[i,cell] for i in indices]
                result['cells'][cell] = {'correct':sum(r['correct'] for r in selected_rows),
                    'rescued':[r['flat_turn'] for r in selected_rows if r['correct'] and not original[arm,r['flat_turn']]['correct']],
                    'harmed':[r['flat_turn'] for r in selected_rows if not r['correct'] and original[arm,r['flat_turn']]['correct']]}
            result['OO_failed_FF_passed_transfer'] = dict(transfer)
            arm_summary[kind]['phrases'].append(result)
    summary[arm] = arm_summary
harms = [i for i in cases if original['baseline',i]['correct'] and not original['novel',i]['correct']]
assert harms==[69,99,128,129,159,188]
regressions = [{'flat_turn':i,'kind':cases[i][1]['kind'],'target':cases[i][1]['target'],
                'original_novel':original['novel',i]['generated'],
                'replies':[{'question':r['familiar_question'],'cell':r['cell'],'generated':r['generated'],'correct':r['correct']}
                           for r in primary if r['arm']=='novel' and r['flat_turn']==i and r['cell']!='OO']}
               for i in harms]
for field in ['feature_question','input_token_ids']:
    corrupt = copy.deepcopy(primary[0])
    if field=='feature_question': corrupt[field] += ' tampered'
    else: corrupt[field].append(999)
    try: check(corrupt)
    except AssertionError: pass
    else: raise AssertionError('Corrupted record accepted: '+field)
for name,expected in p['input_sha256'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected
assert hashlib.sha256(Path(p['reserved_path']).read_bytes()).hexdigest()==p['reserved_sha256']
execution = json.loads((ROOT/'execution.json').read_text())
assert execution['protocol_sha256']==hashlib.sha256(PLAN.read_bytes()).hexdigest()
assert execution['calls']==504 and len(execution['parameter_receipts'])==6
assert all(r['all_parameters_unchanged'] for r in execution['parameter_receipts'])
for arm in p['heads']:
    assert len({r['parameter_sha256'] for r in execution['parameter_receipts'] if r['arm']==arm})==1
assert execution['clean_loader_repeats_exact'] and execution['actual_question_features_verified']
output = {'all_504_attempts_accounted_for':True,'all_192_prior_OO_OF_controls_exact':True,
          'clean_loader_56_repeats_exact':True,'actual_input_tensor_factorial_invariants_pass':True,
          'cross_head_input_invariants_pass':True,'corrupted_feature_and_token_records_rejected':True,
          'all_input_files_unchanged':True,'arms':summary,'six_regressions':regressions,
          'scope':'Consumed90000 conditional wording-channel replay. No runtime/generalization/global localization/promotion claim.'}
(HERE/'recount.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output,indent=2))
