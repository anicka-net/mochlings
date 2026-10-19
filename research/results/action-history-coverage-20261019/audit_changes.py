"""Retrospective endpoint changes; descriptive only, no new grading or tuning."""
import hashlib
import json
from pathlib import Path

ROOT=Path('runs/action-history-coverage-20261019')


def assertion(text):
    return ' '.join(text.lower().strip().rstrip('.!?').split()).removeprefix('because ')


output={}
for arm in ['control','coverage']:
    output[arm]={}
    for scope in ['fresh','cold']:
        paths=[ROOT/a/f'{scope}-transcripts.json' for a in ['baseline',arm]]
        left,right=[[t for e in json.loads(p.read_text()) for t in e['turns']] for p in paths]
        changes=[]
        for i,(a,b) in enumerate(zip(left,right,strict=True)):
            assert (a['question'],a['target'],a['kind'])==(b['question'],b['target'],b['kind'])
            if a['generated']!=b['generated']:
                changes.append({'flat_turn':i,'kind':a['kind'],'question':a['question'],'target':a['target'],
                    'baseline':a['generated'],'updated':b['generated'],'baseline_correct':a['correct'],
                    'updated_correct':b['correct'],'same_assertion_after_optional_because':assertion(a['generated'])==assertion(b['generated'])})
        output[arm][scope]={'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'rescues':sum(not a['correct'] and b['correct'] for a,b in zip(left,right,strict=True)),
            'harms':sum(a['correct'] and not b['correct'] for a,b in zip(left,right,strict=True)),
            'changed_replies':changes}
result={'scope':'Post-hoc endpoint changes on the consumed92000 fixture. Fresh histories may differ; not matched-prefix causality. Because-prefix tag is a literal diagnostic, not a replacement grader.',
        'comparisons':output}
Path(__file__).with_name('paired-changes.json').write_text(json.dumps(result,indent=2)+'\n')
for arm,scopes in output.items():
    for scope,r in scopes.items():
        print(arm,scope,r['rescues'],r['harms'],'same-assertion flips',sum(t['same_assertion_after_optional_because'] and t['baseline_correct']!=t['updated_correct'] for t in r['changed_replies']))
print('coverage cold harms',[t for t in output['coverage']['cold']['changed_replies'] if t['baseline_correct'] and not t['updated_correct']])
