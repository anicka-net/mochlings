"""Retrospective descriptive audit of consumed fixtures; no rescoring or tuning."""
import json
from pathlib import Path
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_retention_scale import ROOT


def assertion(text):
    text = ' '.join(text.lower().strip().rstrip('.!?').split())
    return text.removeprefix('because ')


def main():
    result = {}
    for scope in ['fresh', 'cold']:
        paths = [ROOT/a/f'{scope}-transcripts.json' for a in ['baseline', 'retained']]
        left, right = [[t for e in json.loads(path.read_text()) for t in e['turns']] for path in paths]
        changes = []
        for i, (a,b) in enumerate(zip(left,right,strict=True)):
            assert (a['question'],a['target'],a['kind']) == (b['question'],b['target'],b['kind'])
            if a['generated'] != b['generated']:
                changes.append({'flat_turn':i,'kind':a['kind'],'question':a['question'],
                    'target':a['target'],'baseline':a['generated'],'retained':b['generated'],
                    'baseline_correct':a['correct'],'retained_correct':b['correct'],
                    'same_assertion_after_optional_because':assertion(a['generated']) == assertion(b['generated'])})
        result[scope] = {'input_sha256':{str(path):sha256_file(path) for path in paths},
            'rescues':sum(not a['correct'] and b['correct'] for a,b in zip(left,right,strict=True)),
            'harms':sum(a['correct'] and not b['correct'] for a,b in zip(left,right,strict=True)),
            'changed_replies':changes}
    output = {'scope':'Retrospective endpoint comparison after frozen scoring. Prior histories can differ. Because-prefix tag describes literal assertion preservation, not a replacement grader; all recorded gates remain unchanged.',
              'comparisons':result}
    Path(__file__).with_name('paired-changes.json').write_text(json.dumps(output,indent=2)+'\n')
    print({k:{'rescues':v['rescues'],'harms':v['harms'],'changed_replies':len(v['changed_replies'])} for k,v in result.items()},flush=True)


if __name__ == '__main__':
    main()
