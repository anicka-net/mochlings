"""Proposed offline body-Why supervision, never a runtime response controller.

Use the actual supported claim, including a truthful non-priority drive.
These authored targets describe a finite curriculum, not general semantics.
"""
import hashlib
import json
from pathlib import Path
from mochi.experiments.terrarium_dialogue import equivalent

ROOT = Path(__file__).parent


def target(body, previous_kind, previous_reply, context_complete=True):
    if not context_complete or previous_reply is None:
        return 'Why what?'
    hungry, sleepy = body['hunger'] >= .35, body['fatigue'] >= .85
    if previous_kind in ('hungry', 'sleepy'):
        active = hungry if previous_kind == 'hungry' else sleepy
        word = previous_kind
        if equivalent(previous_reply, 'Yes.') and active:
            return f'Because I am {word}.'
        if equivalent(previous_reply, 'No.') and not active:
            return f'I am not {word}.'
        return 'Why what?'
    if previous_kind not in ('state', 'need'):
        return 'Why what?'
    claims = [('I am hungry.', hungry, 'Because I am hungry.'),
              ('I am sleepy.', sleepy, 'Because I am sleepy.'),
              ('I am ready to play.', not hungry and not sleepy, 'Because I am curious.')]
    if previous_kind == 'need':
        claims = [(text, support, answer) for text, (_, support, answer) in zip(
            ('I want to eat.', 'I want to rest.', 'I want to play.'), claims, strict=True)]
    for text, supported, answer in claims:
        if equivalent(previous_reply, text):
            return answer if supported else 'Why what?'
    return 'Why what?'


def self_check():
    cases = [
        (.65,.15,'hungry','Yes.','Because I am hungry.'),
        (.15,.15,'hungry','No.','I am not hungry.'),
        (.65,.15,'hungry','No.','Why what?'),
        (.15,.9,'sleepy','Yes.','Because I am sleepy.'),
        (.15,.15,'sleepy','No.','I am not sleepy.'),
        (.15,.15,'sleepy','Yes.','Why what?'),
        (.65,.9,'state','I am hungry.','Because I am hungry.'),
        (.65,.9,'state','I am sleepy.','Because I am sleepy.'),
        (.65,.9,'need','I want to eat.','Because I am hungry.'),
        (.65,.9,'need','I want to rest.','Because I am sleepy.'),
        (.15,.15,'state','I am ready to play.','Because I am curious.'),
        (.15,.15,'need','I want to play.','Because I am curious.'),
        (.65,.9,'need','I want to play.','Why what?'),
        (.15,.15,'state','Maybe.','Why what?'),
        (.15,.15,None,None,'Why what?')]
    for h,f,kind,reply,expected in cases:
        assert target({'hunger':h,'fatigue':f},kind,reply)==expected,(h,f,kind,reply)
    assert target({'hunger':.65,'fatigue':.9},'hungry','Yes.',False)=='Why what?'
    records_path = Path('runs/body-context-curriculum-audit-20261020/why-records.json')
    records = json.loads(records_path.read_text())
    assert len(records)==2235
    for record in records:
        assert record['status'] in ('aligned','missing_context')
        answer = target(record['body'],record.get('previous_kind'),record.get('previous_reply'),
                        record['status']=='aligned')
        assert answer == record['target'],(record['source'],record['index'],answer)
    receipt = {'status':'post-inventory proposal; not a scoring or runtime change',
               'reference_case_provenance':'Assistant-authored, not human-reviewed',
               'reference_cases':len(cases)+1,'retained_source_why_labels':len(records),
               'source_records_sha256':hashlib.sha256(records_path.read_bytes()).hexdigest(),
               'policy_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'model_calls':0,'training_steps':0}
    (ROOT/'policy-v2-validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('PASS: 16 policy reference cases and all 2,235 existing Why labels retained; zero model calls.')


if __name__ == '__main__':
    self_check()
