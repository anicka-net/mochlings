"""Descriptive preceding-reply correctness, without conditioning interventions."""
import json
from pathlib import Path
from mochi.experiments import terrarium_body_gated_logits as ex

result={}
for mode in ['native','calibrated','raw','learned']:
    episodes=json.loads((ex.ROOT/mode/'fresh-transcripts.json').read_text())
    counts={'why_wrong_after_correct_reply':0,'why_wrong_after_wrong_reply':0,
            'why_correct_after_correct_reply':0,'why_correct_after_wrong_reply':0}
    wrong=[]
    for episode in episodes:
        for i,turn in enumerate(episode['turns']):
            if turn['kind']!='why':continue
            assert i>0
            previous=episode['turns'][i-1]
            key=f"why_{'correct' if turn['correct'] else 'wrong'}_after_{'correct' if previous['correct'] else 'wrong'}_reply"
            counts[key]+=1
            if not turn['correct']:
                wrong.append({'question':turn['question'],'generated':turn['generated'],'target':turn['target'],
                    'previous_question':previous['question'],'previous_generated':previous['generated'],
                    'previous_target':previous['target'],'previous_correct':previous['correct']})
    assert sum(counts.values())==32
    result[mode]={'counts':counts,'wrong_turns':wrong}
Path(__file__).with_name('why-context-audit.json').write_text(json.dumps({'arms':result,
    'scope':'Retrospective descriptive counts on the completed frozen comparison. Preceding actual generated replies, not canonical-prefix interventions; does not isolate model mechanism or judge other language.'},indent=2)+'\n')
print({k:v['counts'] for k,v in result.items()})
