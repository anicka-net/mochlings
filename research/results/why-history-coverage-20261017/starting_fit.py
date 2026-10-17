"""Post-hoc training-set fit of the frozen pre-fit head; no tuning or held-out access."""
import json
from pathlib import Path
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_why_history_coverage as ex

p=json.loads(ex.PLAN.read_text());torch.set_num_threads(2)
brain=ex.study.gated.load_gated(p,Path(p['starting_candidate']))
assert sha256_file(Path(p['starting_candidate']))==p['experiment_input_sha256'][p['starting_candidate']]
result={}
for arm in ['control','novel']:
    data=ex.rows('why',arm);values=ex.cache('why',arm)
    with torch.no_grad():
        pred=torch.cat([brain.speech_logits(*[values[k][i:i+128] for k in ['hidden','sensory','utterances']]).argmax(-1)
                        for i in range(0,len(values['labels']),128)])
    offset=0;flags=[]
    for row in data:
        gold=brain.tokenizer.encode(row['target'],add_special_tokens=False)+[brain.tokenizer.eos_token_id]
        assert values['labels'][offset:offset+len(gold)].tolist()==gold
        flags.append(pred[offset:offset+len(gold)].tolist()==gold);offset+=len(gold)
    assert offset==len(pred)
    result[arm]={'whole_gold_plus_eos':sum(flags),'total':512,'cold':sum(flags[::2]),'warm':sum(flags[1::2])}
output={'candidate_sha256':sha256_file(Path(p['starting_candidate'])),'fits':result,
        'scope':'Retrospective measurement on locked training rows after fitting. No fitting, selection, gate or evaluation change.'}
Path(__file__).with_name('starting-fit.json').write_text(json.dumps(output,indent=2)+'\n')
print(output,flush=True)
