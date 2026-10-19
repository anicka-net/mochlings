"""Frozen exact-token replay of every source row supporting the Why cohort."""
import json
from pathlib import Path
import time
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_body_gated_logits import load_gated
from mochi.experiments.terrarium_description_specificity import tensor_sha
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation

PLAN=Path('research/tasks/why-supporting-rows-20261019.json')
ROOT=Path('runs/why-supporting-rows-20261019')


def main():
    p=json.loads(PLAN.read_text())
    for name,digest in p['input_sha256'].items():assert sha256_file(Path(name))==digest,name
    original=json.loads(Path(p['exchange_plan']).read_text())
    sources={name:json.loads(Path(name).read_text()) for name in original['training_rows']}
    ROOT.mkdir(exist_ok=False);torch.set_num_threads(2);start=time.perf_counter();records=[];receipts=[]
    assert equivalent('Because I am sleepy.','Because I am sleepy.') and not equivalent('bad reply','Because I am sleepy.')
    for phase in ['initial','repeat']:
        for arm,checkpoint in original['heads'].items():
            brain=load_gated(json.loads(Path(original['training_plan']).read_text()),Path(checkpoint))
            assert not any(v.requires_grad for v in brain.parameters())
            before=frozen_digest(brain)
            for name,index in p['selection']:
                assert time.perf_counter()-start<p['wall_seconds']
                row=sources[name][index]
                assert row['kind']=='why' and not row['memories'] and len(row['text_ids'])<=128
                brain.reset(seed=row['seed']);brain.context.append_tokens(row['text_ids'])
                assert brain.context.token_ids==row['text_ids']
                capture={'token_ids':[],'first_inputs':None}
                logits=brain.speech_logits
                def speech(h,f,u=None):
                    if capture['first_inputs'] is None:
                        capture['first_inputs']={k:tensor_sha(v) for k,v in [('hidden',h),('sensory',f),('words',u)]}
                    value=logits(h,f,u);decision=value.clone();ids=brain.speech_start_head.token_ids
                    assert not bool(brain.speech_start_head.vocabulary_only)
                    if not capture['token_ids'] and bool((ids>=0).all()):decision[:,ids]+=brain.speech_start_head(f[:,:4])
                    capture['token_ids'].append(int(decision.argmax(-1).item()));return value
                with patch.object(brain,'speech_logits',speech),torch.no_grad():
                    raw=brain.generate_grounded_speech(Observation.from_dict(row['observation']),explicit_memories=[Engram.from_dict(m) for m in row['memories']],temperature=0,max_new_tokens=16,current_question=row['question'],previous_question=row['previous_question'])
                cleaned=raw.split('\n')[0].strip() or '...'
                result={'phase':phase,'arm':arm,'source':name,'index':index,'seed':row['seed'],'question':row['question'],
                        'previous_question':row['previous_question'],'input_token_ids':list(brain.context.token_ids),
                        'target':row['target'],'raw':raw,'generated':cleaned,'correct':equivalent(cleaned,row['target']),
                        'capture':capture}
                with (ROOT/'attempts.jsonl').open('a') as output:output.write(json.dumps(result)+'\n')
                if phase=='repeat':
                    old=next(r for r in records if r['phase']=='initial' and r['arm']==arm and r['source']==name and r['index']==index)
                    assert all(result[k]==old[k] for k in result if k!='phase')
                records.append(result)
            assert before==frozen_digest(brain)
            receipts.append({'phase':phase,'arm':arm,'calls':40,'parameter_sha256':before,'unchanged':True})
            print(phase,arm,sum(r['correct'] for r in records if r['phase']==phase and r['arm']==arm),'/40',flush=True)
            del brain
    assert len(records)==160
    for name,digest in p['input_sha256'].items():assert sha256_file(Path(name))==digest,name
    assert sha256_file(Path(original['reserved_path']))==original['reserved_sha256']
    (ROOT/'execution.json').write_text(json.dumps({'calls':160,'clean_repeats':80,'seconds':time.perf_counter()-start,
        'receipts':receipts,'protocol_sha256':sha256_file(PLAN)},indent=2)+'\n')


if __name__=='__main__':main()
