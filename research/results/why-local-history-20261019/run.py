"""Frozen local-pair versus full-history Why replay; all consumed fresh-seed cases."""
from copy import deepcopy
import json
from pathlib import Path
import time
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_body_gated_logits import load_gated
from mochi.experiments.terrarium_description_specificity import tensor_sha
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import replay_turn
from mochi.experiments.terrarium_familiar_exchanges import questions
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation

PLAN=Path('research/tasks/why-local-history-20261019.json')
ROOT=Path('runs/why-local-history-20261019')


def main():
    p=json.loads(PLAN.read_text())
    for path,digest in p['input_sha256'].items():assert sha256_file(Path(path))==digest,path
    original=json.loads(Path(p['exchange_plan']).read_text())
    fixture=json.loads(Path(original['fresh_fixture']).read_text())
    prior=list(map(json.loads,Path(p['prior_attempts']).read_text().splitlines()))
    index={(r['arm'],r['condition'],r['seed'],r['turn']):r for r in prior if r['phase']=='fresh'}
    cases=[]
    for condition in ['original','familiar1','familiar2']:
        for ep in questions(fixture,original['selected'],condition):
            for j,t in enumerate(ep['turns']):
                if t['kind']=='why':
                    assert j>0 and not t['memories']
                    cases.append((condition,ep,j))
    assert equivalent('Because I am hungry.','Because I am hungry.') and not equivalent('bad reply','Because I am hungry.')
    assert len(cases)==48
    ROOT.mkdir(exist_ok=False);torch.set_num_threads(2)
    started=time.perf_counter();records=[];receipts=[]
    for phase in ['controls','local','repeat']:
        for arm,path in original['heads'].items():
            brain=load_gated(json.loads(Path(original['training_plan']).read_text()),Path(path))
            assert not any(v.requires_grad for v in brain.parameters())
            before=frozen_digest(brain);completed=0
            for condition,ep,j in cases:
                for history in (['full'] if phase=='controls' else ['local'] if phase=='local' else ['full','local']):
                    assert time.perf_counter()-started<p['wall_seconds']
                    seed=ep['seed'];turn=ep['turns'][j]
                    old=index[arm,condition,seed,j]
                    replies=[index[arm,condition,seed,k]['generated'] for k in range(j)]
                    episode=ep if history=='full' else {**ep,'turns':deepcopy(ep['turns'][j-1:j+1])}
                    replay_index=j if history=='full' else 1
                    replies=replies if history=='full' else replies[-1:]
                    capture={'raw':[],'token_ids':[],'first_inputs':None,'memory':[]}
                    generate,logits=brain.generate_grounded_speech,brain.speech_logits
                    def speech(h,f,u=None):
                        if capture['first_inputs'] is None:
                            capture['first_inputs']={k:tensor_sha(v) for k,v in [('hidden',h),('sensory',f),('words',u)]}
                        value=logits(h,f,u);decision=value.clone();ids=brain.speech_start_head.token_ids
                        assert not bool(brain.speech_start_head.vocabulary_only)
                        if not capture['token_ids'] and bool((ids>=0).all()):decision[:,ids]+=brain.speech_start_head(f[:,:4])
                        capture['token_ids'].append(int(decision.argmax(-1).item()));return value
                    def generated(*args,**kwargs):
                        assert kwargs['current_question']==turn['question']
                        assert kwargs['previous_question']==ep['turns'][j-1]['question']
                        assert kwargs['explicit_memories']==[]
                        value=generate(*args,**kwargs);capture['raw'].append(value);return value
                    with patch.object(brain,'speech_logits',speech),patch.object(brain,'generate_grounded_speech',generated),torch.no_grad():
                        result=replay_turn(brain,episode,replay_index,replies,observation_decode=Observation.from_dict,memory_decode=Engram.from_dict)
                    row={'phase':phase,'arm':arm,'condition':condition,'seed':seed,'turn':j,'history':history,
                         'target':turn['target'],'correct':equivalent(result.generated,turn['target']),
                         'previous_reply_correct':index[arm,condition,seed,j-1]['correct'],
                         'capture':capture,**result._asdict()}
                    with (ROOT/'attempts.jsonl').open('a') as output:output.write(json.dumps(row)+'\n')
                    if history=='full':
                        assert all(row[k]==old[k] for k in ['generated','input_token_ids','current_question','previous_question','digest','capture','correct','target'])
                    else:
                        assert all(capture['first_inputs'][k]==old['capture']['first_inputs'][k] for k in ['sensory','words'])
                    if phase=='repeat':
                        reference=next(r for r in records if all(r[k]==row[k] for k in ['arm','condition','seed','turn','history']))
                        assert all(row[k]==reference[k] for k in row if k not in ['phase','seconds'])
                    completed+=1;records.append(row)
            assert before==frozen_digest(brain)
            receipts.append({'phase':phase,'arm':arm,'calls':completed,'parameter_sha256':before,'unchanged':True})
            print(phase,arm,completed,flush=True);del brain
    assert len(records)==384
    for path,digest in p['input_sha256'].items():assert sha256_file(Path(path))==digest,path
    assert sha256_file(Path(original['reserved_path']))==original['reserved_sha256']
    (ROOT/'execution.json').write_text(json.dumps({'calls':384,'prior_exact_controls':96,'clean_repeats':192,
        'seconds':time.perf_counter()-started,'receipts':receipts,'protocol_sha256':sha256_file(PLAN)},indent=2)+'\n')


if __name__=='__main__':main()
