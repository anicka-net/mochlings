"""Versioned evidence repair: exact replay of every memory-bearing recorded call."""
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_body_gated_logits import load_gated
from mochi.experiments.terrarium_description_specificity import tensor_sha
from mochi.experiments.terrarium_dialogue_audit import replay_turn
from mochi.experiments.terrarium_familiar_exchanges import questions
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation

PLAN=Path('research/tasks/familiar-memory-audit-20261019.json')
ROOT=Path('runs/familiar-memory-audit-20261019')


def main():
    p=json.loads(PLAN.read_text())
    for path,digest in p['input_sha256'].items():assert sha256_file(Path(path))==digest,path
    original=json.loads(Path(p['original_plan']).read_text())
    for path,digest in original['input_sha256'].items():assert sha256_file(Path(path))==digest,path
    records=list(map(json.loads,Path(p['original_attempts']).read_text().splitlines()))
    index={(r['phase'],r['arm'],r['condition'],r['seed'],r['turn']):r for r in records}
    consumed=json.loads(Path(original['consumed_fixture']).read_text())
    fresh=json.loads(Path(original['fresh_fixture']).read_text())
    fixtures={}
    for phase in ['controls','fresh','repeat']:
        fixture=consumed if phase=='controls' else fresh if phase=='fresh' else fresh[:3]
        for condition in ['original'] if phase=='controls' else ['original','familiar1','familiar2']:
            for ep in questions(fixture,original['selected'],condition):fixtures[phase,condition,ep['seed']]=ep
    selected=[]
    empty=set()
    for r in records:
        ep=fixtures[r['phase'],r['condition'],r['seed']]
        group=(r['phase'],r['arm'],r['condition'])
        if ep['turns'][r['turn']]['memories']:
            selected.append(r)
        elif group not in empty:
            empty.add(group);selected.append(r)
    assert len(selected)==134
    ROOT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    started=time.perf_counter();receipts=[]
    for arm,path in original['heads'].items():
        brain=load_gated(json.loads(Path(original['training_plan']).read_text()),Path(path))
        assert not any(v.requires_grad for v in brain.parameters())
        before=frozen_digest(brain);completed=0
        original_receipt=json.loads(Path('runs/familiar-exchanges-20261019/execution.json').read_text())
        assert before==next(r['parameter_sha256'] for r in original_receipt['receipts'] if r['arm']==arm)
        for old in [r for r in selected if r['arm']==arm]:
            assert time.perf_counter()-started<p['wall_seconds']
            phase,condition,seed,j=old['phase'],old['condition'],old['seed'],old['turn']
            ep=fixtures[phase,condition,seed];turn=ep['turns'][j]
            prior=[index[phase,arm,condition,seed,k]['generated'] for k in range(j)]
            capture={'raw':[],'token_ids':[],'first_inputs':None,'memory':[]}
            generate,logits,project=brain.generate_grounded_speech,brain.speech_logits,brain.memory_projector.project_engrams
            def speech(h,f,u=None):
                if capture['first_inputs'] is None:
                    capture['first_inputs']={k:tensor_sha(v) for k,v in [('hidden',h),('sensory',f),('words',u)]}
                value=logits(h,f,u);decision=value.clone();ids=brain.speech_start_head.token_ids
                assert not bool(brain.speech_start_head.vocabulary_only)
                if not capture['token_ids'] and bool((ids>=0).all()):decision[:,ids]+=brain.speech_start_head(f[:,:4])
                capture['token_ids'].append(int(decision.argmax(-1).item()))
                return value
            def generated(*args,**kwargs):
                raw=generate(*args,**kwargs);capture['raw'].append(raw);return raw
            def projected(batch,*args,**kwargs):
                assert len(batch)==1 and [m.to_dict() for m in batch[0]]==turn['memories']
                emb,mask=project(batch,*args,**kwargs)
                capture['memory'].append({'embedding':tensor_sha(emb),'mask':tensor_sha(mask)})
                return emb,mask
            with patch.object(brain,'speech_logits',speech),patch.object(brain,'generate_grounded_speech',generated),patch.object(brain.memory_projector,'project_engrams',projected),torch.no_grad():
                result=replay_turn(brain,ep,j,prior,observation_decode=Observation.from_dict,memory_decode=Engram.from_dict)
            row={k:old[k] for k in ['phase','arm','condition','seed','turn']}
            row.update({'capture':capture,**result._asdict()})
            with (ROOT/'attempts.jsonl').open('a') as output:output.write(json.dumps(row)+'\n')
            assert all(row[k]==old[k] for k in ['generated','input_token_ids','current_question','previous_question','digest'])
            assert {**capture,'memory':[]}==old['capture']
            assert len(capture['memory'])==bool(turn['memories'])
            completed+=1
        assert before==frozen_digest(brain)
        receipts.append({'arm':arm,'calls':completed,'parameter_sha256':before,'unchanged':True})
        print(arm,completed,'exact replays with corrected memory capture',flush=True)
        del brain
    for path,digest in p['input_sha256'].items():assert sha256_file(Path(path))==digest,path
    assert sha256_file(Path(original['reserved_path']))==original['reserved_sha256']
    (ROOT/'execution.json').write_text(json.dumps({'calls':134,'memory_bearing_calls':120,'empty_controls':14,
        'seconds':time.perf_counter()-started,'receipts':receipts,'protocol_sha256':sha256_file(PLAN)},indent=2)+'\n')


if __name__=='__main__':main()
