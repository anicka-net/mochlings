"""Conditional one-prior-pair context diagnostic on consumed transcripts."""
import json
from pathlib import Path
import time
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import replay_turn,validate_inputs
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.experiments.terrarium_repair import write_json
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PLAN=Path('research/tasks/recent-history-plan-20261014.json')
ROOT=Path('runs/recent-history-20261014')


def last_pair(episode,index,replies):
    if len(replies)!=index:raise ValueError('Prior reply count must match index')
    if not 0<=index<len(episode['turns']):raise IndexError(index)
    start=max(0,index-1)
    return {**episode,'turns':episode['turns'][start:index+1]},index-start,replies[start:index]


def main():
    plan=json.loads(PLAN.read_text())
    for p,h in plan['input_sha256'].items():assert sha256_file(Path(p))==h,p
    eps=json.loads(Path(plan['episodes']).read_text());archive=json.loads(Path(plan['archive']).read_text())
    validate_inputs(eps,archive,plan['seeds']);warm={r['seed']:r for r in json.loads(Path(plan['warm_archive']).read_text())}
    assert set(warm)==set(plan['seeds'])
    torch.set_num_threads(2);brain=TerrariumSession(checkpoint_path=plan['checkpoint'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    brain.eval();brain.requires_grad_(False);before=frozen_digest(brain)
    ROOT.mkdir(exist_ok=False);rows=[];start=time.perf_counter()
    with torch.no_grad():
        for ep,ar in zip(eps,archive,strict=True):
            turns=list(ep['turns']);last={**turns[-1],'question':'Hi!','target':'Hi!','kind':'greeting'}
            fixture={**ep,'turns':turns+[last]};prior=[t['generated'] for t in ar['turns']]
            for index in range(6):
                assert time.perf_counter()-start<plan['wall_seconds']
                turn=fixture['turns'][index];replies=prior[:index];result={}
                for arm in ['full','last_pair']:
                    source,i,p=(fixture,index,replies) if arm=='full' else last_pair(fixture,index,replies)
                    r=replay_turn(brain,source,i,p,observation_decode=Observation.from_dict,memory_decode=Engram.from_dict)._asdict()
                    r['correct']=equivalent(r['generated'],turn['target']);result[arm]=r
                full=result['full'];recent=result['last_pair']
                expected=ar['turns'][index]['generated'] if index<5 else warm[ep['seed']]['generated']
                assert full['generated']==expected
                if index==5:assert full['input_token_ids']==warm[ep['seed']]['input_token_ids']
                assert full['current_question']==recent['current_question'] and full['previous_question']==recent['previous_question']
                assert full['input_token_ids'][-len(recent['input_token_ids']):]==recent['input_token_ids']
                if index<2:
                    assert full['input_token_ids']==recent['input_token_ids'] and full['generated']==recent['generated']
                rows.append({'seed':ep['seed'],'turn_index':index,'population':'fresh' if index<5 else 'warm','kind':turn['kind'],'question':turn['question'],'target':turn['target'],'arms':result})
    assert frozen_digest(brain)==before
    write_json(ROOT/'rows.json',rows);summary={}
    for population in ['fresh','warm']:
        selected=[r for r in rows if r['population']==population]
        summary[population]={arm:{'correct':sum(r['arms'][arm]['correct'] for r in selected),'total':len(selected),
            'rescues':sum(not r['arms']['full']['correct'] and r['arms'][arm]['correct'] for r in selected),
            'harms':sum(r['arms']['full']['correct'] and not r['arms'][arm]['correct'] for r in selected),
            'by_kind':{k:{'correct':sum(r['arms'][arm]['correct'] for r in selected if r['kind']==k),'total':sum(r['kind']==k for r in selected)} for k in sorted({r['kind'] for r in selected})}} for arm in ['full','last_pair']}
    write_json(ROOT/'summary.json',{'scores':summary,'baseline_replays_exact':len(rows),'parameters_exact':True,'seconds':time.perf_counter()-start,
        'protocol_sha256':sha256_file(PLAN),'raw_sha256':sha256_file(ROOT/'rows.json'),'scope':plan['claim_boundary']})
    print(summary)


if __name__=='__main__':main()
