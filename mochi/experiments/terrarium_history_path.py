"""Frozen retrospective history/previous-word-feature controls; no runtime change."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import replay_turn, validate_inputs
from mochi.experiments.terrarium_repair import write_json
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PLAN=Path('research/tasks/history-path-plan-20261012.json')
ROOT=Path('runs/history-path-20261012')
HISTORIES=('generated','gold','none')
PREVIOUS=('keep','zero')


def previous_features(vector, mode):
    if mode not in PREVIOUS or vector.ndim!=2 or vector.shape[1]%2:
        raise ValueError('Expected two concatenated word-feature vectors and keep/zero mode')
    result=vector.clone()
    if mode=='zero':
        result[:,result.shape[1]//2:]=0
    return result


def replay_condition(brain, episode, index, replies, history, previous):
    if history not in HISTORIES or previous not in PREVIOUS:
        raise ValueError('Unknown intervention')
    if len(replies)!=index:
        raise ValueError('Archive prefix length mismatch')
    feature_previous=episode['turns'][index-1]['question'] if index else ''
    current=episode['turns'][index]['question']
    ep=episode
    position=index
    prior=list(replies)
    if history=='gold':
        prior=[turn['target'] for turn in episode['turns'][:index]]
    elif history=='none':
        ep={**episode,'turns':[episode['turns'][index]]}
        position=0
        prior=[]
    original=brain.speech_utterance_features
    trace={}
    def features(samples):
        assert len(samples)==1 and samples[0]['question']==current
        # Keep original previous words even with no transcript: this is an
        # intentionally mismatched diagnostic that separates the two paths.
        vector=previous_features(original([{**samples[0],'previous_question':feature_previous}]),previous)
        half=vector.shape[1]//2
        trace.update(current_feature_sha256=hashlib.sha256(vector[:,:half].contiguous().cpu().numpy().tobytes()).hexdigest(),
            previous_feature_sha256=hashlib.sha256(vector[:,half:].contiguous().cpu().numpy().tobytes()).hexdigest(),
            previous_feature_zero=bool(torch.count_nonzero(vector[:,half:])==0),
            calls=trace.get('calls',0)+1)
        return vector
    with patch.object(brain,'speech_utterance_features',new=features):
        result=replay_turn(brain,ep,position,prior,observation_decode=Observation.from_dict,
            memory_decode=Engram.from_dict)._asdict()
    assert trace.pop('calls')==1
    return {**result,**trace,'history':history,'previous':previous,'feature_previous_question':feature_previous}


def checked_hashes(plan):
    for name,expected in plan['input_sha256'].items():
        assert sha256_file(Path(name))==expected,name
    assert sha256_file(Path(__file__))==plan['source_sha256']


def summarize(rows):
    summaries={}
    baseline={(r['checkpoint'],r['population'],r['seed'],r['turn_index']):r for r in rows
              if r['history']=='generated' and r['previous']=='keep'}
    assert len(baseline)==len(rows)//6
    for checkpoint,population in sorted({(r['checkpoint'],r['population']) for r in rows}):
        key=f'{checkpoint}/{population}'
        summaries[key]={}
        for history in HISTORIES:
            for previous in PREVIOUS:
                subset=[r for r in rows if r['checkpoint']==checkpoint and r['population']==population
                        and r['history']==history and r['previous']==previous]
                assert len(subset)==(240 if population=='fresh' else 48)
                summaries[key][f'{history}/{previous}']={
                    'correct':sum(r['correct'] for r in subset),'total':len(subset),
                    'rescued':sum(r['correct'] and not baseline[(checkpoint,population,r['seed'],r['turn_index'])]['correct'] for r in subset),
                    'harmed':sum(not r['correct'] and baseline[(checkpoint,population,r['seed'],r['turn_index'])]['correct'] for r in subset),
                    'by_kind':{k:{'correct':sum(r['correct'] for r in subset if r['kind']==k),
                                  'total':sum(r['kind']==k for r in subset)} for k in sorted({r['kind'] for r in subset})}}
    return summaries


def run(checkpoint):
    plan=json.loads(PLAN.read_text())
    checked_hashes(plan)
    output=ROOT/checkpoint
    output.mkdir(parents=True,exist_ok=False)
    source_root=Path(plan['input_root'])
    episodes=json.loads((source_root/'development.json').read_text())
    archive=json.loads((source_root/checkpoint/'fresh-transcripts.json').read_text())
    warm={row['seed']:row for row in json.loads((source_root/checkpoint/'warm-transcripts.json').read_text())}
    validate_inputs(episodes,archive,plan['seeds'])
    assert set(warm)==set(plan['seeds'])
    torch.set_num_threads(plan['threads'])
    brain=TerrariumSession(checkpoint_path=source_root/checkpoint/'candidate.pt',
        habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    brain.requires_grad_(False)
    parameter_digest=frozen_digest(brain)
    rows=[]
    with torch.no_grad():
        for population in plan['populations'][checkpoint]:
            for episode,transcript in zip(episodes,archive,strict=True):
                assert episode['seed']==transcript['seed']
                indices=range(5) if population=='fresh' else [5]
                ep=deepcopy(episode)
                if population=='warm':
                    turn=deepcopy(ep['turns'][-1]);turn.update(question='Hi!',target='Hi!',kind='greeting')
                    ep['turns'].append(turn)
                for index in indices:
                    turn=ep['turns'][index]
                    replies=[t['generated'] for t in transcript['turns'][:index]]
                    case_rows={}
                    for history in HISTORIES:
                        for previous in PREVIOUS:
                            replay=replay_condition(brain,ep,index,replies,history,previous)
                            row={**replay,'checkpoint':checkpoint,'population':population,'seed':ep['seed'],
                                 'turn_index':index,'kind':turn['kind'],'target':turn['target'],
                                 'correct':equivalent(replay['generated'],turn['target'])}
                            case_rows[history,previous]=row;rows.append(row)
                    baseline=case_rows['generated','keep']
                    expected=transcript['turns'][index] if population=='fresh' else warm[ep['seed']]
                    assert baseline['generated']==expected['generated'],(checkpoint,population,ep['seed'],index)
                    if population=='warm':
                        assert baseline['digest']==expected['digest']
                        assert baseline['input_token_ids']==expected['input_token_ids']
                    for history in HISTORIES:
                        kept=case_rows[history,'keep'];zero=case_rows[history,'zero']
                        assert kept['input_token_ids']==zero['input_token_ids']
                        assert zero['previous_feature_zero']
                    for previous in PREVIOUS:
                        assert len({case_rows[h,previous]['previous_feature_sha256'] for h in HISTORIES})==1
                    assert len({r['current_feature_sha256'] for r in case_rows.values()})==1
                if ep['seed']%8==7:
                    print(checkpoint,population,'through',ep['seed'], 'rows',len(rows),flush=True)
                write_json(output/'rows.partial.json',rows)
    assert frozen_digest(brain)==parameter_digest
    checked_hashes(plan)
    assert len(rows)==plan['generation_counts'][checkpoint]
    write_json(output/'rows.json',rows)
    write_json(output/'results.json',{'summaries':summarize(rows),'baseline_archive_exact':True,
        'path_separation_exact':True,'input_hashes_unchanged':True,'all_parameters_hash_unchanged':True,
        'reserved_evaluated':False,'scope':plan['scope']})
    print(summarize(rows),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',choices=['readout','attention'],required=True)
    args=parser.parse_args();run(args.checkpoint)


if __name__=='__main__':main()
