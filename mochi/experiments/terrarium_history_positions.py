"""Conditional warm-greeting controls separating history visibility and position."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import torch

from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_history_path import replay_condition
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_repair import write_json
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PLAN=Path('research/tasks/history-position-plan-20261012.json')
ROOT=Path('runs/history-position-20261012')
ARMS=('original','mask_history','none_early','none_late')


def alter_prefix(embeds,mask,positions,text_count,current_count,history_length,arm):
    if arm not in ARMS or current_count<=0 or text_count<current_count or history_length<0:
        raise ValueError('Invalid prefix intervention')
    start=embeds.size(1)-text_count
    if start<0 or mask.shape!=positions.shape or mask.size(1)!=embeds.size(1):
        raise ValueError('Prefix shape mismatch')
    if arm in ('original','mask_history') and text_count-current_count!=history_length:
        raise ValueError('Full history length mismatch')
    if arm in ('none_early','none_late') and text_count!=current_count:
        raise ValueError('Current-only token count mismatch')
    mask=mask.clone();positions=positions.clone()
    if arm=='mask_history':
        mask[:,start:start+history_length]=0
    if arm=='none_late':
        positions[:,start:]+=history_length
    return embeds,mask,positions


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run(checkpoint):
    plan=json.loads(PLAN.read_text())
    for name,expected in plan['input_sha256'].items():assert sha256_file(Path(name))==expected,name
    assert sha256_file(Path(__file__))==plan['source_sha256']
    root=Path(plan['input_root'])
    episodes=json.loads((root/'development.json').read_text())
    archive={r['seed']:r for r in json.loads((root/checkpoint/'fresh-transcripts.json').read_text())}
    warm={r['seed']:r for r in json.loads((root/checkpoint/'warm-transcripts.json').read_text())}
    assert [e['seed'] for e in episodes]==plan['seeds']
    output=ROOT/checkpoint;output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    brain=TerrariumSession(checkpoint_path=root/checkpoint/'candidate.pt',habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    assert bool(brain.speech_readout.use_text_query), 'Intervention assumes native final text query'
    brain.requires_grad_(False);before=frozen_digest(brain)
    rows=[]
    with torch.no_grad():
        for episode in episodes:
            ep={**episode,'turns':list(episode['turns'])}
            turn={**ep['turns'][-1],'question':'Hi!','target':'Hi!','kind':'greeting'}
            ep['turns'].append(turn)
            prior=[t['generated'] for t in archive[ep['seed']]['turns']]
            current_ids=brain.tokenizer.encode('Caretaker: Hi!\nMochi:',add_special_tokens=False)
            history_length=len(warm[ep['seed']]['input_token_ids'])-len(current_ids)
            assert warm[ep['seed']]['input_token_ids'][-len(current_ids):]==current_ids
            cases={}
            for arm in ARMS:
                original=brain.build_prefix_inputs
                trace={}
                def prefix(*args,**kwargs):
                    assert kwargs.get('query_type')=='speech'
                    text=kwargs.get('text_ids',args[1] if len(args)>1 else None)
                    assert text.shape[0]==1
                    embeds,mask,pos=alter_prefix(*original(*args,**kwargs),text.shape[1],len(current_ids),history_length,arm)
                    start=embeds.shape[1]-text.shape[1]
                    trace.update(embeds_sha256=fingerprint(embeds),mask_sha256=fingerprint(mask),positions_sha256=fingerprint(pos),
                        sensory_embeds_sha256=fingerprint(embeds[:,:start]),sensory_mask_sha256=fingerprint(mask[:,:start]),
                        sensory_positions_sha256=fingerprint(pos[:,:start]),current_positions=pos[0,-len(current_ids):].tolist(),
                        history_masked=arm=='mask_history',calls=trace.get('calls',0)+1)
                    return embeds,mask,pos
                with patch.object(brain,'build_prefix_inputs',new=prefix):
                    replay=replay_condition(brain,ep,5,prior,'none' if arm.startswith('none') else 'generated','keep')
                assert trace.pop('calls')==1
                row={**replay,**trace,'checkpoint':checkpoint,'seed':ep['seed'],'arm':arm,'correct':equivalent(replay['generated'],'Hi!')}
                cases[arm]=row;rows.append(row)
            assert cases['original']['generated']==warm[ep['seed']]['generated']
            assert cases['original']['digest']==warm[ep['seed']]['digest']
            assert cases['original']['input_token_ids']==cases['mask_history']['input_token_ids']
            for key in ['embeds_sha256','positions_sha256']:
                assert cases['original'][key]==cases['mask_history'][key]
            for key in ['embeds_sha256','mask_sha256']:
                assert cases['none_early'][key]==cases['none_late'][key]
            assert cases['original']['current_positions']==cases['none_late']['current_positions']
            for key in ['sensory_embeds_sha256','sensory_mask_sha256','sensory_positions_sha256','current_feature_sha256','previous_feature_sha256']:
                assert len({r[key] for r in cases.values()})==1,key
            write_json(output/'rows.partial.json',rows)
            if ep['seed']%8==7:print(checkpoint,'through',ep['seed'],len(rows),flush=True)
    assert frozen_digest(brain)==before
    for name,expected in plan['input_sha256'].items():assert sha256_file(Path(name))==expected,name
    assert sha256_file(Path(__file__))==plan['source_sha256']
    assert len(rows)==192
    summary={arm:{'correct':sum(r['correct'] for r in rows if r['arm']==arm),'total':48,
                  'failures':[{'seed':r['seed'],'generated':r['generated']} for r in rows if r['arm']==arm and not r['correct']]} for arm in ARMS}
    write_json(output/'rows.json',rows)
    write_json(output/'results.json',{'summary':summary,'baseline_exact':True,'isolation_assertions_passed':True,
                                   'all_parameters_exact':True,'reserved_evaluated':False,'scope':plan['scope']})
    print(summary,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint',choices=['readout','attention'],required=True)
    run(parser.parse_args().checkpoint)


if __name__=='__main__':main()
