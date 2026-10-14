"""Frozen conditional teacher wording and numeric-body sensitivity checks."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_canonical_teacher as teacher
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import strip_first_line
from mochi.experiments.terrarium_speech_query import hidden_targets
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.experiments.terrarium_repair import write_json
from mochi.perception.observation import Observation
from mochi.memory.engram import Engram
from mochi.terrarium.session import TerrariumSession
from mochi.terrarium.habitat import TerrariumHabitat

PLAN=Path('research/tasks/transfer-diagnostics-plan-20261014.json')
ROOT=Path('runs/transfer-diagnostics-20261014')


def generate(brain,row):
    brain.reset(seed=row['seed']);brain.context.clear();brain.context.append_tokens(row['text_ids'])
    return strip_first_line(brain.generate_grounded_speech(row['observation'],explicit_memories=row['memories'],
        temperature=0,max_new_tokens=16,current_question=row['question'],previous_question=row['previous_question']))


def canonical(brain,plan):
    with patch.object(history,'ROOT',Path(plan['source_root'])):
        rows=history.load_rows('contrast');rehearsal=history.load_rows('rehearsal')
    lookup,known=teacher.catalog(rehearsal+rows)
    selected=json.loads(Path(plan['selected']).read_text())
    actual=[rows[i] for i in selected];transformed,_=teacher.canonical_rows(brain,actual,lookup,known)
    results=[]
    for index,a,b in zip(selected,actual,transformed,strict=True):
        outputs={name:generate(brain,row) for name,row in [('actual',a),('canonical',b)]}
        results.append({'index':index,'subset':'base' if index<8098 else 'added','kind':a['kind'],'target':a['target'],
            'generated':outputs,'correct':{k:equivalent(v,a['target']) for k,v in outputs.items()}})
    summary={}
    for subset in ['base','added']:
        group=[r for r in results if r['subset']==subset]
        summary[subset]={'total':len(group),**{arm:sum(r['correct'][arm] for r in group) for arm in ['actual','canonical']},
            'rescues':sum(not r['correct']['actual'] and r['correct']['canonical'] for r in group),
            'harms':sum(r['correct']['actual'] and not r['correct']['canonical'] for r in group)}
    return {'rows':results,'summary':summary}


def hunger(brain,plan):
    episodes={ep['seed']:ep for ep in json.loads(Path(plan['episodes']).read_text())}
    contexts=json.loads(Path(plan['contexts']).read_text());results=[]
    ids={word:brain.tokenizer.encode(word,add_special_tokens=False)[0] for word in ['Yes.','No.']}
    assert ids['Yes.']!=ids['No.']
    for context in contexts:
        if context['population']!='fresh' or context['kind']!='hungry':continue
        turn=episodes[context['seed']]['turns'][context['turn_index']]
        row={**context,'observation':Observation.from_dict(turn['observation']),
            'memories':[Engram.from_dict(m) for m in turn['memories']],
            'text_ids':context['arms']['full']['input_token_ids'],
            'previous_question':context['arms']['full']['previous_question'],'target':''}
        assert generate(brain,row)==context['arms']['full']['generated']
        def features(sample):
            hidden,_=hidden_targets(brain,[sample])
            return hidden,brain.speech_features(brain.encoder.encode([sample['observation']]))
        h0,f0=features(row);words=brain.speech_utterance_features([row]);measurements=[]
        for value in plan['hunger_values']:
            obs=deepcopy(turn['observation']);obs['body_state']['hunger']=value
            sample={**row,'observation':Observation.from_dict(obs)};h1,f1=features(sample)
            assert torch.equal(f0[:,2:],f1[:,2:]) and torch.equal(f0[:,:1],f1[:,:1])
            arms={}
            for name,h,f in [('native',h0,f0),('prefix_only',h1,f0),('direct_only',h0,f1),('both',h1,f1)]:
                logits=brain.speech_logits(h,f,words)[0,0]
                arms[name]={'yes_minus_no':float(logits[ids['Yes.']]-logits[ids['No.']]),
                    'first_token':int(logits.argmax()),'first_word':brain.tokenizer.decode([int(logits.argmax())])}
            native_id=brain.tokenizer.encode(context['arms']['full']['generated'],add_special_tokens=False)[0]
            assert arms['native']['first_token']==native_id
            measurements.append({'hunger':value,'arms':arms})
        results.append({'seed':row['seed'],'turn_index':row['turn_index'],'body':turn['observation']['body_state'],
            'question':row['question'],'baseline':context['arms']['full']['generated'],'measurements':measurements})
    summary={}
    for value in plan['hunger_values']:
        summary[str(value)]={arm:sum(next(m for m in r['measurements'] if m['hunger']==value)['arms'][arm]['first_token']==ids['Yes.' if value>=.35 else 'No.'] for r in results) for arm in ['native','prefix_only','direct_only','both']}
    return {'rows':results,'summary':summary,'contexts':len(results),'answer_first_token_ids':ids}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['canonical','hunger']);mode=parser.parse_args().mode
    plan=json.loads(PLAN.read_text())
    for path,digest in plan['input_sha256'].items():assert sha256_file(Path(path))==digest,path
    torch.set_num_threads(2)
    brain=TerrariumSession(checkpoint_path=plan['checkpoint'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    brain.eval();brain.requires_grad_(False);brain.memory_bank=None;before=frozen_digest(brain)
    assert bool((brain.speech_start_head.token_ids<0).all())
    with torch.no_grad():result=(canonical if mode=='canonical' else hunger)(brain,plan)
    assert frozen_digest(brain)==before
    ROOT.mkdir(exist_ok=True)
    path=ROOT/f'{mode}.json';assert not path.exists()
    write_json(path,{**result,'parameters_exact':True,'protocol_sha256':sha256_file(PLAN),'scope':plan['claim_boundary']})
    print(mode,result['summary'],flush=True)


if __name__=='__main__':main()
