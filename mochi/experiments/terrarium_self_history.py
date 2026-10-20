"""Matched current-question contrasts at gold versus frozen-parent dialogue histories."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
import hashlib
from pathlib import Path
import random
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_speech_adapter as validation
from mochi.experiments.dialogue_schedule import balanced_schedule
from mochi.experiments.input_audit import audit_inputs
from mochi.experiments.terrarium_body_contrasts import cache_rows,response_indices
from mochi.experiments.terrarium_dialogue import PHRASES,body_replies,evaluate,equivalent,flatten,make_episodes
from mochi.experiments.terrarium_dialogue_broader import scoped_phrases
from mochi.experiments.terrarium_repair import language_loss,write_json
from mochi.experiments.terrarium_speech_query import loss
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PLAN=Path('research/tasks/self-history-plan-20261012.json')
ROOT=Path('runs/self-history-contrast-20261012')


def plan_inputs(plan):
    for path,expected in plan['input_sha256'].items():assert sha256_file(Path(path))==expected,path
    assert sha256_file(Path(__file__))==plan['source_sha256']


def at_prefix(brain,episode,index,replies,turn):
    """Use exact append segments and cap after each question and reply."""
    if len(replies)!=index or index>len(episode['turns']):raise ValueError('Bad prefix length')
    prefix=[]
    for prior,reply in zip(episode['turns'][:index],replies,strict=True):
        prefix=(prefix+brain.tokenizer.encode(f"Caretaker: {prior['question']}\nMochi:",add_special_tokens=False))[-brain.context.max_tokens:]
        prefix=(prefix+brain.tokenizer.encode(f' {reply}\n',add_special_tokens=False))[-brain.context.max_tokens:]
    row={**episode,'turns':[turn]}
    sample=flatten(brain,[row])[0]
    question_ids=brain.tokenizer.encode(f"Caretaker: {turn['question']}\nMochi:",add_special_tokens=False)
    sample['text_ids']=(prefix+question_ids)[-brain.context.max_tokens:]
    sample['history_tokens']=max(0,len(sample['text_ids'])-len(question_ids))
    sample['text']=brain.tokenizer.decode(sample['text_ids'],clean_up_tokenization_spaces=False)
    sample['previous_question']=episode['turns'][index-1]['question'] if index else ''
    return sample


def targets(turn,previous,prior_correct):
    body=turn['observation']['body_state']
    from mochi.core.physiology import BodyState
    state=BodyState.from_dict(body)
    answers={'greeting':'Hi!','thanks':'You are welcome.',**body_replies(state)}
    if previous is None:
        answers['why']='Why what?'
    elif prior_correct and previous['kind'] in ['state','hungry','sleepy','need']:
        key=previous['kind']
        answers['why']=('Because I am hungry.' if state.hunger>=.35 else 'I am not hungry.') if key=='hungry' else (
            ('Because I am sleepy.' if state.fatigue>=.85 else 'I am not sleepy.') if key=='sleepy' else
            'Because I am sleepy.' if state.fatigue>=.85 else 'Because I am hungry.' if state.hunger>=.35 else 'Because I am curious.')
    # Native visible-object/action/outcome answers already come from genuine
    # observed cues and experienced transitions. They contain no affordance key.
    if turn['kind'] in ['see','tried','happened','clarify']:
        answers[turn['kind']]=turn['target']
    return answers


def native_answers(episode,turn):
    # All matching observed snapshots can supply their grounded native answers,
    # irrespective of the original turn index. This pairs action/outcome intents
    # at the same experienced state and the same chosen prior transcript.
    return {candidate['kind']:candidate['target'] for candidate in episode['turns']
            if candidate['kind'] in ['see','tried','happened','clarify']
            and candidate['observation']==turn['observation']
            and candidate['memories']==turn['memories']}


def serialize(row):
    return {k:([m.to_dict() for m in v] if k=='memories' else v.to_dict() if k=='observation' else v)
            for k,v in row.items()}


def row_audit(rows):
    return audit_inputs([{'input':{k:serialize(row)[k] for k in ['observation','memories','text_ids','question','previous_question']},
                         'target':row['target']} for row in rows])


def active_input_audit(brain,rows):
    audited=[]
    with torch.no_grad():
        for row in rows:
            batch=brain.encoder.encode([row['observation']])
            memory,mem_mask=brain.memory_projector.project_engrams([row['memories']],
                max_memories=brain.max_retrieved_memories,device=brain.device)
            embeds,mask,positions=brain.build_prefix_inputs(batch,torch.tensor([row['text_ids']]),
                memory_embeds=memory,memory_mask=mem_mask,query_type='speech')
            digest=hashlib.sha256()
            for tensor in [embeds[mask.bool()],mask,positions[mask.bool()],brain.speech_features(batch),brain.speech_utterance_features([row])]:
                digest.update(str(tuple(tensor.shape)).encode())
                digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            audited.append({'input':digest.hexdigest(),'target':row['target']})
    return audit_inputs(audited)


def groups(rows):
    result=defaultdict(list)
    for i,row in enumerate(rows):result[row['kind']].append(i)
    return dict(result)


def prepare(plan):
    for name in ['manifest.json','development.json','gold-rows.json','own-rows.json']:
        if (ROOT/name).exists():raise FileExistsError(f'Preserve {ROOT/name}')
    plan_inputs(plan);ROOT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    session=TerrariumSession(checkpoint_path=plan['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    brain=session.brain
    phrases=deepcopy(PHRASES);phrases['train']=plan['native_train_phrases'];phrases['development']=plan['development_phrases']
    with scoped_phrases(phrases):
        train=json.loads(Path(plan['reuse_parent_generation']['native']).read_text()) if 'reuse_parent_generation' in plan else make_episodes(session,plan['train_seeds'],'train')
        development=make_episodes(session,plan['development_seeds'],'development')
    write_json(ROOT/'native-train.json',train);write_json(ROOT/'development.json',development)
    generated=json.loads(Path(plan['reuse_parent_generation']['transcripts']).read_text()) if 'reuse_parent_generation' in plan else evaluate(brain,train)
    write_json(ROOT/'parent-training-transcripts.json',generated)
    gold_rows=[];own_rows=[];skipped_reasons=0
    for ep,transcript in zip(train,generated,strict=True):
        assert ep['seed']==transcript['seed']
        for index in range(6):
            turn=ep['turns'][min(index,4)]
            previous=ep['turns'][index-1] if index else None
            correct=index==0 or equivalent(transcript['turns'][index-1]['generated'],previous['target'])
            answers=targets(turn,previous,correct)
            answers.update(native_answers(ep,turn))
            if index and previous['kind'] in ['state','hungry','sleepy','need'] and not correct:skipped_reasons+=1
            for kind,target in answers.items():
                phrase_kind='ambiguous' if kind=='clarify' else kind
                question='Hi!' if kind=='greeting' and index==5 else random.Random(ep['seed']*100+index*13+len(kind)).choice(plan['train_phrases'][phrase_kind])
                current={**turn,'question':question,'target':target,'kind':kind}
                gold=at_prefix(brain,ep,index,[t['target'] for t in ep['turns'][:index]],current)
                own=at_prefix(brain,ep,index,[t['generated'] for t in transcript['turns'][:index]],current)
                for key in ['question','previous_question','target','kind']:
                    assert gold[key]==own[key]
                assert gold['observation'].to_dict()==own['observation'].to_dict()
                assert [m.to_dict() for m in gold['memories']]==[m.to_dict() for m in own['memories']]
                gold_rows.append(gold);own_rows.append(own)
    old=flatten(brain,json.loads(Path(plan['training_data']).read_text()))
    selected=[];rng=random.Random(plan['seed'])
    for indices in groups(old).values():selected.extend(rng.sample(indices,min(len(indices),plan['rehearsal_per_kind'])))
    selected.sort();rehearsal=[old[i] for i in selected]
    write_json(ROOT/'rehearsal-indices.json',selected)
    for name,rows in [('gold',gold_rows),('own',own_rows),('rehearsal',rehearsal)]:
        write_json(ROOT/f'{name}-rows.json',[serialize(row) for row in rows])
    gold_audit=row_audit(gold_rows);own_audit=row_audit(own_rows);rehearsal_audit=row_audit(rehearsal)
    # Auditing the full arm catches contradictions between contrasts/rehearsal.
    combined={name:row_audit(rows+rehearsal) for name,rows in [('gold',gold_rows),('own',own_rows)]}
    active={name:active_input_audit(brain,rows+rehearsal) for name,rows in [('gold',gold_rows),('own',own_rows)]}
    assert any(a['text_ids']!=b['text_ids'] for a,b in zip(gold_rows,own_rows)), 'No history-treatment signal; stop before optimization'
    old_groups={k:[selected[i] for i in indices] for k,indices in groups(rehearsal).items()}
    schedule=balanced_schedule(old_groups,plan['steps'],plan['batch_rehearsal'],plan['seed'])
    contrasts=balanced_schedule(groups(gold_rows),plan['steps'],plan['batch_contrast'],plan['seed']+1)
    write_json(ROOT/'schedule.json',schedule);write_json(ROOT/'contrast-schedule.json',contrasts)
    (ROOT/'executed-source.py').write_bytes(Path(__file__).read_bytes())
    files=['native-train.json','development.json','parent-training-transcripts.json','gold-rows.json','own-rows.json',
           'rehearsal-rows.json','rehearsal-indices.json','schedule.json','contrast-schedule.json']
    write_json(ROOT/'manifest.json',{'plan_sha256':sha256_file(PLAN),'data_sha256':{name:sha256_file(ROOT/name) for name in files},
        'source_sha256':sha256_file(Path(__file__)),'gold_audit':gold_audit,'own_audit':own_audit,
        'rehearsal_audit':rehearsal_audit,'combined_audits':combined,'active_input_audits':active,'paired_rows':len(gold_rows),
        'prefixes':len(train)*6,'skipped_ambiguous_reasons':skipped_reasons,
        'rehearsal_rows':len(rehearsal),'differing_history_rows':sum(a['text_ids']!=b['text_ids'] for a,b in zip(gold_rows,own_rows))})
    print('Prepared',len(gold_rows),'pairs and',len(rehearsal),'rehearsal rows; audits',combined,flush=True)


def load_rows(name):
    from mochi.perception.observation import Observation
    from mochi.memory.engram import Engram
    return [{**r,'observation':Observation.from_dict(r['observation']),'memories':[Engram.from_dict(m) for m in r['memories']]}
            for r in json.loads((ROOT/f'{name}-rows.json').read_text())]


def check_manifest(plan):
    plan_inputs(plan);manifest=json.loads((ROOT/'manifest.json').read_text())
    assert manifest['plan_sha256']==sha256_file(PLAN)
    for name,expected in manifest['data_sha256'].items():assert sha256_file(ROOT/name)==expected,name
    return manifest


def cache_loss(brain,cache,positions):
    logits=brain.speech_logits(cache['hidden'][positions],cache['sensory'][positions],cache['utterances'][positions])
    return F.cross_entropy(logits,cache['labels'][positions])


def verify_cache(brain,rows,cache,indices):
    positions=torch.cat(indices[:12]);samples=rows[:12]
    brain.zero_grad(set_to_none=True);live=loss(brain,samples);live.backward()
    grad={n:p.grad.clone() for n,p in brain.named_parameters() if p.requires_grad and p.grad is not None}
    brain.zero_grad(set_to_none=True);cached=cache_loss(brain,cache,positions);cached.backward()
    assert torch.allclose(live,cached,atol=1e-6,rtol=1e-6)
    for n,p in brain.named_parameters():
        if n in grad:assert p.grad is not None and torch.allclose(p.grad,grad[n],atol=1e-6,rtol=1e-5),n
    return {'live_loss':live.item(),'cached_loss':cached.item(),'gradient_tensor_count':len(grad),'loss_and_gradients_match':True}


def make_caches(plan):
    check_manifest(plan)
    brain=TerrariumSession(checkpoint_path=plan['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    validation.configure(brain,'readout',plan['rates']);frozen=validation.frozen_digest(brain)
    receipts={}
    for name in ['rehearsal','gold','own']:
        path=ROOT/f'{name}-cache.pt'
        if path.exists():raise FileExistsError(path)
        rows=load_rows(name);start=time.perf_counter();cache=cache_rows(brain,rows)
        indices=response_indices(brain,rows,cache['labels']);receipt=verify_cache(brain,rows,cache,indices)
        torch.save(cache,path)
        receipts[name]={**receipt,'seconds':time.perf_counter()-start,'sha256':sha256_file(path),'tokens':len(cache['labels'])}
        print('Cached',name,receipts[name],flush=True)
    assert validation.frozen_digest(brain)==frozen
    write_json(ROOT/'cache-receipts.json',receipts)


def evaluate_model(brain,plan,out):
    with patch.object(validation,'ROOT',ROOT):validation.validate(brain,plan,out)


def train(plan,arm):
    check_manifest(plan);out=ROOT/arm;out.mkdir(exist_ok=False)
    brain=TerrariumSession(checkpoint_path=plan['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    optimizer=torch.optim.AdamW(validation.configure(brain,'readout',plan['rates']))
    frozen=validation.frozen_digest(brain);plain=language_loss(brain)
    receipts=json.loads((ROOT/'cache-receipts.json').read_text())
    caches={}
    rows={};indices={}
    for name in ['rehearsal',arm]:
        assert sha256_file(ROOT/f'{name}-cache.pt')==receipts[name]['sha256']
        caches[name]=torch.load(ROOT/f'{name}-cache.pt',map_location='cpu',weights_only=True)
        rows[name]=load_rows(name);indices[name]=response_indices(brain,rows[name],caches[name]['labels'])
    selected=json.loads((ROOT/'rehearsal-indices.json').read_text());mapping={value:i for i,value in enumerate(selected)}
    schedules=json.loads((ROOT/'schedule.json').read_text());contrasts=json.loads((ROOT/'contrast-schedule.json').read_text())
    motor=validation.motor_outputs(brain,rows['rehearsal'][:24]);history=[];start=time.perf_counter()
    for step,(old,new) in enumerate(zip(schedules,contrasts,strict=True),1):
        assert time.perf_counter()-start<plan['wall_seconds_per_arm'],'Training ceiling; no partial candidate selection'
        left=torch.cat([indices['rehearsal'][mapping[i]] for i in old]);right=torch.cat([indices[arm][i] for i in new])
        joined={k:torch.cat([caches['rehearsal'][k][left],caches[arm][k][right]]) for k in caches[arm]}
        optimizer.zero_grad(set_to_none=True)
        value=cache_loss(brain,joined,torch.arange(len(joined['labels'])))
        assert torch.isfinite(value);value.backward()
        torch.nn.utils.clip_grad_norm_([p for p in brain.parameters() if p.requires_grad],1.)
        optimizer.step();history.append(value.item())
        if step%256==0:print(arm,step,value.item(),time.perf_counter()-start,flush=True)
    elapsed=time.perf_counter()-start
    assert validation.frozen_digest(brain)==frozen and language_loss(brain)==plain
    assert all(torch.equal(a,b) for x,y in zip(motor,validation.motor_outputs(brain,rows['rehearsal'][:24])) for a,b in zip(x,y))
    cache_checks={name:verify_cache(brain,rows[name],caches[name],indices[name]) for name in rows}
    brain.save_bridge_checkpoint(out/'candidate.pt',extra_meta={'experiment_plan_sha256':sha256_file(PLAN),'arm':arm})
    preserved=validation.check_payload(plan['parent'],out/'candidate.pt','readout')
    check_manifest(plan)
    write_json(out/'training.json',{'steps':len(history),'losses':history,'seconds':elapsed,'all_frozen_parameters_exact':True,
        'raw_language_losses':plain,'motor_cases':24,'preserved_tensor_names':preserved,
        'cache_loss_gradient_recheck':cache_checks,'candidate_sha256':sha256_file(out/'candidate.pt')})
    evaluate_model(brain,plan,out)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','cache','baseline','train'])
    parser.add_argument('--arm',choices=['gold','own']);args=parser.parse_args()
    plan=json.loads(PLAN.read_text());torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    if args.mode=='prepare':prepare(plan)
    elif args.mode=='cache':make_caches(plan)
    elif args.mode=='baseline':
        check_manifest(plan);out=ROOT/'parent';out.mkdir(exist_ok=False)
        brain=TerrariumSession(checkpoint_path=plan['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
        evaluate_model(brain,plan,out)
    else:
        if args.arm is None:parser.error('train requires --arm')
        train(plan,args.arm)


if __name__=='__main__':main()
