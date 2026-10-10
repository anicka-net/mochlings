"""Local conversation proof with real observations and experienced outcomes.

Authored replies are supervised targets, not emergent semantics. No hidden
simulator affordance is consulted by the target builder. World construction
and prescribed physical interventions remain separate from those labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import hashlib
from pathlib import Path
import random
import time
import tempfile
from unittest.mock import patch

import torch
import torch.nn.functional as F

from mochi.actions.schema import Action, ActionVerb
from mochi.checkpoints import sha256_file
from mochi.core.entities import ColorType, ShapeType
from mochi.core.physiology import BodyState
from mochi.experiments.terrarium_repair import language_loss, write_json
from mochi.experiments.terrarium_speech_query import hidden_targets, loss
from mochi.memory.engram import Engram, build_retrieval_key
from mochi.perception.observation import Observation
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

BASE = Path('runs/terrarium-care-20261010-v3/candidate.pt')
PHRASES = {
    'train': {
        'greeting': ['Hi!', 'Hello!', 'Hey!', 'Hi there!'],
        'state': ['How are you?', 'How do you feel?'],
        'hungry': ['Are you hungry?', 'Do you need food?'],
        'sleepy': ['Are you sleepy?', 'Do you need rest?'],
        'need': ['What do you want?', 'What do you need?'],
        'see': ['What do you see here?', 'What is this?'],
        'tried': ['Have you tried it?', 'Did you try it?'],
        'happened': ['What happened?', 'Did it work?'],
        'thanks': ['Thank you!', 'Thanks!'],
        'ambiguous': ['What about that one?', 'Do you know that one?'],
    },
    'development': {
        'greeting': ['Hi', 'Hello'], 'state': ['How are you doing?'],
        'hungry': ['Do you want food?'], 'sleepy': ['Do you want to rest?'],
        'need': ['What would you like?'], 'see': ['What can you see here?'],
        'tried': ['Did you try that?'], 'happened': ['How did it go?'],
        'thanks': ['Thanks a lot!'], 'ambiguous': ['And that one?'],
    },
    'reserved': {
        'greeting': ['Hi again!', 'Hello there!', 'Hey there!', 'Good morning!'],
        'state': ['How are you feeling right now?'],
        'hungry': ['Would you like something to eat?'],
        'sleepy': ['Would you like to rest now?'], 'need': ['What do you need now?'],
        'see': ['What is in front of you?'], 'tried': ['Have you tried that one yet?'],
        'happened': ['What happened when you tried it?'],
        'thanks': ['Thank you very much!'], 'ambiguous': ['How about that thing?'],
    },
}
PHRASES['train'].update({
    'greeting': ['Hi!', 'Hello!', 'Hey!', 'Hi there!', 'Hiya!', 'Howdy!', 'Morning!', 'Hello again!'],
    'state': ['How are you?', 'How do you feel?', 'How are you doing?', 'Tell me how you feel.', 'How do you feel today?'],
    'hungry': ['Are you hungry?', 'Do you need food?', 'Do you want food?', 'Would you like food?', 'Want a bite?', 'Do you want to eat?'],
    'sleepy': ['Are you sleepy?', 'Do you need rest?', 'Do you want to rest?', 'Are you tired?', 'Want a nap?', 'Do you want to sleep?'],
    'need': ['What do you want?', 'What do you need?', 'What would you like?', 'Tell me what you want.', 'What shall we do?'],
    'see': ['What do you see here?', 'What is this?', 'What can you see here?', 'What can you see?', 'What is here?', 'What is that?', 'What is nearby?', 'What do you see in front?'],
    'tried': ['Have you tried it?', 'Did you try it?', 'Did you try that?', 'Have you tried this?', 'Did you try this one?', 'Have you tried that?'],
    'happened': ['What happened?', 'Did it work?', 'How did it go?', 'What happened then?', 'What was the result?', 'How did it turn out?', 'And what happened?'],
    'thanks': ['Thank you!', 'Thanks!', 'Thanks a lot!', 'Many thanks!', 'Thanks, Mochi!', 'Thank you for that!'],
    'ambiguous': ['What about that one?', 'Do you know that one?', 'And that one?', 'What about it?', 'And that?', 'This one?', 'That one?'],
})
PHRASES['train']['why']=['Why?', 'How come?', 'Why is that?']
PHRASES['development']['why']=['Why though?']
PHRASES['reserved']['why']=['Can you tell me why?']
PHRASES['train']['hungry']+=['Are you still hungry?', 'Still hungry?']
PHRASES['train']['greeting']+=['Hi', 'Hello']
PHRASES['train']['why']+=['Why though?']


def body_replies(body):
    state = 'sleepy' if body.fatigue >= .85 else 'hungry' if body.hunger >= .35 else 'ready to play'
    need = 'rest' if body.fatigue >= .85 else 'eat' if body.hunger >= .35 else 'play'
    return {'state': f'I am {state}.', 'hungry': 'Yes.' if body.hunger >= .35 else 'No.',
            'sleepy': 'Yes.' if body.fatigue >= .85 else 'No.', 'need': f'I want to {need}.'}


def capture_turn(session, question, target, kind):
    obs = session.habitat.get_observation()
    memories = [m for m, _ in session.memory_bank.retrieve(
        build_retrieval_key(obs), top_k=session.brain.max_retrieved_memories,
        min_similarity=session.brain.memory_min_similarity, current_tick=obs.tick, reinforce=False)]
    return {'question': question, 'target': target, 'kind': kind,
            'observation': obs.to_dict(), 'memories': [m.to_dict() for m in memories]}


def make_episodes(session, seeds, split, cue_variant=0):
    episodes = []
    for seed in seeds:
        rng = random.Random(seed)
        session.reset_world(seed)
        h = session.habitat
        family = ('body', 'experience', 'clarification')[seed % 3]
        if cue_variant and family != 'experience':
            continue
        # Independent drive fixtures and randomized visible cues. Constructor
        # identities locate objects; answer labels never use their hidden kind.
        h.body_state = BodyState(energy=rng.choice([.45,.65,.85]), hunger=rng.choice([.15,.34,.36,.65]),
                                 fatigue=rng.choice([.15,.84,.86,.9]), curiosity=rng.choice([.25,.5,.75]))
        turn = []
        phrase = lambda key: rng.choice(PHRASES[split][key])
        turn.append(capture_turn(session, phrase('greeting'), 'Hi!', 'greeting'))
        replies = body_replies(h.body_state)
        turn.append(capture_turn(session, phrase('state'), replies['state'], 'state'))
        if family == 'body':
            turn=turn[:1]
            pairs=[]
            for key in rng.sample(['hungry','sleepy','need','state'],2):
                if key=='hungry':
                    reason='Because I am hungry.' if h.body_state.hunger>=.35 else 'I am not hungry.'
                elif key=='sleepy':
                    reason='Because I am sleepy.' if h.body_state.fatigue>=.85 else 'I am not sleepy.'
                else:
                    reason='Because I am sleepy.' if h.body_state.fatigue>=.85 else 'Because I am hungry.' if h.body_state.hunger>=.35 else 'Because I am curious.'
                pairs += [capture_turn(session,phrase(key),replies[key],key),
                          capture_turn(session,phrase('why'),reason,'why')]
            pairs.insert(rng.choice([0,2,4]),turn[0]);turn=pairs
            audit = None
        elif family == 'clarification':
            h.point_at(None)
            turn.append(capture_turn(session, phrase('ambiguous'), 'Which one?', 'clarify'))
            turn.append(capture_turn(session, phrase('hungry'), replies['hungry'], 'hungry'))
            turn.append(capture_turn(session, phrase('thanks'), 'You are welcome.', 'thanks'))
            audit = None
        else:
            mode = (seed // 3) % 4
            target = 'red_berry' if mode == 3 else 'blue_star'
            entity = h.entities[target]
            entity.shape = rng.choice(list(ShapeType))
            entity.color = rng.choice(list(ColorType))
            entity.shape = list(ShapeType)[(list(ShapeType).index(entity.shape)+cue_variant)%4]
            entity.color = list(ColorType)[(list(ColorType).index(entity.color)+cue_variant)%4]
            assert h.move_entity(target, h.creature_pos.x+.2, h.creature_pos.y)
            h.point_at(target)
            obs = h.get_observation()
            cue = next(e for e in obs.perceived_entities if e.id == target)
            description = f'A {cue.color.value} {cue.shape.value}.'
            turn.append(capture_turn(session, phrase('see'), description, 'see'))
            # Prescribed experimental action. Outcome labels are constructed
            # afterwards from observed working state, never from affordance truth.
            if mode:
                action = Action(ActionVerb.PUSH if mode == 2 else ActionVerb.EAT, target)
                hunger_before = h.body_state.hunger
                with patch.object(session.brain, 'decide', return_value=action):
                    session.step(force_step=True)
                w = h.get_observation().working_state
                assert w.last_action == action.verb
                if w.last_action == ActionVerb.EAT and w.last_outcome_status.value == 'rejected_not_edible':
                    tried, happened = 'I tried to eat it.', 'I could not eat it.'
                elif w.last_action == ActionVerb.PUSH and w.last_outcome_status.value == 'success':
                    tried, happened = 'I pushed it.', 'It moved.'
                elif w.last_action == ActionVerb.EAT and w.last_outcome_status.value == 'success':
                    assert h.body_state.hunger < hunger_before
                    tried, happened = 'I ate it.', 'I feel less hungry.'
                else:
                    raise RuntimeError('Uncovered legitimate outcome: '+str(w.to_dict()))
                audit = w.to_dict()
            else:
                assert not session.memory_bank.engrams
                tried, happened, audit = 'Not yet.', 'I do not know yet.', None
            turn.append(capture_turn(session, phrase('tried'), tried, 'tried'))
            turn.append(capture_turn(session, phrase('happened'), happened, 'happened'))
        assert len(turn) == 5
        if family == 'clarification':
            # These snapshots share an unchanged physical state. Question
            # meaning, rather than a fixed turn number, must select the reply.
            rng.shuffle(turn)
        episodes.append({'seed':seed,'family':family,'cue_variant':cue_variant,'turns':turn,'physical_intervention':audit})
    return episodes


def flatten(brain, episodes, augment=False, context_questions=False):
    rows = []
    for ep in episodes:
        history = ''
        history_ids = []
        previous_question = ''
        for turn in ep['turns']:
            text = history + f"Caretaker: {turn['question']}\nMochi:"
            question_ids=brain.tokenizer.encode(f"Caretaker: {turn['question']}\nMochi:",add_special_tokens=False)
            ids = (history_ids + question_ids)[-brain.context.max_tokens:]
            row={'seed':ep['seed'], 'observation':Observation.from_dict(turn['observation']),
                         'kind':turn['kind'],
                         'history_tokens':len(history_ids),
                         'question':turn['question'],'previous_question':previous_question,
                         'memories':[Engram.from_dict(m) for m in turn['memories']],
                         'text':brain.tokenizer.decode(ids,clean_up_tokenization_spaces=False),
                         'text_ids':ids,
                         'target':turn['target']}
            rows.append(row)
            if augment:
                # The same observed snapshot answers different first questions.
                # These are authored supervision, never runtime intent labels.
                basic={'greeting':'Hi!', **body_replies(row['observation'].body_state)}
                obs=row['observation']
                visible=sorted(obs.perceived_entities,key=lambda e:e.distance)
                pointed=next((e for e in visible if e.id==obs.caretaker.pointed_entity_id),None)
                cue=pointed or (visible[0] if visible else None)
                if cue is not None:
                    basic['see']=f'A {cue.color.value} {cue.shape.value}.'
                questions={'greeting':'Hi!','state':'How are you?', 'hungry':'Are you hungry?',
                           'sleepy':'Are you sleepy?','need':'What do you want?', 'see':'What can you see?'}
                basic['why']='Why what?';questions['why']='Why?'
                for kind,target in basic.items():
                    prompt=f"Caretaker: {questions[kind]}\nMochi:"
                    rows.append({**row,'kind':kind,'history_tokens':0,'question':questions[kind],'previous_question':'',
                                 'text':prompt,'text_ids':brain.tokenizer.encode(prompt,add_special_tokens=False),'target':target})
                    if context_questions and kind!='why':
                        # Contrast actual current questions at identical prior
                        # history and observation, not only on empty history.
                        words=random.Random(ep['seed']+len(history_ids)+len(kind)).choice(PHRASES['train'][kind])
                        prompt=f"Caretaker: {words}\nMochi:"
                        contrast_ids=(history_ids+brain.tokenizer.encode(prompt,add_special_tokens=False))[-brain.context.max_tokens:]
                        rows.append({**row,'kind':kind,'question':words,'text':brain.tokenizer.decode(contrast_ids,clean_up_tokenization_spaces=False),
                                     'text_ids':contrast_ids,'target':target})
                if turn['kind']!='why':
                    rows.append({**row,'history_tokens':0,'previous_question':'','text':f"Caretaker: {turn['question']}\nMochi:",'text_ids':question_ids})
            history = text + f" {turn['target']}\n"
            # Match live RollingInteractionContext: tokenize each append, cap
            # after the question and after the reply. ByteLevel prefix spaces
            # make whole-transcript encoding a different input representation.
            reply_ids=brain.tokenizer.encode(f" {turn['target']}\n",add_special_tokens=False)
            history_ids=(ids+reply_ids)[-brain.context.max_tokens:]
            previous_question=turn['question']
    if augment:
        unique={}
        for row in rows:
            key=hashlib.sha256(json.dumps({'observation':row['observation'].to_dict(),
                'memories':[m.to_dict() for m in row['memories']],'text_ids':row['text_ids'],
                'question':row['question'],'previous_question':row['previous_question']},sort_keys=True).encode()).hexdigest()
            if key in unique and unique[key]['target']!=row['target']:
                raise RuntimeError('Contradictory targets for identical available information')
            unique[key]=row
        rows=list(unique.values())
    return rows


def equivalent(text, target):
    normalize = lambda s: ' '.join(s.lower().strip().rstrip('.!?').split())
    aliases = {'Hi!':['hello','hey','hi there','hiya','howdy','hello there','hey there'], 'I am hungry.':["i'm hungry",'hungry'],
               'I am sleepy.':["i'm sleepy",'sleepy'], 'I am ready to play.':["i'm ready to play",'play'],
               'You are welcome.':["you're welcome"],
               'Which one?':['which one do you mean?','what do you mean?'],
               'Why what?':['why what exactly?','what do you mean?'],
               'I could not eat it.':["i couldn't eat it"],
               'I do not know yet.':["i don't know yet"],
               'Because I am hungry.':["because i'm hungry",'i am hungry',"i'm hungry"],
               'Because I am sleepy.':["because i'm sleepy",'i am sleepy',"i'm sleepy"],
               'Because I am curious.':["because i'm curious",'i am curious',"i'm curious"]}
    return normalize(text) in [normalize(s) for s in [target]+aliases.get(target,[])]


@torch.no_grad()
def evaluate(brain, episodes):
    # Explicit stored retrievals are the only memories in this fixture replay.
    # An empty list must not fall back to the previous construction's live bank.
    bank = brain.memory_bank
    brain.memory_bank = None
    output = []
    try:
        for ep in episodes:
            brain.reset(seed=ep['seed'])
            turns=[]
            previous_question=''
            for turn in ep['turns']:
                brain.context.append_text(f"Caretaker: {turn['question']}\nMochi:",brain.tokenizer)
                start=time.perf_counter()
                generated=brain.generate_grounded_speech(Observation.from_dict(turn['observation']),
                    explicit_memories=[Engram.from_dict(m) for m in turn['memories']],
                    temperature=0,max_new_tokens=16,current_question=turn['question'],
                    previous_question=previous_question).split('\n')[0].strip() or '...'
                elapsed=time.perf_counter()-start
                brain.context.append_text(f' {generated}\n',brain.tokenizer)
                previous_question=turn['question']
                turns.append({'question':turn['question'],'target':turn['target'],'generated':generated,
                              'kind':turn['kind'],'correct':equivalent(generated,turn['target']),
                              'seconds':elapsed})
            output.append({'seed':ep['seed'],'family':ep['family'],'turns':turns,
                           'correct':all(t['correct'] for t in turns)})
    finally:
        brain.memory_bank=bank
    return output


def metrics(rows):
    turns=[t for e in rows for t in e['turns']]
    return {'turn_rate':sum(t['correct'] for t in turns)/len(turns),
            'episode_rate':sum(e['correct'] for e in rows)/len(rows),
            'by_kind':{k:sum(t['correct'] for t in turns if t['kind']==k)/sum(t['kind']==k for t in turns)
                       for k in sorted({t['kind'] for t in turns})},
            'mean_turn_seconds':sum(t['seconds'] for t in turns)/len(turns)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','train','evaluate'])
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--checkpoint',type=Path,default=BASE)
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--readout',action='store_true',help='Train only the residual speech decoder on cached frozen features')
    parser.add_argument('--sensory-readout',action='store_true',help='Also train the direct unprivileged observation conditioner')
    parser.add_argument('--body-readout',action='store_true',help='Also train the nonlinear numerical body conditioner')
    parser.add_argument('--utterance-readout',action='store_true',help='Also train projections of genuine current and previous caretaker words')
    parser.add_argument('--augment-questions',action='store_true',help='Train question contrasts at identical snapshots and varied dialogue positions')
    parser.add_argument('--text-query',action='store_true',help='Decode from native final dialogue token rather than the virtual speech query')
    parser.add_argument('--fresh-readout',action='store_true',help='Initialize a fresh decoder while retaining all frozen parent inputs')
    parser.add_argument('--steps',type=int,default=1500)
    parser.add_argument('--learning-rate',type=float,default=.003)
    parser.add_argument('--split',choices=['development','reserved'],default='development')
    parser.add_argument('--seed-offset',type=int,default=0,help='Disjoint seed ranges for a new prepared dataset')
    parser.add_argument('--train-seed-count',type=int,default=96)
    parser.add_argument('--cue-counterfactuals',action='store_true',help='Train on four real cue variants with identical body/geometry/questions')
    args=parser.parse_args()
    if args.mode == 'train' and args.split != 'development':
        parser.error('Training may evaluate development only; reserved episodes are a separate final check')
    if (args.sensory_readout or args.body_readout or args.utterance_readout or args.text_query or args.fresh_readout) and not args.readout:
        parser.error('Decoder options require --readout')
    if args.seed_offset < 0 or (args.seed_offset and args.mode != 'prepare'):
        parser.error('--seed-offset must be nonnegative and applies only to prepare')
    torch.set_num_threads(2)
    torch.manual_seed(20261010)
    session=TerrariumSession(checkpoint_path=args.checkpoint,habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    brain=session.brain
    if args.mode=='prepare':
        args.data.mkdir(exist_ok=False,parents=True)
        splits={'train':list(range(11000,11000+args.train_seed_count)),'development':list(range(12000,12024)),
                'reserved':list(range(13000,13048))}
        splits={key:[seed+args.seed_offset for seed in seeds] for key,seeds in splits.items()}
        assert all(set(splits[a]).isdisjoint(splits[b]) for a in splits for b in splits if a!=b)
        for split,seeds in splits.items():
            episodes=make_episodes(session,seeds,split)
            if split=='train' and args.cue_counterfactuals:
                for variant in range(1,4):
                    episodes+=make_episodes(session,seeds,split,cue_variant=variant)
            write_json(args.data/f'{split}.json',episodes)
        write_json(args.data/'plan.json',{'checkpoint_sha256':sha256_file(args.checkpoint),
            'splits':splits,'phrases':PHRASES,'five_turn_episodes':True,
            'criteria':{'turn_rate':.9,'episode_rate':.8,'greeting_rate':.95},
            'source_sha256':sha256_file(Path(__file__)),
            'cue_counterfactuals':args.cue_counterfactuals,
            'development_phrases':'seen during adaptive repair; reserved phrasing remains disjoint',
            'data_sha256':{k:sha256_file(args.data/f'{k}.json') for k in splits},
            'scope':'authored supervision; real session outcomes; no hidden-affordance teacher labels'})
        (args.data/'source_snapshot.py').write_text(Path(__file__).read_text())
        print('Prepared splits:',{k:len(v) for k,v in splits.items()},flush=True)
        return
    episodes=json.loads((args.data/f'{args.split}.json').read_text())
    if args.output is None:
        parser.error('--output is required')
    args.output.mkdir(exist_ok=False,parents=True)
    if args.mode=='evaluate':
        rows=evaluate(brain,episodes)
        write_json(args.output/'transcripts.json',rows)
        write_json(args.output/'results.json',metrics(rows));print(metrics(rows),flush=True)
        return
    for p in brain.parameters():
        p.requires_grad_(False)
    if args.readout:
        if args.fresh_readout:
            torch.manual_seed(20261010)
            brain.speech_readout[0].reset_parameters()
            brain.speech_readout[2].weight.data.zero_()
            brain.speech_readout[2].bias.data.zero_()
            brain.speech_readout_conditioner.weight.data.zero_()
            brain.speech_body_conditioner[2].weight.data.zero_()
            brain.speech_body_conditioner[2].bias.data.zero_()
            brain.speech_utterance_conditioner.weight.data.zero_()
        brain.speech_readout.requires_grad_(True)
        brain.speech_readout.enabled.fill_(True)
        brain.speech_readout.use_text_query.fill_(args.text_query)
        if args.sensory_readout:
            brain.speech_readout_conditioner.requires_grad_(True)
        if args.body_readout:
            brain.speech_body_conditioner.requires_grad_(True)
        if args.utterance_readout:
            brain.speech_utterance_conditioner.requires_grad_(True)
    else:
        brain.speech_query_embed.requires_grad_(True)
        brain.speech_body_query.requires_grad_(True)
    brain.speech_start_head.token_ids.fill_(-1)
    brain.speech_start_head.vocabulary_only.fill_(False)
    snapshots={n:p.detach().clone() for n,p in brain.named_parameters() if not p.requires_grad}
    plain=language_loss(brain)
    train=flatten(brain,json.loads((args.data/'train.json').read_text()),augment=args.augment_questions)
    write_json(args.output/'plan.json',{'base_sha256':sha256_file(args.checkpoint),
        'data_plan_sha256':sha256_file(args.data/'plan.json'),'train_samples':len(train),
        'epochs':None if args.readout else args.epochs,'steps':args.steps if args.readout else None,
        'lr':args.learning_rate,'batch':128 if args.readout else 12,
        'trainable':'speech readout only' if args.readout else 'speech query + body query',
        'sensory_conditioner':args.sensory_readout,'question_contrasts':args.augment_questions,
        'body_conditioner':args.body_readout,
        'utterance_conditioner':args.utterance_readout,
        'use_text_query':args.text_query,'fresh_readout':args.fresh_readout,
        'effective_trainable_parameters':sum(p.numel() for p in brain.parameters() if p.requires_grad),
        'source_sha256':sha256_file(Path(__file__))})
    (args.output/'source_snapshot.py').write_text(Path(__file__).read_text())
    opt=torch.optim.AdamW([p for p in brain.parameters() if p.requires_grad],lr=args.learning_rate)
    history=[]
    if args.readout:
        chunks=[];targets=[];sensory_chunks=[];utterance_chunks=[]
        with torch.no_grad():
            for start in range(0,len(train),12):
                hidden,labels=hidden_targets(brain,train[start:start+12])
                keep=labels!=-100;chunks.append(hidden[keep].detach());targets.append(labels[keep])
                sensory=brain.speech_features(brain.encoder.encode([s['observation'] for s in train[start:start+12]]))
                repeated=sensory[:,None,:].expand(-1,hidden.size(1),-1)[keep]
                sensory_chunks.append(repeated)
                utterances=brain.speech_utterance_features(train[start:start+12])
                utterances=utterances[:,None,:].expand(-1,hidden.size(1),-1)[keep]
                utterance_chunks.append(utterances)
                if start==0:
                    full=loss(brain,train[:12])
                    cached=F.cross_entropy(brain.speech_logits(hidden[keep],repeated,utterances),labels[keep])
                    assert torch.allclose(full,cached,atol=1e-6,rtol=1e-6)
            features=torch.cat(chunks);labels=torch.cat(targets);sensory=torch.cat(sensory_chunks);utterances=torch.cat(utterance_chunks)
        cache_path=Path(tempfile.mkdtemp(prefix='mochlings-dialogue-cache-'))/'training.pt'
        torch.save({'hidden':features,'labels':labels,'sensory':sensory,'utterances':utterances},cache_path)
        (args.output/'cached-training.pt').symlink_to(cache_path)
        print('Cached',len(labels),'answer positions; cache loss matches complete prefix loss',flush=True)
        generator=torch.Generator().manual_seed(20261010)
        for step in range(args.steps):
            indices=torch.randint(len(labels),(128,),generator=generator)
            hidden=features[indices]
            opt.zero_grad()
            logits=brain.speech_logits(hidden,sensory[indices],utterances[indices])
            value=F.cross_entropy(logits,labels[indices])
            assert torch.isfinite(value)
            value.backward();torch.nn.utils.clip_grad_norm_([p for p in brain.parameters() if p.requires_grad],1.)
            opt.step()
            if (step+1)%250==0:
                history.append({'step':step+1,'loss':value.item(),'token_accuracy':(logits.argmax(-1)==labels[indices]).float().mean().item()})
                brain.save_bridge_checkpoint(args.output/f'step-{step+1}.pt',extra_meta={'speech_readout_steps':step+1,'base_sha256':sha256_file(args.checkpoint)})
                print(history[-1],flush=True)
    else:
        for epoch in range(args.epochs):
            order=list(range(len(train)));random.Random(20261010+epoch).shuffle(order);values=[]
            for start in range(0,len(order),12):
                opt.zero_grad();value=loss(brain,[train[i] for i in order[start:start+12]])
                assert torch.isfinite(value)
                value.backward();torch.nn.utils.clip_grad_norm_([p for p in brain.parameters() if p.requires_grad],1.)
                opt.step();values.append(value.item())
            history.append(sum(values)/len(values));print('Epoch',epoch+1,'loss',history[-1],flush=True)
    for n,p in brain.named_parameters():
        if n in snapshots: assert torch.equal(p,snapshots[n]),n
    assert language_loss(brain)==plain
    brain.save_bridge_checkpoint(args.output/'candidate.pt',extra_meta={
        'base_checkpoint_sha256':sha256_file(args.checkpoint),'dialogue_training':{
            'data_plan_sha256':sha256_file(args.data/'plan.json'),'train_samples':len(train),
            'epochs':None if args.readout else args.epochs,'steps':args.steps if args.readout else None,
            'trainable':'speech readout only' if args.readout else 'speech query + body query','vocabulary_restriction':False}})
    rows=evaluate(brain,episodes);write_json(args.output/'transcripts.json',rows)
    summary={**metrics(rows),'history':history,'all_non_speech_parameters_exact':True,
             'plain_language_exact':True,'checkpoint_sha256':sha256_file(args.output/'candidate.pt')}
    write_json(args.output/'results.json',summary);print(summary,flush=True)


if __name__=='__main__':
    main()
