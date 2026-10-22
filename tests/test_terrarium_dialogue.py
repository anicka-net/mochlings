"""Dialogue replay must use generated history and isolate stored memories."""
from types import SimpleNamespace

from mochi.brain.causal import RollingInteractionContext
from mochi.core.physiology import BodyState
from mochi.experiments.terrarium_dialogue import evaluate, equivalent
from mochi.perception.observation import Observation


def test_dialogue_replay_uses_own_reply_and_restores_memory_bank():
    class Tokenizer:
        def encode(self, text, **kwargs):
            return list(text.encode())

    class Brain:
        def __init__(self):
            self.context = RollingInteractionContext(max_tokens=1000)
            self.tokenizer = Tokenizer()
            self.memory_bank = object()
            self.seen = []

        def reset(self, seed):
            self.context.clear()

        def generate_grounded_speech(self, observation, **kwargs):
            assert self.memory_bank is None
            assert kwargs['explicit_memories'] == []
            self.seen.append(bytes(self.context.token_ids).decode())
            return 'Wrong reply.' if len(self.seen) == 1 else 'Hi!'

    brain = Brain()
    original = brain.memory_bank
    obs = Observation(body_state=BodyState()).to_dict()
    turns = [{'question':'Hi!', 'target':'Hi!', 'kind':'greeting',
              'observation':obs, 'memories':[]},
             {'question':'How are you?', 'target':'I am hungry.', 'kind':'state',
              'observation':obs, 'memories':[]}]
    episodes = [{'seed':1,'family':'body','turns':turns},
                {'seed':2,'family':'body','turns':turns[:1]}]
    rows = evaluate(brain, episodes)
    assert 'Mochi: Wrong reply.' in brain.seen[1]
    assert 'Mochi: Hi!' not in brain.seen[1]
    assert brain.seen[2] == 'Caretaker: Hi!\nMochi:'
    assert brain.memory_bank is original
    assert not rows[0]['correct'] and rows[1]['correct']


def test_greeting_match_does_not_accept_body_label_or_extra_claims():
    assert equivalent('Hi!', 'Hi!')
    assert equivalent('Hello.', 'Hi!')
    assert equivalent('Hungry.', 'I am hungry.')
    assert not equivalent('Hungry.', 'Hi!')
    assert not equivalent('Hi! I ate it.', 'Hi!')


def test_cue_counterfactuals_preserve_body_and_do_not_invent_experience():
    from mochi.experiments.terrarium_dialogue import make_episodes
    from mochi.terrarium.habitat import TerrariumHabitat
    from mochi.memory.bank import EngramMemoryBank

    class Session:
        def __init__(self):
            self.habitat = TerrariumHabitat(seed=42, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
            self.memory_bank = EngramMemoryBank()
            self.brain = SimpleNamespace(max_retrieved_memories=4, memory_min_similarity=.6)

        def reset_world(self, seed):
            self.habitat.reset(seed)
            self.memory_bank.clear()

        def step(self, **kwargs):
            raise AssertionError('This case must have no physical intervention')

    session = Session()
    a = make_episodes(session, [14005], 'train', cue_variant=0)[0]
    b = make_episodes(session, [14005], 'train', cue_variant=1)[0]
    assert a['family'] == b['family'] == 'experience'
    assert a['physical_intervention'] is b['physical_intervention'] is None
    for ta, tb in zip(a['turns'], b['turns']):
        assert ta['observation']['body_state'] == tb['observation']['body_state']
        assert ta['question'] == tb['question']
    assert a['turns'][2]['target'] != b['turns'][2]['target']
    assert a['turns'][3]['target'] == b['turns'][3]['target'] == 'Not yet.'
    assert all(not t['memories'] for t in a['turns'] + b['turns'])


def test_training_context_ids_match_live_chunk_appends_and_caps():
    from mochi.experiments.terrarium_dialogue import flatten

    class ChunkTokenizer:
        def encode(self, text, **kwargs):
            # The installed ByteLevel tokenizer injects a leading space for
            # each independently encoded append that lacks one.
            return list((text if text.startswith(' ') else ' '+text).encode())

        def decode(self, ids, **kwargs):
            return bytes(ids).decode()

    tokenizer=ChunkTokenizer()
    context=RollingInteractionContext(max_tokens=128)
    brain=SimpleNamespace(tokenizer=tokenizer,context=context)
    obs=Observation(body_state=BodyState(hunger=.6)).to_dict()
    turns=[{'question':'Hi!' if i==0 else 'Are you hungry?', 'target':'Hi!' if i==0 else 'Yes.',
            'kind':'greeting' if i==0 else 'hungry','observation':obs,'memories':[]} for i in range(8)]
    rows=flatten(brain,[{'seed':1,'turns':turns}])
    for turn,row in zip(turns,rows):
        context.append_text(f"Caretaker: {turn['question']}\nMochi:",tokenizer)
        assert row['text_ids']==context.token_ids
        context.append_text(f" {turn['target']}\n",tokenizer)
    assert len(rows[-1]['text_ids'])==128
    whole=''.join(f"Caretaker: {t['question']}\nMochi: {t['target']}\n" for t in turns[:1])+f"Caretaker: {turns[1]['question']}\nMochi:"
    assert rows[1]['text_ids']!=tokenizer.encode(whole)


def test_question_contrasts_preserve_prior_history_and_available_body():
    from mochi.experiments.terrarium_dialogue import flatten
    class Tokenizer:
        def encode(self, text, **kwargs):
            return list(text.encode())
        def decode(self, ids, **kwargs):
            return bytes(ids).decode()
    tok=Tokenizer();brain=SimpleNamespace(tokenizer=tok,context=RollingInteractionContext(max_tokens=128))
    obs=Observation(body_state=BodyState(hunger=.65,fatigue=.15)).to_dict()
    turns=[{'question':'Hi!', 'target':'Hi!', 'kind':'greeting','observation':obs,'memories':[]},
           {'question':'Are you hungry?', 'target':'Yes.', 'kind':'hungry','observation':obs,'memories':[]}]
    rows=flatten(brain,[{'seed':14,'turns':turns}],augment=True,context_questions=True)
    prior='Caretaker: Hi!\nMochi: Hi!\n'
    contextual=[r for r in rows if r['text'].startswith(prior)]
    by_kind={r['kind']:r for r in contextual}
    assert by_kind['greeting']['target']=='Hi!'
    assert by_kind['hungry']['target']=='Yes.'
    assert by_kind['sleepy']['target']=='No.'
    assert all(r['observation'].body_state.hunger==.65 for r in contextual)
    assert all(bytes(r['text_ids']).decode()==r['text'] for r in contextual)
    assert all(r['history_tokens']==len(prior.encode()) for r in contextual)
    # Contextual Why cannot inherit the empty-history clarification target.
    assert 'why' not in by_kind


def test_live_say_passes_actual_current_and_previous_user_words():
    from mochi.terrarium.session import TerrariumSession
    class Tokenizer:
        def encode(self,text,**kwargs):return list(text.encode())
    class Brain:
        def __init__(self):
            self.context=RollingInteractionContext(max_tokens=128)
            self.tokenizer=Tokenizer();self.calls=[]
        def generate_grounded_speech(self,obs,**kwargs):
            self.calls.append((kwargs['current_question'],kwargs['previous_question']))
            return 'Wrong prior reply.'
    from mochi.memory.bank import EngramMemoryBank
    from mochi.terrarium.appearance import MochlingAppearance
    from mochi.terrarium.cognition import CognitionState
    session=object.__new__(TerrariumSession)
    session.primary_cognition=CognitionState(Brain(),EngramMemoryBank(),MochlingAppearance())
    from mochi.terrarium.creature import CreatureState
    session.habitat=SimpleNamespace(primary_creature=CreatureState(),
                                    get_observation=lambda **kwargs: Observation(body_state=BodyState()))
    session.handle_say(' Hi! ');session.handle_say('Why?')
    assert session.brain.calls==[('Hi!',None),('Why?','Hi!')]
    assert session.last_mochi_utterance_seq==2


def test_body_contrasts_change_only_physiology_at_identical_question_history():
    from copy import deepcopy
    from mochi.experiments.terrarium_body_contrasts import paired_episodes, final_rows
    class Tokenizer:
        def encode(self, text, **kwargs): return list(text.encode())
        def decode(self, ids, **kwargs): return bytes(ids).decode()
    class Session:
        def __init__(self):
            self.brain = SimpleNamespace(tokenizer=Tokenizer(),
                context=RollingInteractionContext(max_tokens=128),
                max_retrieved_memories=4, memory_min_similarity=0)
            self.memory_bank = SimpleNamespace(retrieve=lambda *args, **kw: [])
            self.habitat = SimpleNamespace(body_state=BodyState())
            self.habitat.get_observation = lambda: Observation(body_state=deepcopy(self.habitat.body_state))
        def reset_world(self, seed): pass
    session = Session()
    episodes = paired_episodes(session, [14000, 14001])
    assert episodes == paired_episodes(session, [14000, 14001])
    rows = final_rows(session.brain, episodes)
    assert len(rows) == 64
    assert {r['kind'] for r in rows} == {'hungry','sleepy','state','need'}
    assert {bool(r['history_tokens']) for r in rows} == {False, True}
    for left, right in zip(rows[::2], rows[1::2]):
        assert left['text_ids'] == right['text_ids']
        assert left['question'] == right['question']
        assert left['previous_question'] == right['previous_question']
        assert left['target'] != right['target']
        a, b = left['observation'].to_dict(), right['observation'].to_dict()
        body_a, body_b = a.pop('body_state'), b.pop('body_state')
        assert a == b and left['memories'] == right['memories']
        assert body_a['energy'] == body_b['energy']
        assert body_a['curiosity'] == body_b['curiosity']
    factorial = final_rows(session.brain, paired_episodes(session, [14000], factorial=True))
    assert len(factorial) == 80
    for kind in ('hungry','sleepy','state','need'):
        actual = {(r['observation'].body_state.hunger, r['observation'].body_state.fatigue)
                  for r in factorial if r['kind'] == kind}
        assert actual == {(h,f) for h in [.15,.34,.36,.65] for f in [.15,.84,.86,.9]}
    for left,right in zip(factorial[::2],factorial[1::2]):
        assert left['text_ids'] == right['text_ids'] and left['target'] != right['target']


def test_paired_decision_tokens_follow_common_prefix_and_different_lengths():
    import torch
    import pytest
    from mochi.experiments.terrarium_body_contrasts import contrast_positions
    # Shared "I am" prefix; longer alternative must not shift the decision.
    labels = torch.tensor([1, 2, 30, 0, 1, 2, 40, 41, 0, 10, 0, 20, 0])
    indices = [torch.arange(0,4),torch.arange(4,9),torch.arange(9,11),torch.arange(11,13)]
    assert contrast_positions(indices, labels) == [2,6,9,11]
    with pytest.raises(ValueError, match='no differing'):
        contrast_positions([torch.arange(0,4),torch.arange(0,4)], labels)


def test_recovery_rows_keep_gold_next_answer_after_actual_empty_reply():
    from copy import deepcopy
    from mochi.experiments.terrarium_body_contrasts import recovery_episodes, own_history_rows
    class Tokenizer:
        def encode(self, text, **kw): return list(text.encode())
        def decode(self, ids, **kw): return bytes(ids).decode()
    class Brain:
        def __init__(self):
            self.tokenizer=Tokenizer();self.context=RollingInteractionContext(max_tokens=128)
            self.memory_bank=object();self.calls=0
        def reset(self, seed): self.context.clear();self.calls=0
        def generate_grounded_speech(self, obs, **kw):
            self.calls+=1
            return '' if self.calls==1 else 'Wrong reply.'
    obs=Observation(body_state=BodyState(hunger=.65)).to_dict()
    source=[{'seed':14000,'family':'body','turns':[
        {'question':'Hi!', 'target':'Hi!','kind':'greeting','observation':obs,'memories':[]},
        {'question':'How are you?', 'target':'I am hungry.','kind':'state','observation':obs,'memories':[]}]}]
    unchanged=deepcopy(source);brain=Brain();bank=brain.memory_bank
    variants=recovery_episodes(source,1)
    rows,rollouts=own_history_rows(brain,variants)
    assert source==unchanged
    assert [e['turns'][0]['question'] for e in variants]==['Hi','Hello']
    assert rows[0]['target']=='Hi!' and rows[1]['target']=='I am hungry.'
    assert 'Mochi: ...\n' in bytes(rows[1]['text_ids']).decode()
    assert rows[1]['previous_question']=='Hi' and rows[3]['previous_question']=='Hello'
    assert all(e['turns'][1]['target']=='I am hungry.' for e in variants)
    assert all(e['turns'][0]['generated']=='...' for e in rollouts)
    assert brain.memory_bank is bank
