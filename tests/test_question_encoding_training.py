import torch
from transformers import GPT2Config
from mochi.brain.causal import MochiCausalBrain
from mochi.experiments.terrarium_question_encoding import covering_schedule, mode
from mochi.experiments.question_encoding_preflight import contextual_features
from tests.test_question_encoding_preflight import Tokenizer


def test_covering_schedule_is_balanced_deterministic_and_exhaustive():
    groups={'a':[0,1,2,3],'b':[4,5]}
    schedule=covering_schedule(groups,5,2,7)
    assert schedule==covering_schedule(groups,5,2,7)
    assert set(i for b in schedule for i in b)==set(range(6))
    assert all(sum(i<4 for i in b)==1 for b in schedule)


def test_contextual_modes_match_and_restore_original_method():
    brain=MochiCausalBrain(config=GPT2Config(vocab_size=32,n_embd=16,n_layer=1,
        n_head=2,n_positions=8),context_max_tokens=3,seed=7)
    brain.tokenizer=Tokenizer();brain.eval();original=brain.speech_utterance_features
    rows=[{'question':'1 2 3','previous_question':'4 5'}, {'question':'4 5','previous_question':'1 2 3'}]
    with torch.no_grad(): expected=contextual_features(brain,rows)
    for options in ({}, {'memo':True}, {'reuse':True}):
        with mode(brain,'contextual',**options):
            assert torch.equal(brain.speech_utterance_features(rows),expected)
            brain.reset(seed=7)
            assert torch.equal(brain.speech_utterance_features(rows),expected)
        assert brain.speech_utterance_features==original
    with mode(brain,'embedding'):
        assert brain.speech_utterance_features==original
