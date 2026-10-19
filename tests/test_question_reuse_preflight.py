from unittest.mock import patch
import pytest
import torch
from transformers import GPT2Config
from mochi.brain.causal import MochiCausalBrain
from mochi.experiments.question_encoding_preflight import contextual_features
from mochi.experiments.question_reuse_preflight import reuse_features
from tests.test_question_encoding_preflight import Tokenizer


def test_reuse_exact_hits_misses_cap_changes_and_episode_reset():
    brain = MochiCausalBrain(config=GPT2Config(vocab_size=32, n_embd=16,
        n_layer=1, n_head=2, n_positions=8), context_max_tokens=3, seed=7)
    brain.tokenizer = Tokenizer(); brain.eval()
    with torch.inference_mode():
        _, entry, _ = reuse_features(brain, {'question': '9 1 2 3'})
        row = {'question': '4 5', 'previous_question': '1 2 3'}
        oracle = contextual_features(brain, [row])
        with patch.object(brain.model.base_model, 'forward', wraps=brain.model.base_model.forward) as forward:
            value, _, hit = reuse_features(brain, row, entry)
            assert hit and forward.call_count == 1 and torch.equal(value, oracle)
            forward.reset_mock()
            value, _, hit = reuse_features(brain, row, None)
            assert not hit and forward.call_count == 2 and torch.equal(value, oracle)
        brain.context.max_tokens = 2
        value, _, hit = reuse_features(brain, row, entry)
        assert not hit and torch.equal(value, contextual_features(brain, [row]))
        value, _, hit = reuse_features(brain, {'question':'4 5'}, None)
        assert not hit and torch.count_nonzero(value[0, 16:]) == 0
    with pytest.raises(ValueError):
        reuse_features(brain, row)
    brain.train()
    with torch.inference_mode(), pytest.raises(ValueError):
        reuse_features(brain, row)
