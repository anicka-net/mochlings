import torch
from transformers import GPT2Config
from mochi.brain.causal import MochiCausalBrain
from mochi.experiments.question_encoding_preflight import contextual_features


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [int(x) for x in text.split()]


def test_contextual_encoding_uses_only_separate_capped_question_tokens():
    brain = MochiCausalBrain(config=GPT2Config(vocab_size=32, n_embd=16,
        n_layer=1, n_head=2, n_positions=8), context_max_tokens=3, seed=7)
    brain.tokenizer = Tokenizer()
    brain.eval()
    rows = [{'question': '9 1 2 3', 'previous_question': '4 5', 'target': 'secret'},
            {'question': '1 2 3', 'previous_question': '4 5'}]
    with torch.inference_mode():
        result = contextual_features(brain, rows)
        assert result.shape == (2, 32)
        assert torch.equal(result[0], result[1])
        changed = contextual_features(brain, [{'question': '1 2 3', 'previous_question': ''}])
        assert torch.equal(result[0, :16], changed[0, :16])
        assert torch.count_nonzero(changed[0, 16:]) == 0
        assert torch.equal(changed, contextual_features(brain, [{'question': '1 2 3'}]))
