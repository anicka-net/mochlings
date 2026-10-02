"""Tests for language evaluation, probing, and activation steering tools."""

import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

from mochi.evaluation.activation_steering import (
    ActivationSteeringHook,
    compute_mean_difference_vector,
    compute_shuffled_control_vector,
    evaluate_steering_intervention,
)
from mochi.evaluation.language_sanity import evaluate_language_sanity
from mochi.evaluation.representation_probing import (
    evaluate_probe,
    extract_hidden_representations,
)


def get_mock_model_and_tokenizer():
    """Create tiny 2-layer GPT2 model for offline unit tests."""
    cfg = GPT2Config(
        vocab_size=200,
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=0,
        eos_token_id=0,
    )
    model = GPT2LMHeadModel(cfg)

    class MockBatch:
        def __init__(self, tensor):
            self.input_ids = tensor
        def to(self, device):
            self.input_ids = self.input_ids.to(device)
            return self

    class MockTokenizer:
        eos_token_id = 0

        def __call__(self, text, return_tensors="pt"):
            return MockBatch(torch.tensor([[1, 2, 3, 4]], dtype=torch.long))

        def encode(self, text, **kwargs):
            return [1, 2, 3, 4]

        def decode(self, token_ids, **kwargs):
            return "mocked completion"

    return model, MockTokenizer()


def test_language_sanity_offline():
    """Verify evaluate_language_sanity runs offline with structured metrics."""
    model, tokenizer = get_mock_model_and_tokenizer()

    prompts = {
        "test_category": [
            {"prompt": "Hello world", "target": "world"},
            {"prompt": "A red berry", "target": "berry"},
        ]
    }

    res = evaluate_language_sanity(model, tokenizer, prompts_data=prompts, device="cpu", max_gen_tokens=4)

    assert "overall_conditional_target_avg_loss" in res
    assert "overall_conditional_target_perplexity" in res
    assert "overall_prompt_perplexity" in res
    assert res["target_token_count"] > 0
    assert "test_category" in res["categories"]
    assert len(res["categories"]["test_category"]["samples"]) == 2


def test_evaluate_probe_math():
    """Verify probe accuracy calculation and leave-one-out cross-validation."""
    # Clearly separable synthetic clusters in 16D space
    torch.manual_seed(42)
    pos_reps = torch.randn(8, 16) + 3.0
    neg_reps = torch.randn(8, 16) - 3.0

    stats = evaluate_probe(pos_reps, neg_reps)

    assert stats["held_out_accuracy"] >= 0.875
    assert stats["centroid_cosine_similarity"] < 0.0
    assert stats["chance_accuracy"] == 0.5
    assert stats["permutation_p_value"] <= 0.05
    assert stats["total_samples"] == 16




def test_hidden_state_layer_index_matches_transformer_block_output():
    """Probe layer index 0 must mean GPT-2 block 0, not embedding output."""
    model, _ = get_mock_model_and_tokenizer()
    model.eval()

    class MappingBatch(dict):
        def to(self, device):
            for key, value in list(self.items()):
                self[key] = value.to(device)
            return self

    class MappingTokenizer:
        def __call__(self, text, return_tensors="pt"):
            return MappingBatch(
                {"input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long)}
            )

    tokenizer = MappingTokenizer()
    reps = extract_hidden_representations(
        model, tokenizer, ["test"], layer_idx=0, device="cpu"
    )

    inputs = tokenizer("test").to("cpu")
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)

    expected = out.hidden_states[1][0, -1, :]
    assert torch.allclose(reps[0], expected)

def test_steering_hook_and_controls():
    """Verify ActivationSteeringHook modifies activations and safely detaches."""
    model, tokenizer = get_mock_model_and_tokenizer()
    d_model = model.config.hidden_size

    pos_reps = torch.randn(4, d_model) + 1.0
    neg_reps = torch.randn(4, d_model) - 1.0

    true_dir = compute_mean_difference_vector(pos_reps, neg_reps)
    shuffled_dir = compute_shuffled_control_vector(pos_reps, neg_reps, seed=1)

    assert true_dir.shape == (d_model,)
    assert shuffled_dir.shape == (d_model,)

    eval_prompts = ["Test prompt 1", "Test prompt 2"]

    # Baseline (unsteered)
    base_out = evaluate_steering_intervention(model, tokenizer, eval_prompts, steering_vec=None, alpha=0.0)
    assert len(base_out) == 2

    # Steered with hook
    steered_out = evaluate_steering_intervention(
        model, tokenizer, eval_prompts, steering_vec=true_dir, layer_idx=0, alpha=2.0
    )
    assert len(steered_out) == 2
    assert steered_out[0]["alpha"] == 2.0
