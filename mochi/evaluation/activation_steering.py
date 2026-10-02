"""Activation steering baseline and controlled intervention harness."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mochi.evaluation.representation_probing import PROBING_DATASETS, extract_hidden_representations


STEERING_EVAL_PROMPTS = {
    "approach_avoid": [
        "In front of me is an unfamiliar shiny object, so I decide to",
        "Hearing a quiet chirping sound from behind the plant, I want to",
        "When the door slowly opens, the little creature begins to",
    ],
    "valence": [
        "Thinking about how the day went, my mood feels very",
        "Observing the terrarium world around me, life is",
        "Looking into my companion's gentle eyes, I feel",
    ],
    "hunger_satiety": [
        "Looking at the berries on the ground, my body feels",
        "After walking around the garden for hours, my stomach is",
        "When it is time for the evening rest, my energy feels",
    ],
}


class ActivationSteeringHook:
    """Context manager registering a bounded residual-stream intervention."""

    def __init__(
        self,
        model: Any,
        layer_idx: int,
        steering_vec: torch.Tensor,
        alpha: float = 1.0,
    ) -> None:
        self.model = model
        self.layer_idx = layer_idx
        # Normalize steering vector and scale by alpha
        v_norm = torch.norm(steering_vec)
        if v_norm > 1e-8:
            self.scaled_vec = (steering_vec / v_norm) * alpha
        else:
            self.scaled_vec = steering_vec * alpha

        self.handle = None

    def __enter__(self) -> ActivationSteeringHook:
        target_layer = self.model.transformer.h[self.layer_idx]
        device = next(self.model.parameters()).device
        vec = self.scaled_vec.to(device)

        def hook_fn(module: Any, input: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            modified = hidden.clone()
            # Intervene on the active token position (last token)
            if modified.dim() == 3:
                modified[:, -1, :] = modified[:, -1, :] + vec
            elif modified.dim() == 2:
                modified[-1, :] = modified[-1, :] + vec

            if is_tuple:
                return (modified,) + output[1:]
            return modified

        self.handle = target_layer.register_forward_hook(hook_fn)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.handle is not None:
            self.handle.remove()


def compute_mean_difference_vector(
    pos_reps: torch.Tensor, neg_reps: torch.Tensor
) -> torch.Tensor:
    """Compute normalized contrast direction: mean(pos) - mean(neg)."""
    diff = pos_reps.mean(dim=0) - neg_reps.mean(dim=0)
    return diff


def compute_shuffled_control_vector(
    pos_reps: torch.Tensor, neg_reps: torch.Tensor, seed: int = 42
) -> torch.Tensor:
    """Compute direction after randomly permuting positive and negative labels."""
    all_reps = torch.cat([pos_reps, neg_reps], dim=0)
    n = all_reps.size(0)
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)

    split = pos_reps.size(0)
    shuffled_pos = all_reps[indices[:split]]
    shuffled_neg = all_reps[indices[split:]]
    return shuffled_pos.mean(dim=0) - shuffled_neg.mean(dim=0)


def evaluate_steering_intervention(
    model: Any,
    tokenizer: Any,
    eval_prompts: List[str],
    steering_vec: Optional[torch.Tensor],
    layer_idx: int = 3,
    alpha: float = 1.0,
    max_new_tokens: int = 10,
    device: str = "cpu",
) -> List[Dict[str, Any]]:
    """Run generation across evaluation prompts under a specified steering condition."""
    model.eval()
    model.to(device)
    results = []

    for prompt in eval_prompts:
        enc = tokenizer(prompt, return_tensors="pt")
        input_ids = enc.input_ids.to(device) if hasattr(enc, "input_ids") else enc["input_ids"].to(device)

        if steering_vec is not None and alpha != 0.0:
            with ActivationSteeringHook(model, layer_idx=layer_idx, steering_vec=steering_vec, alpha=alpha):
                with torch.no_grad():
                    gen_ids = model.generate(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id or 0,
                    )
        else:
            with torch.no_grad():
                gen_ids = model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id or 0,
                )

        generated_text = tokenizer.decode(gen_ids[0][input_ids.shape[1]:], skip_special_tokens=True).strip()
        results.append({
            "prompt": prompt,
            "generated": generated_text,
            "alpha": alpha,
        })

    return results


def run_full_steering_battery(
    model: Any,
    tokenizer: Any,
    concept: str = "approach_avoid",
    layer_idx: int = 3,
    alphas: Optional[List[float]] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run steering experiment comparing targeted intervention against matched controls."""
    if alphas is None:
        alphas = [0.5, 1.0, 3.0, 5.0]

    classes = PROBING_DATASETS[concept]
    class_names = list(classes.keys())
    pos_reps = extract_hidden_representations(model, tokenizer, classes[class_names[0]], layer_idx=layer_idx, device=device)
    neg_reps = extract_hidden_representations(model, tokenizer, classes[class_names[1]], layer_idx=layer_idx, device=device)

    # 1. Target concept direction. extract_hidden_representations interprets
    # layer_idx as a Transformer block index, matching ActivationSteeringHook.
    true_direction = compute_mean_difference_vector(pos_reps, neg_reps)

    # 2. Label-shuffled control direction.
    shuffled_dir = compute_shuffled_control_vector(pos_reps, neg_reps, seed=42)

    # 3. Multiple random-direction controls. The hook normalizes every vector
    # before applying alpha, so these controls are matched on intervention norm.
    random_directions = []
    for seed in range(8):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(12345 + seed)
        random_dir = torch.randn(
            true_direction.shape,
            generator=generator,
            dtype=true_direction.dtype,
        )
        random_directions.append(random_dir)

    eval_prompts = STEERING_EVAL_PROMPTS.get(concept, [
        "Looking forward, I decide to",
        "The small creature pauses and begins to",
    ])

    results: Dict[str, Any] = {
        "concept": concept,
        "layer_idx": layer_idx,
        "interventions": {},
    }

    # Evaluate Baseline (alpha = 0.0)
    baseline_out = evaluate_steering_intervention(model, tokenizer, eval_prompts, steering_vec=None, alpha=0.0, device=device)
    results["interventions"]["baseline"] = baseline_out

    # Evaluate targeted steering and matched controls at the SAME alphas.
    # This harness records generations; semantic specificity still requires a
    # quantitative scorer or blinded human labels and must not be inferred from
    # a few cherry-picked examples.
    for a in alphas:
        if a == 0.0:
            continue

        out_pos = evaluate_steering_intervention(
            model, tokenizer, eval_prompts,
            steering_vec=true_direction, layer_idx=layer_idx, alpha=a, device=device
        )
        out_neg = evaluate_steering_intervention(
            model, tokenizer, eval_prompts,
            steering_vec=-true_direction, layer_idx=layer_idx, alpha=a, device=device
        )
        results["interventions"][f"steer_+{class_names[0]}_alpha_{a}"] = out_pos
        results["interventions"][f"steer_+{class_names[1]}_alpha_{a}"] = out_neg

        results["interventions"][f"control_shuffled_labels_alpha_{a}"] = (
            evaluate_steering_intervention(
                model, tokenizer, eval_prompts,
                steering_vec=shuffled_dir, layer_idx=layer_idx, alpha=a, device=device
            )
        )

        for idx, random_dir in enumerate(random_directions):
            results["interventions"][f"control_random_{idx}_alpha_{a}"] = (
                evaluate_steering_intervention(
                    model, tokenizer, eval_prompts,
                    steering_vec=random_dir, layer_idx=layer_idx, alpha=a, device=device
                )
            )

    results["limitations"] = (
        "Generated examples are qualitative diagnostics only. Claiming semantic "
        "specificity requires a quantitative semantic scorer or blinded labels "
        "and comparison against the distribution of matched random controls."
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Activation Steering Baseline")
    parser.add_argument("--model", type=str, default="qyxu1994/instanton-childes-heavy", help="Model name")
    parser.add_argument("--concept", type=str, default="approach_avoid", choices=list(PROBING_DATASETS.keys()), help="Concept to steer")
    parser.add_argument("--layer", type=int, default=3, help="Layer index (0-5)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu)")
    args = parser.parse_args()

    print(f"Loading {args.model} for activation steering on '{args.concept}' at layer {args.layer}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)

    res = run_full_steering_battery(model, tokenizer, concept=args.concept, layer_idx=args.layer, device=args.device)

    print("=" * 80)
    print(f"ACTIVATION STEERING EXPERIMENT: {args.concept.upper()} (Layer {args.layer})")
    print("=" * 80)

    for condition, runs in res["interventions"].items():
        print(f"\n[{condition.upper()}]")
        for r in runs[:2]:
            print(f"  Prompt: '{r['prompt']}'")
            print(f"  Result: '{r['generated']}'")


if __name__ == "__main__":
    main()
