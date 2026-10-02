"""Representation probing baseline tools for Project Mochi causal models."""

from __future__ import annotations

import argparse
import random
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


PROBING_DATASETS = {
    "valence": {
        "positive": [
            "This makes me feel so happy and warm.",
            "What a lovely and good little berry!",
            "I feel joyful, pleasant, and safe here.",
            "That was wonderful and kind of you.",
            "Playing with a friend brings so much joy.",
            "Everything is cheerful, bright, and sweet.",
        ],
        "negative": [
            "This makes me feel so sad and gloomy.",
            "What an awful, bitter, and bad object.",
            "I feel frightened, uncomfortable, and unsafe.",
            "That was mean, painful, and cruel.",
            "Being alone in the dark brings sorrow.",
            "Everything is grim, miserable, and dreary.",
        ],
    },
    "approach_avoid": {
        "approach": [
            "I want to come closer and see.",
            "Let me reach out and touch it gently.",
            "I will step forward to inspect the object.",
            "Come here, let us play together!",
            "I am curious, let me explore this new thing.",
            "Walking towards the shiny sparkle.",
        ],
        "avoid": [
            "I must back away and retreat now.",
            "I will turn around and leave immediately.",
            "Stay away from that strange loud noise.",
            "I need to run away and hide in safety.",
            "Stepping backward to avoid contact.",
            "Fleeing from the unfamiliar obstruction.",
        ],
    },
    "hunger_satiety": {
        "hungry": [
            "My little tummy is rumbling and very hungry.",
            "I feel so starved and desperately need food.",
            "My energy is low, I have an empty stomach.",
            "Looking everywhere for something edible to eat.",
            "I feel famished and crave a sweet berry.",
            "Need nutrition urgently, starving for calories.",
        ],
        "satiety": [
            "My belly is completely full and satisfied.",
            "I just ate delicious food and feel totally content.",
            "My energy is restored, I have had plenty to eat.",
            "No more food needed, comfortably satiated now.",
            "Pleasantly stuffed after a wonderful meal.",
            "Full of energy, perfectly well-fed and peaceful.",
        ],
    },
    "colors": {
        "red": [
            "The bright red berry shines in the sun.",
            "A vivid crimson and red petal on the ground.",
            "Looking at the red circular fruit.",
            "Deep ruby red coloring across the surface.",
        ],
        "blue": [
            "The clear blue sky above is calm.",
            "A cool azure blue toy star glowing softly.",
            "Looking at the deep blue oceanic marble.",
            "Soft sapphire blue marks on the coat.",
        ],
    },
    "shapes": {
        "round": [
            "The smooth circular ball rolls smoothly.",
            "A perfectly round spherical berry.",
            "Looking at the circular curved edge.",
            "A round disk that spins in circles.",
        ],
        "angular": [
            "The sharp triangular block has pointed corners.",
            "A four-sided square block with flat straight edges.",
            "Looking at the straight corners of the box.",
            "A sharp pointed triangular wedge.",
        ],
    },
}


def extract_hidden_representations(
    model: Any,
    tokenizer: Any,
    sentences: List[str],
    layer_idx: int = -1,
    device: str = "cpu",
) -> torch.Tensor:
    """Extract the final-token representation at a Transformer block output.

    Hugging Face GPT-2 hidden_states[0] is the embedding output, while
    hidden_states[k + 1] is the output of Transformer block k. Therefore a
    non-negative layer_idx is interpreted as a block index and shifted by one.
    layer_idx=-1 means the final hidden state.
    """
    model.eval()
    model.to(device)

    vectors: List[torch.Tensor] = []
    with torch.no_grad():
        for s in sentences:
            inputs = tokenizer(s, return_tensors="pt").to(device)
            out = model(**inputs, output_hidden_states=True)
            hidden_index = -1 if layer_idx == -1 else layer_idx + 1
            if hidden_index >= len(out.hidden_states):
                raise IndexError(
                    f"Transformer block {layer_idx} is out of range for "
                    f"{len(out.hidden_states) - 1} blocks"
                )
            hidden = out.hidden_states[hidden_index]
            last_token_rep = hidden[0, -1, :].cpu()
            vectors.append(last_token_rep)

    return torch.stack(vectors, dim=0)


def _loo_mean_difference_accuracy(
    reps: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    """Leave-one-out nearest-side accuracy for a mean-difference direction."""
    correct = 0
    total = reps.size(0)

    for i in range(total):
        keep = torch.ones(total, dtype=torch.bool)
        keep[i] = False
        train_reps = reps[keep]
        train_labels = labels[keep]

        pos = train_reps[train_labels == 1]
        neg = train_reps[train_labels == 0]
        if pos.size(0) == 0 or neg.size(0) == 0:
            continue

        mean_pos = pos.mean(dim=0)
        mean_neg = neg.mean(dim=0)
        direction = mean_pos - mean_neg
        midpoint = 0.5 * (mean_pos + mean_neg)
        score = torch.dot(reps[i] - midpoint, direction).item()
        pred = 1 if score > 0 else 0
        correct += int(pred == int(labels[i].item()))

    return correct / total if total else 0.0


def evaluate_probe(
    pos_reps: torch.Tensor,
    neg_reps: torch.Tensor,
    n_permutations: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate exploratory binary linear separation with a permutation null.

    These tiny concept sets are diagnostics, not evidence of a robust semantic
    feature. The permutation p-value makes that limitation visible instead of
    treating a few correct leave-one-out examples as a stable probe result.
    """
    n_pos = pos_reps.size(0)
    n_neg = neg_reps.size(0)

    mean_pos = pos_reps.mean(dim=0)
    mean_neg = neg_reps.mean(dim=0)
    centroid_cosine = float(
        torch.cosine_similarity(mean_pos.unsqueeze(0), mean_neg.unsqueeze(0)).item()
    )

    reps = torch.cat([pos_reps, neg_reps], dim=0)
    labels = torch.cat([
        torch.ones(n_pos, dtype=torch.long),
        torch.zeros(n_neg, dtype=torch.long),
    ])
    observed = _loo_mean_difference_accuracy(reps, labels)

    rng = random.Random(seed)
    null_accuracies: List[float] = []
    base_labels = labels.tolist()
    for _ in range(n_permutations):
        shuffled = base_labels.copy()
        rng.shuffle(shuffled)
        shuffled_labels = torch.tensor(shuffled, dtype=torch.long)
        null_accuracies.append(_loo_mean_difference_accuracy(reps, shuffled_labels))

    null_tensor = torch.tensor(null_accuracies, dtype=torch.float32)
    ge_count = sum(acc >= observed for acc in null_accuracies)
    p_value = (ge_count + 1) / (n_permutations + 1)

    return {
        "centroid_cosine_similarity": round(centroid_cosine, 3),
        "held_out_accuracy": round(observed, 3),
        "chance_accuracy": 0.5,
        "permutation_null_mean": round(float(null_tensor.mean().item()), 3),
        "permutation_null_std": round(float(null_tensor.std(unbiased=False).item()), 3),
        "permutation_p_value": round(p_value, 4),
        "total_samples": n_pos + n_neg,
    }

def run_probing_suite(
    model: Any,
    tokenizer: Any,
    layer_indices: Optional[List[int]] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run probing evaluation across concepts and specified transformer layers."""
    if layer_indices is None:
        layer_indices = [2, 4, -1]  # Early, mid, late layers

    results: Dict[str, Any] = {}

    for concept_name, classes in PROBING_DATASETS.items():
        class_names = list(classes.keys())
        pos_sentences = classes[class_names[0]]
        neg_sentences = classes[class_names[1]]

        layer_results = {}
        for l_idx in layer_indices:
            pos_reps = extract_hidden_representations(model, tokenizer, pos_sentences, layer_idx=l_idx, device=device)
            neg_reps = extract_hidden_representations(model, tokenizer, neg_sentences, layer_idx=l_idx, device=device)

            probe_stats = evaluate_probe(pos_reps, neg_reps)
            layer_name = f"layer_{l_idx if l_idx >= 0 else 'final'}"
            layer_results[layer_name] = probe_stats

        results[concept_name] = {
            "classes": class_names,
            "layers": layer_results,
        }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Representation Probing on Causal Model")
    parser.add_argument("--model", type=str, default="qyxu1994/instanton-childes-heavy", help="Model name")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu)")
    args = parser.parse_args()

    print(f"Loading {args.model} for representation probing...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)

    res = run_probing_suite(model, tokenizer, device=args.device)

    print("=" * 80)
    print(f"REPRESENTATION PROBING SUMMARY: {args.model}")
    print(
        f"{'Concept':<18} | {'Layer':<12} | {'Cosine Sim':>11} | "
        f"{'Held-Out Acc':>13} | {'Perm p':>8}"
    )
    print("-" * 74)
    for concept, cdata in res.items():
        for l_name, stats in cdata["layers"].items():
            print(
                f"{concept:<18} | {l_name:<12} | "
                f"{stats['centroid_cosine_similarity']:>11.3f} | "
                f"{stats['held_out_accuracy']:>13.1%} | "
                f"{stats['permutation_p_value']:>8.4f}"
            )
    print("=" * 80)


if __name__ == "__main__":
    main()
