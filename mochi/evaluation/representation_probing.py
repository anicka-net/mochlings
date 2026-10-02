"""Representation probing baseline tools for Project Mochi causal models."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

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
    """Extract final token hidden representation at a specific layer for each sentence."""
    model.eval()
    model.to(device)

    vectors: List[torch.Tensor] = []
    with torch.no_grad():
        for s in sentences:
            inputs = tokenizer(s, return_tensors="pt").to(device)
            out = model(**inputs, output_hidden_states=True)
            # out.hidden_states: tuple of (num_layers + 1) tensors [B, seq_len, hidden_size]
            hidden = out.hidden_states[layer_idx]  # Target layer
            last_token_rep = hidden[0, -1, :].cpu()  # [d_model]
            vectors.append(last_token_rep)

    return torch.stack(vectors, dim=0)  # [N, d_model]


def evaluate_probe(
    pos_reps: torch.Tensor,
    neg_reps: torch.Tensor,
) -> Dict[str, float]:
    """Evaluate mean-difference direction and linear separation using leave-one-out cross validation."""
    n_pos = pos_reps.size(0)
    n_neg = neg_reps.size(0)

    # 1. Overall Cosine Similarity between class centroids
    mean_pos = pos_reps.mean(dim=0)
    mean_neg = neg_reps.mean(dim=0)
    centroid_cosine = float(torch.cosine_similarity(mean_pos.unsqueeze(0), mean_neg.unsqueeze(0)).item())

    # 2. Leave-One-Out Cross-Validation accuracy
    correct = 0
    total = n_pos + n_neg

    # Test positive examples held out
    for i in range(n_pos):
        train_pos = torch.cat([pos_reps[:i], pos_reps[i+1:]], dim=0).mean(dim=0)
        direction = (train_pos - mean_neg)
        score = torch.dot(pos_reps[i] - 0.5 * (train_pos + mean_neg), direction).item()
        if score > 0:
            correct += 1

    # Test negative examples held out
    for i in range(n_neg):
        train_neg = torch.cat([neg_reps[:i], neg_reps[i+1:]], dim=0).mean(dim=0)
        direction = (mean_pos - train_neg)
        score = torch.dot(neg_reps[i] - 0.5 * (mean_pos + train_neg), direction).item()
        if score < 0:
            correct += 1

    loo_accuracy = correct / total if total > 0 else 0.0

    return {
        "centroid_cosine_similarity": round(centroid_cosine, 3),
        "held_out_accuracy": round(loo_accuracy, 3),
        "total_samples": total,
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
    print(f"{'Concept':<18} | {'Layer':<12} | {'Cosine Sim':>11} | {'Held-Out Acc':>13}")
    print("-" * 62)
    for concept, cdata in res.items():
        for l_name, stats in cdata["layers"].items():
            print(
                f"{concept:<18} | {l_name:<12} | {stats['centroid_cosine_similarity']:>11.3f} | {stats['held_out_accuracy']:>13.1%}"
            )
    print("=" * 80)


if __name__ == "__main__":
    main()
