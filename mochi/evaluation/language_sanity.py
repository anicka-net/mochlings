"""Language sanity evaluation battery for ancestral BabyLM candidate models."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_prompts_dataset(data_path: Optional[Path] = None) -> Dict[str, List[Dict[str, str]]]:
    """Load curated human-written prompt battery."""
    if data_path is None:
        data_path = Path(__file__).parent / "data" / "language_prompts.json"
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)



def _input_ids(tokenizer: Any, text: str, device: str) -> torch.Tensor:
    """Tokenize text and return a [1, seq] tensor on the requested device."""
    enc = tokenizer(text, return_tensors="pt")
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
    return ids.to(device)


def conditional_target_loss(
    model: Any,
    tokenizer: Any,
    prompt: str,
    target: str,
    device: str = "cpu",
) -> tuple[float, int]:
    """Return mean NLL and token count for target conditioned on prompt."""
    if not target:
        return 0.0, 0

    continuation = target if prompt.endswith((" ", "\n", "\t")) else " " + target
    prompt_ids = _input_ids(tokenizer, prompt, device)
    full_ids = _input_ids(tokenizer, prompt + continuation, device)

    prompt_len = prompt_ids.size(1)
    prefix_matches = (
        full_ids.size(1) > prompt_len
        and torch.equal(full_ids[:, :prompt_len], prompt_ids)
    )

    if not prefix_matches:
        target_ids = _input_ids(tokenizer, continuation, device)
        full_ids = torch.cat([prompt_ids, target_ids], dim=1)

    labels = full_ids.clone()
    labels[:, :prompt_len] = -100

    # Causal-LM loss shifts labels by one position internally.
    target_token_count = int((labels[:, 1:] != -100).sum().item())
    if target_token_count <= 0:
        return 0.0, 0

    with torch.no_grad():
        outputs = model(full_ids, labels=labels)
    return float(outputs.loss.item()), target_token_count

def evaluate_language_sanity(
    model: Any,
    tokenizer: Any,
    prompts_data: Optional[Dict[str, List[Dict[str, str]]]] = None,
    device: str = "cpu",
    max_gen_tokens: int = 12,
) -> Dict[str, Any]:
    """Run language sanity battery using target-conditional loss as primary metric.

    Prompt-only perplexity is retained as an auxiliary corpus-familiarity
    diagnostic. It must not be described as task accuracy or referent
    consistency.
    """
    if prompts_data is None:
        prompts_data = load_prompts_dataset()

    model.eval()
    model.to(device)

    category_results: Dict[str, Any] = {}
    total_target_nll = 0.0
    total_target_tokens = 0
    total_prompt_loss = 0.0
    total_prompts = 0

    for category, items in prompts_data.items():
        cat_target_nll = 0.0
        cat_target_tokens = 0
        cat_prompt_loss = 0.0
        samples = []

        for item in items:
            prompt = item["prompt"]
            target = item.get("target", "")
            input_ids = _input_ids(tokenizer, prompt, device)

            with torch.no_grad():
                prompt_outputs = model(input_ids, labels=input_ids)
                prompt_loss = float(prompt_outputs.loss.item())
                gen_ids = model.generate(
                    input_ids,
                    max_new_tokens=max_gen_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id or 0,
                )
                generated_continuation = tokenizer.decode(
                    gen_ids[0][input_ids.shape[1]:], skip_special_tokens=True
                ).strip()

            target_loss, target_tokens = conditional_target_loss(
                model, tokenizer, prompt, target, device=device
            )

            cat_prompt_loss += prompt_loss
            total_prompt_loss += prompt_loss
            total_prompts += 1

            if target_tokens > 0:
                weighted_nll = target_loss * target_tokens
                cat_target_nll += weighted_nll
                cat_target_tokens += target_tokens
                total_target_nll += weighted_nll
                total_target_tokens += target_tokens

            samples.append({
                "prompt": prompt,
                "target": target,
                "generated": generated_continuation,
                "prompt_loss": round(prompt_loss, 3),
                "target_conditional_loss": round(target_loss, 3),
                "target_tokens": target_tokens,
            })

        avg_prompt_loss = cat_prompt_loss / len(items) if items else 0.0
        avg_target_loss = cat_target_nll / cat_target_tokens if cat_target_tokens else 0.0
        category_results[category] = {
            "conditional_target_avg_loss": round(avg_target_loss, 3),
            "conditional_target_perplexity": round(math.exp(min(avg_target_loss, 20.0)), 2),
            "prompt_avg_loss": round(avg_prompt_loss, 3),
            "prompt_perplexity": round(math.exp(min(avg_prompt_loss, 20.0)), 2),
            "target_token_count": cat_target_tokens,
            "num_items": len(items),
            "samples": samples,
        }

    overall_target_loss = total_target_nll / total_target_tokens if total_target_tokens else 0.0
    overall_prompt_loss = total_prompt_loss / total_prompts if total_prompts else 0.0

    return {
        "overall_conditional_target_avg_loss": round(overall_target_loss, 3),
        "overall_conditional_target_perplexity": round(math.exp(min(overall_target_loss, 20.0)), 2),
        "overall_prompt_avg_loss": round(overall_prompt_loss, 3),
        "overall_prompt_perplexity": round(math.exp(min(overall_prompt_loss, 20.0)), 2),
        "target_token_count": total_target_tokens,
        "total_prompts": total_prompts,
        "categories": category_results,
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Language Sanity on Causal Model")
    parser.add_argument("--model", type=str, default="qyxu1994/instanton-childes-heavy", help="Hugging Face model ID or path")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (default cpu)")
    parser.add_argument("--output-json", type=str, default=None, help="Path to save JSON summary")
    args = parser.parse_args()

    print(f"Loading {args.model} on {args.device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)

    res = evaluate_language_sanity(model, tokenizer, device=args.device)

    print("=" * 80)
    print(f"LANGUAGE SANITY RESULTS FOR: {args.model}")
    print(
        f"Conditional target PPL: {res['overall_conditional_target_perplexity']} | "
        f"Prompt-only PPL: {res['overall_prompt_perplexity']}"
    )
    print("=" * 80)

    for cat_name, cat_data in res["categories"].items():
        print(
            f"\n[{cat_name.upper()}] "
            f"(target PPL: {cat_data['conditional_target_perplexity']}, "
            f"prompt PPL: {cat_data['prompt_perplexity']})"
        )
        for s in cat_data["samples"][:2]:  # Show top 2 samples
            print(f"  Prompt:    '{s['prompt']}'")
            print(f"  Generated: '{s['generated']}'")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"\nSaved full results to {args.output_json}")


if __name__ == "__main__":
    main()
