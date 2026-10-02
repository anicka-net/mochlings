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


def evaluate_language_sanity(
    model: Any,
    tokenizer: Any,
    prompts_data: Optional[Dict[str, List[Dict[str, str]]]] = None,
    device: str = "cpu",
    max_gen_tokens: int = 12,
) -> Dict[str, Any]:
    """Run comprehensive language sanity battery across all concept categories."""
    if prompts_data is None:
        prompts_data = load_prompts_dataset()

    model.eval()
    model.to(device)

    category_results: Dict[str, Any] = {}
    total_loss = 0.0
    total_prompts = 0

    for category, items in prompts_data.items():
        cat_loss = 0.0
        samples = []

        for item in items:
            prompt = item["prompt"]
            target = item.get("target", "")

            # Tokenize prompt
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            input_ids = enc.input_ids

            with torch.no_grad():
                # 1. Compute prompt perplexity / loss
                outputs = model(input_ids, labels=input_ids)
                loss = outputs.loss.item()
                cat_loss += loss
                total_loss += loss
                total_prompts += 1

                # 2. Greedy generation
                gen_ids = model.generate(
                    input_ids,
                    max_new_tokens=max_gen_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id or 0,
                )
                generated_continuation = tokenizer.decode(
                    gen_ids[0][input_ids.shape[1]:], skip_special_tokens=True
                ).strip()

            samples.append({
                "prompt": prompt,
                "target": target,
                "generated": generated_continuation,
                "loss": round(loss, 3),
            })

        avg_cat_loss = cat_loss / len(items) if items else 0.0
        ppl = math.exp(min(avg_cat_loss, 20.0))
        category_results[category] = {
            "avg_loss": round(avg_cat_loss, 3),
            "perplexity": round(ppl, 2),
            "num_items": len(items),
            "samples": samples,
        }

    overall_avg_loss = total_loss / total_prompts if total_prompts else 0.0
    overall_ppl = math.exp(min(overall_avg_loss, 20.0))

    return {
        "overall_avg_loss": round(overall_avg_loss, 3),
        "overall_perplexity": round(overall_ppl, 2),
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
    print(f"Overall Perplexity: {res['overall_perplexity']} | Avg Loss: {res['overall_avg_loss']}")
    print("=" * 80)

    for cat_name, cat_data in res["categories"].items():
        print(f"\n[{cat_name.upper()}] (PPL: {cat_data['perplexity']})")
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
