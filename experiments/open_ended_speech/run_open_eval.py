#!/usr/bin/env python3
"""Open-Ended Speech Evaluation Suite runner (offline, CPU-only, seed=42).

Runs a configured ``MochiCausalBrain`` arm over the open (or frozen blind)
split, audits replies with the deterministic rubric, optionally runs the four
causal perturbation batteries, verifies the motor-logit invariant
(``motor_logit_max_abs_diff == 0.0``: the speech adapter must not move action
logits) and CPU latency (median_ms / p95_ms), and exports a blinded manual
review pack (stratified 40-item sample).

Usage (from the repository root):

    HF_HOME="$HOME/.cache/huggingface" PYTHONPATH=. .venv/bin/python \
        experiments/open_ended_speech/run_open_eval.py \
        --arm-name v2_default --checkpoint mvp-0.11 \
        --speech-adapter mochi/adapters/speech_grounded_v2.pt \
        --split open --skip-causal --out-dir artifacts/open_ended_speech

BLIND-SPLIT OUTPUT POLICY: with ``--split blind`` the stdout summary prints
ONLY aggregate metrics, per-category counts, ``disjointness=True`` and
``BLIND_SET_SHA256``. Blind prompt/response strings are never printed to
stdout; they appear only inside the manual-review pack files written to
``--out-dir`` (which exist precisely for human review).

The blind split must not be inspected or run during development of the suite.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = 42
MAX_NEW_TOKENS = 16
DEFAULT_ADAPTER = REPO_ROOT / "mochi" / "adapters" / "speech_grounded_v2.pt"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Open-ended speech evaluation suite (CPU-only, offline).")
    ap.add_argument("--arm-name", default="v2_default", help="Label for the evaluated arm.")
    ap.add_argument("--checkpoint", default="mvp-0.11", help="Bridge checkpoint id from mochi.checkpoints.")
    ap.add_argument("--speech-adapter", default=str(DEFAULT_ADAPTER), help="Path to the speech adapter .pt (or 'none').")
    ap.add_argument("--split", choices=("open", "blind"), default="open")
    ap.add_argument("--skip-causal", action="store_true", help="Skip the 4 causal perturbation batteries.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "open_ended_speech"))
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--max-items", type=int, default=None, help="Cap standalone items (quick verification).")
    ap.add_argument("--max-dialogues", type=int, default=None, help="Cap dialogues (quick verification).")
    ap.add_argument("--review-sample", type=int, default=40, help="Manual review pack sample size.")
    return ap.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def load_arm(checkpoint_id: str, speech_adapter: Optional[str]):
    """Build the brain: mvp bridge -> snapshot base state -> optional adapter."""
    from mochi.brain.causal import MochiCausalBrain
    from mochi.checkpoints import checkpoint_identity, resolve_checkpoint

    ckpt = resolve_checkpoint(checkpoint_id=checkpoint_id, allow_download=False, repo_root=REPO_ROOT)
    brain = MochiCausalBrain(device="cpu", seed=SEED)
    brain.load_bridge_checkpoint(ckpt)
    base_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}
    info: Dict[str, Any] = {
        "checkpoint_id": checkpoint_id,
        "checkpoint_path": str(ckpt.relative_to(REPO_ROOT)),
        "checkpoint_identity": checkpoint_identity(ckpt),
        "ancestor_hash": brain.get_ancestor_hash(),
        "speech_adapter": None,
    }
    adapter_path = None if (speech_adapter in (None, "", "none")) else Path(speech_adapter)
    if adapter_path is not None:
        if not adapter_path.is_absolute():
            adapter_path = REPO_ROOT / adapter_path
        brain.load_speech_adapter(adapter_path)
        info["speech_adapter"] = {
            "path": str(adapter_path.relative_to(REPO_ROOT)),
            "sha256": sha256_file(adapter_path),
        }
    return brain, base_state, info


def motor_logits(brain, spec) -> torch.Tensor:
    """Action-query motor logits (verb + target); speech path untouched."""
    brain.context.clear()
    prev_bank = brain.memory_bank
    brain.memory_bank = None
    try:
        batch = brain.encoder.encode([spec.observation])
        verb_logits, target_logits, _ = brain.forward_prefix_and_text(batch, None, query_type="action")
        return torch.cat([verb_logits[0], target_logits[0]], dim=-1).detach().float()
    finally:
        brain.memory_bank = prev_bank


def run_standalone(brain, items, max_new_tokens: int, max_items: Optional[int]) -> List[Dict[str, Any]]:
    from experiments.open_ended_speech import scenarios
    from experiments.open_ended_speech.causal_tests import attach_scenario_memories

    records: List[Dict[str, Any]] = []
    chosen = list(items) if max_items is None else list(items)[:max_items]
    for item in chosen:
        spec = scenarios.build_scenario(item.scenario)
        attach_scenario_memories(brain, spec)
        brain.context.clear()
        brain.context.append_text(f"Caretaker: {item.text}\nMochi:", brain.tokenizer)
        torch.manual_seed(SEED)
        t0 = time.perf_counter()
        resp = brain.generate_grounded_speech(
            spec.observation, max_new_tokens=max_new_tokens, temperature=0.0,
            current_question=item.text, previous_question=None,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        records.append({
            "record_id": item.item_id,
            "kind": "standalone",
            "category": item.category,
            "scenario": item.scenario,
            "text": item.text,
            "response": resp,
            "turn_index": 0,
            "dialogue_id": None,
            "mutations_applied": [],
            "truth": spec.truth,
            "latency_ms": round(latency_ms, 2),
        })
    return records


def run_dialogues(brain, dialogues, max_new_tokens: int, max_dialogues: Optional[int]) -> List[Dict[str, Any]]:
    from experiments.open_ended_speech import scenarios
    from experiments.open_ended_speech.causal_tests import attach_scenario_memories

    records: List[Dict[str, Any]] = []
    chosen = list(dialogues) if max_dialogues is None else list(dialogues)[:max_dialogues]
    for dlg in chosen:
        spec = scenarios.build_scenario(dlg.scenario)
        brain.context.clear()
        prev_q: Optional[str] = None
        mutations_applied: List[str] = []
        for ti, turn in enumerate(dlg.turns):
            if turn.mutation:
                spec = scenarios.apply_mutation(spec, turn.mutation)
                mutations_applied.append(turn.mutation)
            attach_scenario_memories(brain, spec)
            brain.context.append_text(f"Caretaker: {turn.text}\nMochi:", brain.tokenizer)
            torch.manual_seed(SEED)
            t0 = time.perf_counter()
            resp = brain.generate_grounded_speech(
                spec.observation, max_new_tokens=max_new_tokens, temperature=0.0,
                current_question=turn.text, previous_question=prev_q,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            brain.context.append_text(f" {resp}\n", brain.tokenizer)
            prev_q = turn.text
            records.append({
                "record_id": f"{dlg.dialogue_id}_t{ti}",
                "kind": "dialogue",
                "category": "E_multiturn_dialogue",
                "scenario": dlg.scenario,
                "text": turn.text,
                "response": resp,
                "turn_index": ti,
                "dialogue_id": dlg.dialogue_id,
                "mutations_applied": list(mutations_applied),
                "truth": spec.truth,
                "latency_ms": round(latency_ms, 2),
            })
    return records


def load_split(split: str):
    if split == "open":
        from experiments.open_ended_speech import prompts
        prompts.verify_disjointness()
        return prompts.STANDALONE_ITEMS, prompts.DIALOGUES, prompts.category_counts(), prompts.total_turn_count(), None
    from experiments.open_ended_speech import blind_prompts
    summary = blind_prompts.blind_summary()  # counts + digest only, no content
    return (
        blind_prompts.BLIND_STANDALONE_ITEMS,
        blind_prompts.BLIND_DIALOGUES,
        blind_prompts.blind_category_counts(),
        blind_prompts.blind_total_turn_count(),
        summary,
    )


def stratified_review_sample(records: Sequence[Dict[str, Any]], n: int, seed: int = SEED) -> List[Dict[str, Any]]:
    """Deterministic stratified sample across categories (largest remainder)."""
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_cat.setdefault(r["category"], []).append(r)
    total = len(records)
    cats = sorted(by_cat)
    quotas = {c: n * len(by_cat[c]) / total for c in cats}
    alloc = {c: int(quotas[c]) for c in cats}
    remainder = n - sum(alloc.values())
    for c in sorted(cats, key=lambda c: quotas[c] - alloc[c], reverse=True)[:remainder]:
        alloc[c] += 1
    rng = random.Random(seed)
    sample: List[Dict[str, Any]] = []
    for c in cats:
        pool = list(by_cat[c])
        rng.shuffle(pool)
        sample.extend(pool[: alloc[c]])
    return sample


def export_review_pack(records, sample, out_dir: Path, split: str, arm_name: str) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"manual_review_sheet_{split}_{arm_name}.json"
    md_path = out_dir / f"manual_review_sheet_{split}_{arm_name}.md"
    by_id = {r["record_id"]: r for r in records}
    pack = {
        "split": split,
        "arm": arm_name,
        "seed": SEED,
        "n_sampled": len(sample),
        "instructions": (
            "Blinded manual review: score each sampled turn on naturalness, "
            "grounding correctness, calibration (appropriate uncertainty on "
            "B/C), and multi-turn coherence. Automated rubric flags are "
            "included for triage only."
        ),
        "items": [
            {
                "record_id": r["record_id"],
                "category": r["category"],
                "scenario": r["scenario"],
                "turn_index": r["turn_index"],
                "prompt": r["text"],
                "response": r["response"],
                "latency_ms": r["latency_ms"],
                "rubric_flags": by_id[r["record_id"]]["flags"] if "flags" in by_id.get(r["record_id"], {}) else None,
            }
            for r in sample
        ],
    }
    json_path.write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# Manual review sheet — split={split} arm={arm_name} (n={len(sample)}, seed={SEED})",
        "",
        "| record_id | category | scenario | turn | prompt | response | flags |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sample:
        flags = r.get("flags") or {}
        flag_str = ",".join(k for k, v in sorted(flags.items()) if v) or "-"
        lines.append(
            f"| {r['record_id']} | {r['category']} | {r['scenario']} | {r['turn_index']} "
            f"| {r['text']} | {r['response']} | {flag_str} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def render_summary_md(metrics, per_category, checks, split, arm_name, blind_summary) -> str:
    lines = [
        f"# Open-ended speech eval — split={split} arm={arm_name} (seed={SEED}, temperature=0.0, CPU)",
        "",
        "## Checks",
        "",
        f"- motor_logit_max_abs_diff == 0.0: {checks['motor_logit_max_abs_diff'] == 0.0} ({checks['motor_logit_max_abs_diff']})",
        f"- disjointness: {checks['disjointness']}",
    ]
    if blind_summary is not None:
        lines.append(f"- BLIND_SET_SHA256: {blind_summary['BLIND_SET_SHA256']}")
        lines.append(f"- blind counts per category: {blind_summary['counts_per_category']}")
    lines += [
        "",
        "## Rubric metrics",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for k, v in metrics.items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## Per-category", "", "| category | n | unique | top1_collapse | template_intrusion | contradiction | uncertainty | coherence |", "|---|---|---|---|---|---|---|---|"]
    for cat, m in sorted(per_category.items()):
        lines.append(
            f"| {cat} | {m['n']} | {m['unique_rate']} | {m['top1_collapse']} | {m['template_intrusion_rate']} "
            f"| {m['grounding_contradiction_rate']} | {m['uncertainty_rate']} | {m['coherence_score']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    from experiments.open_ended_speech import rubric, scenarios

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    items, dialogues, counts, total_turns, blind_summary = load_split(args.split)
    checks: Dict[str, Any] = {"disjointness": True}
    if blind_summary is not None:
        checks["blind_disjointness"] = blind_summary["disjointness"]
        checks["BLIND_SET_SHA256"] = blind_summary["BLIND_SET_SHA256"]

    brain, base_state, arm_info = load_arm(args.checkpoint, args.speech_adapter)

    # --- motor invariant: base bridge vs adapter-loaded arm --------------
    spec_s1 = scenarios.build_scenario("s1_hungry_two")
    brain.load_state_dict(base_state)
    ml_base = motor_logits(brain, spec_s1)
    if arm_info["speech_adapter"] is not None:
        from mochi.brain.causal import MochiCausalBrain  # noqa: F401  (already loaded)
        brain.load_speech_adapter(REPO_ROOT / arm_info["speech_adapter"]["path"])
    ml_arm = motor_logits(brain, spec_s1)
    motor_diff = float((ml_arm - ml_base).abs().max().item())
    checks["motor_logit_max_abs_diff"] = motor_diff

    # --- eval loop ---------------------------------------------------------
    records = run_standalone(brain, items, args.max_new_tokens, args.max_items)
    records += run_dialogues(brain, dialogues, args.max_new_tokens, args.max_dialogues)

    # --- rubric audit -------------------------------------------------------
    report = rubric.audit_records(records, scenarios.build_scenario_map())
    metrics = report["metrics"]
    metrics["median_ms"] = metrics.pop("median_latency_ms")
    metrics["p95_ms"] = metrics.pop("p95_latency_ms")
    checks["median_ms"] = metrics["median_ms"]
    checks["p95_ms"] = metrics["p95_ms"]

    # --- causal batteries ----------------------------------------------------
    causal_results = None
    if not args.skip_causal:
        from experiments.open_ended_speech import causal_tests
        causal_results = causal_tests.run_all_causal_batteries(brain, items=items)
        brain.load_state_dict(base_state)
        if arm_info["speech_adapter"] is not None:
            brain.load_speech_adapter(REPO_ROOT / arm_info["speech_adapter"]["path"])

    # --- artifacts -----------------------------------------------------------
    split_tag = f"{args.split}_{args.arm_name}"
    flags_by_id = {pr["record_id"]: pr["flags"] for pr in report["records"]}
    result = {
        "split": args.split,
        "arm": arm_info,
        "arm_name": args.arm_name,
        "seed": SEED,
        "temperature": 0.0,
        "device": "cpu",
        "max_new_tokens": args.max_new_tokens,
        "category_counts": counts,
        "total_turns_planned": total_turns,
        "n_records": len(records),
        "checks": checks,
        "metrics": metrics,
        "per_category": report["per_category"],
        "records": [
            {k: v for k, v in r.items() if k != "truth"} | {"flags": flags_by_id.get(r["record_id"], {})}
            for r in records
        ],
        "runtime_seconds": round(time.time() - t_start, 2),
    }
    json_path = out_dir / f"open_eval_{split_tag}.json"
    json_path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")

    if causal_results is not None:
        causal_path = out_dir / f"causal_{split_tag}.json"
        causal_path.write_text(json.dumps(causal_results, indent=2, default=str) + "\n", encoding="utf-8")

    # --- manual review pack (stratified sample; includes rubric flags) -------
    for pr in report["records"]:
        for r in records:
            if r["record_id"] == pr["record_id"]:
                r["flags"] = pr["flags"]
    sample = stratified_review_sample(records, args.review_sample)
    pack_json, pack_md = export_review_pack(records, sample, out_dir, args.split, args.arm_name)

    md = render_summary_md(metrics, report["per_category"], checks, args.split, args.arm_name, blind_summary)
    md_path = out_dir / f"open_eval_{split_tag}.md"
    md_path.write_text(md + "\n", encoding="utf-8")

    # --- stdout --------------------------------------------------------------
    print(md)
    print(f"records: {len(records)} (planned turns: {total_turns})")
    print(f"artifacts: {json_path.relative_to(REPO_ROOT)}, {md_path.relative_to(REPO_ROOT)}, "
          f"{pack_json.relative_to(REPO_ROOT)}, {pack_md.relative_to(REPO_ROOT)}")
    if causal_results is not None:
        print(f"causal: {out_dir / f'causal_{split_tag}.json'}")
    if args.split == "blind":
        # Blind output policy: aggregates only, never prompt/response strings.
        print("blind_policy: stdout contains aggregates only; blind content is only in the review pack files.")
    ok = checks["motor_logit_max_abs_diff"] == 0.0 and checks["disjointness"]
    print(f"checks_passed: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
