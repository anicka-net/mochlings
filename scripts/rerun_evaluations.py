#!/usr/bin/env python3
"""Re-run MVP-0.7a/0.7b evaluations under the fixed metric semantics.

Loads the existing trained bridge checkpoints (no retraining) and recomputes:
- MVP-0.7b: offline holdouts, 10-seed closed-loop comparison, acceptance trace.
- MVP-0.7a: offline holdouts (incl. random controls), 10-seed closed-loop.

Existing result JSONs are overwritten with provenance-stamped versions.
"""

from __future__ import annotations

import os

import torch
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from transformers import GPT2Config

from mochi.actions.schema import ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.experiments.learned_mochling_acceptance import (
    run_closed_loop_evaluations,
    run_holdout_evaluations,
)
from mochi.experiments.mvp07b_pipeline import (
    evaluate_closed_loop_comparison,
    evaluate_offline_holdouts,
    run_canonical_acceptance_trace,
)
from mochi.grounding.baselines import SimpleMLPController
from mochi.grounding.dataset import ProceduralDatasetGenerator

CKPT = Path("checkpoints/grounding")

# Modules the current bridge defines; historical checkpoints may lack newer ones.
BRIDGE_MODULES = (
    "body_projector", "entity_projector", "caretaker_projector", "working_projector",
    "memory_projector", "verb_head", "target_query_proj", "target_entity_proj",
)


def load_legacy_bridge(brain, path: Path) -> None:
    """Load a historical bridge checkpoint for re-measurement.

    These artifacts predate the caretaker projector and carry no
    ancestor_revision, so they cannot pass the strict production loader
    (which refuses to invent revisions for unpublished artifacts). This
    loader keeps every check that can still be made honestly:

    - ancestor_model_name must match the live brain's ancestor;
    - ancestor_hash must match the live ancestor's computed hash
      (production ancestors only);
    - every present module is applied via strict load_state_dict (shape
      and key mismatches raise);
    - the historical 5-verb -> 6-verb migrations (PUSH row sentinel and
      23-dim memory content column) replicate load_bridge_checkpoint.

    Modules absent from the artifact (caretaker_projector, speech_query_embed)
    stay at their seeded initialization. For these re-measurements that is
    inert: forward_prefix_and_text zeroes the caretaker prefix whenever no
    caretaker is present, and procedural/closed-loop observations carry none.
    """
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Invalid legacy checkpoint {path}")

    expected_name = state.get("ancestor_model_name")
    if expected_name != brain.model_name:
        raise ValueError(f"Ancestor mismatch for {path.name}: {expected_name!r} != {brain.model_name!r}")
    if brain.model_name != "custom-config":
        stored_hash = state.get("ancestor_hash")
        live_hash = brain.get_ancestor_hash()
        if stored_hash != live_hash:
            raise ValueError(f"Ancestor hash mismatch for {path.name}: {stored_hash!r} != {live_hash!r}")

    # 5-verb -> 6-verb migrations, mirroring load_bridge_checkpoint.
    mp = dict(state.get("memory_projector", {}))
    old_mp = mp.get("proj.weight")
    if isinstance(old_mp, torch.Tensor) and old_mp.shape[1] == 23:
        mp["proj.weight"] = torch.cat((old_mp[:, :19], torch.zeros_like(old_mp[:, :1]), old_mp[:, 19:]), dim=1)
        state["memory_projector"] = mp

    vh = dict(state.get("verb_head", {}))
    historical = isinstance(vh.get("weight"), torch.Tensor) and vh["weight"].shape[0] == 5
    if historical:
        vh["weight"] = torch.cat((vh["weight"][:4], torch.zeros_like(vh["weight"][:1]), vh["weight"][4:]), dim=0)
        vh["bias"] = torch.cat((vh["bias"][:4], torch.full_like(vh["bias"][:1], -10000), vh["bias"][4:]), dim=0)
        state["verb_head"] = vh

    supported_verbs = state.get("supported_verbs")
    if supported_verbs is None:
        supported_verbs = [v.value for v in ActionVerb if not historical or v != ActionVerb.PUSH]

    missing = [m for m in BRIDGE_MODULES if m not in state]
    print(
        f"[legacy-load] {path.name}: historical={historical}, "
        f"modules filled from seeded init: {missing or 'none'}",
        flush=True,
    )

    for mod_name in BRIDGE_MODULES:
        if mod_name in state:
            getattr(brain, mod_name).load_state_dict(state[mod_name])

    with torch.no_grad():
        for p_name in ("action_query_embed", "null_target_logit", "speech_query_embed"):
            if p_name in state:
                getattr(brain, p_name).copy_(state[p_name])

    brain.supported_verbs = [ActionVerb(v) for v in supported_verbs]
    brain.has_speech_query = "speech_query_embed" in state and state.get("has_speech_query", True)
    brain.eval()


def load_legacy_mlp_checkpoint(controller, path: Path) -> None:
    """Load a historical SimpleMLPController checkpoint for re-measurement.

    Historical checkpoints were trained with the 5-verb vocabulary and the
    23-dim engram content vector (no PUSH). Mirrors the causal-brain
    migration: insert a zero PUSH column at verb index 4 of each 23-dim
    memory chunk in the input projection, and a sentinel PUSH row (-10000
    bias) in the verb head. If the checkpoint already matches the current
    schema it is loaded untouched.
    """
    path = Path(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    sd = data["state_dict"]

    first_weight = sd["backbone.0.weight"]
    dim = first_weight.shape[1]
    n_verbs_old = sd["verb_head.weight"].shape[0]

    if dim == controller.in_dim and n_verbs_old == len(controller.verb_list):
        controller.load_state_dict(sd)
        print(f"[legacy-load] {path.name}: current-schema, direct load", flush=True)
        controller.eval()
        return

    # Historical layouts (memory block is last, 23-dim chunks, 5 verbs):
    #   205 = body(4)+entities(88)+working(21)+mem(4*23)     -> missing 4 PUSH cols
    #   184 = body(4)+entities(88)+mem(4*23)                 -> missing 4 PUSH cols + working(21)
    mem_offset = dim - 4 * 23
    missing_working = dim == controller.in_dim - 25
    if not (
        n_verbs_old == len(controller.verb_list) - 1
        and dim in (controller.in_dim - 4, controller.in_dim - 25)
        and mem_offset == 4 + 88
    ):
        raise ValueError(f"Unexpected historical MLP shapes in {path}: {first_weight.shape}, {sd['verb_head.weight'].shape}")

    # Insert zero PUSH column inside each 23-dim memory chunk (local verb index 19).
    rows = [first_weight[:, :mem_offset]]
    for chunk in range(controller.max_memories):
        start = mem_offset + chunk * 23
        rows.append(first_weight[:, start:start + 19])
        rows.append(torch.zeros(first_weight.shape[0], 1))
        rows.append(first_weight[:, start + 19:start + 23])
    sd["backbone.0.weight"] = torch.cat(rows, dim=1)

    # Insert the working-state block (21 zero columns) after entities if absent.
    if missing_working:
        sd["backbone.0.weight"] = torch.cat(
            [sd["backbone.0.weight"][:, :92],
             torch.zeros(first_weight.shape[0], 21),
             sd["backbone.0.weight"][:, 92:]],
            dim=1,
        )

    vh_w = sd["verb_head.weight"]
    vh_b = sd["verb_head.bias"]
    sd["verb_head.weight"] = torch.cat((vh_w[:4], torch.zeros_like(vh_w[:1]), vh_w[4:]), dim=0)
    sd["verb_head.bias"] = torch.cat((vh_b[:4], torch.full_like(vh_b[:1], -10000.0), vh_b[4:]), dim=0)

    controller.load_state_dict(sd)
    print(
        f"[legacy-load] {path.name}: migrated historical MLP "
        f"(input {dim} -> {controller.in_dim}, 5 -> 6 verbs, working_state_filled={missing_working})",
        flush=True,
    )
    controller.eval()


def load_suite() -> dict:
    data = Path("data/grounding")
    return {
        "val": ProceduralDatasetGenerator.load_jsonl(data / "val.jsonl"),
        "test": ProceduralDatasetGenerator.load_jsonl(data / "test.jsonl"),
        "compositional_test": ProceduralDatasetGenerator.load_jsonl(data / "compositional_test.jsonl"),
        "counterfactual_test": ProceduralDatasetGenerator.load_jsonl(data / "counterfactual_test.jsonl"),
    }


def main() -> None:
    only = os.environ.get("RERUN_ONLY", "all")
    t0 = time.time()
    suite = load_suite()
    print(f"Suite sizes: { {k: len(v) for k, v in suite.items()} }", flush=True)

    if only in ("all", "07b"):
        rerun_07b(suite)
    if only in ("all", "07a"):
        rerun_07a(suite)
    print(f"\nALL RE-RUNS COMPLETE in {time.time() - t0:.1f}s", flush=True)


def rerun_07b(suite) -> None:
    print("\n=== Loading MVP-0.7b models ===", flush=True)
    childes = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu")
    childes.load_bridge_checkpoint(CKPT / "childes_mvp07b_bridge.pt")

    baseline = MochiCausalBrain("qyxu1994/instanton-baseline", device="cpu")
    load_legacy_bridge(baseline, CKPT / "baseline_mvp07b_bridge.pt")

    mlp = SimpleMLPController(device="cpu")
    load_legacy_mlp_checkpoint(mlp, CKPT / "simple_mlp_mvp07b.pt")

    models = {"childes": childes, "baseline": baseline, "simple_mlp": mlp}

    print("\n=== MVP-0.7b offline holdouts (recompute) ===", flush=True)
    evaluate_offline_holdouts(models, suite, force_recompute=True)

    print("\n=== MVP-0.7b closed-loop comparison (recompute) ===", flush=True)
    evaluate_closed_loop_comparison(models, force_recompute=True)

    print("\n=== MVP-0.7b acceptance trace (recompute) ===", flush=True)
    report = run_canonical_acceptance_trace(childes)
    print(f"Gate: {'PASSED' if report['gate_passed'] else 'FAILED'}", flush=True)
    print(f"Criteria: {report['criteria']}", flush=True)


def rerun_07a(suite) -> None:
    print("\n=== Loading MVP-0.7a models ===", flush=True)
    a_childes = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu")
    load_legacy_bridge(a_childes, CKPT / "childes_mvp07a_bridge.pt")

    a_baseline = MochiCausalBrain("qyxu1994/instanton-baseline", device="cpu")
    load_legacy_bridge(a_baseline, CKPT / "baseline_mvp07a_bridge.pt")

    a_mlp = SimpleMLPController(device="cpu")
    load_legacy_mlp_checkpoint(a_mlp, CKPT / "simple_mlp_mvp07a.pt")

    rand_config = GPT2Config(vocab_size=50257, n_positions=512, n_embd=512, n_layer=6, n_head=8)
    random_controls = []
    for s in (42, 123, 456):
        r_path = CKPT / f"random_control_seed{s}_bridge.pt"
        if not r_path.exists():
            print(f"SKIP missing random control {r_path}", flush=True)
            continue
        rand_brain = MochiCausalBrain(config=rand_config, device="cpu", seed=s)
        load_legacy_bridge(rand_brain, r_path)
        random_controls.append((s, rand_brain))

    a_models = {
        "childes": a_childes,
        "baseline": a_baseline,
        "simple_mlp": a_mlp,
        "random_controls": random_controls,
    }

    print("\n=== MVP-0.7a holdout evaluations (recompute) ===", flush=True)
    run_holdout_evaluations(a_models, suite, force_recompute=True)

    print("\n=== MVP-0.7a closed-loop evaluations (recompute) ===", flush=True)
    run_closed_loop_evaluations(a_models, force_recompute=True)


if __name__ == "__main__":
    main()
