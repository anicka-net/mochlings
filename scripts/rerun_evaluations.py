#!/usr/bin/env python3
"""Re-run MVP-0.7b (and optionally 0.7a layout-port) evaluations.

Loads existing trained bridge checkpoints (no retraining) and recomputes:

- MVP-0.7b (default): offline holdouts, 10-seed closed-loop comparison,
  acceptance trace. These models are current-layout artifacts; the results
  directory is the canonical one.
- MVP-0.7a (opt-in via RERUN_ONLY=07a-port): the 0.7a-era checkpoints
  predate the working/caretaker prefix tokens, so they can only be measured
  as an explicitly seeded LAYOUT PORT. Port results are written to a separate
  directory (never the preserved native-era results), with a provenance
  record of source digests, layout, and initialization seeds.
- MVP-0.11 (opt-in via RERUN_ONLY=011): recompute the mvp-0.11 dynamics
  evaluations (offline holdouts, closed-loop under the mvp-0.11 dynamics
  profile, acceptance trace, caretaker/language metrics) from the existing
  trained checkpoints. No retraining.

The native-era 0.7a results directory is treated as immutable evidence.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from transformers import GPT2Config

from mochi.brain.causal import MochiCausalBrain, load_historical_bridge_checkpoint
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
RESULTS_07B = Path("research/results/mvp-0.7b")
NATIVE_RESULTS_07A = Path("research/results/mvp-0.7a")
PORT_RESULTS_07A = Path("research/results/mvp-0.7a-layout-port")

# The 0.7a constructions below pass this seed so that the seeded-init fill of
# absent modules (working/caretaker projectors) is reproducible. Without it,
# port behavior depends on ambient torch state (measured: up to 0.21 max
# verb-probability drift on holdout samples).
PORT_INIT_SEED = 42


def load_suite() -> dict:
    data = Path("data/grounding")
    return {
        "val": ProceduralDatasetGenerator.load_jsonl(data / "val.jsonl"),
        "test": ProceduralDatasetGenerator.load_jsonl(data / "test.jsonl"),
        "compositional_test": ProceduralDatasetGenerator.load_jsonl(data / "compositional_test.jsonl"),
        "counterfactual_test": ProceduralDatasetGenerator.load_jsonl(data / "counterfactual_test.jsonl"),
    }


def main() -> None:
    # Default: only the supported current-layout re-measurement. The 0.7a
    # layout port must be requested explicitly and never writes to the
    # native-era directory.
    only = os.environ.get("RERUN_ONLY", "07b")
    t0 = time.time()
    suite = load_suite()
    print(f"Suite sizes: { {k: len(v) for k, v in suite.items()} }", flush=True)

    if only in ("all", "07b"):
        rerun_07b(suite)
    if only == "07a-port":
        rerun_07a_port(suite)
    if only == "07-cl":
        rerun_07_closed_loop()
    if only == "011":
        rerun_011(suite)
    print(f"\nALL RE-RUNS COMPLETE in {time.time() - t0:.1f}s", flush=True)


def sync_011_summary(results_dir, acceptance_report, caretaker_metrics) -> bool:
    """Refresh the pipeline summary's decision fields from recomputed reports.

    Without this, a re-measurement that flips a gate or regression outcome
    leaves a stale successful summary beside failed detailed reports. Only
    the recomputable decision fields are rewritten; historical fields (e.g.
    recorded training provenance) are preserved and the refresh is recorded
    explicitly.
    """
    import json

    summary_path = Path(results_dir) / "pipeline_summary.json"
    if not summary_path.exists():
        return False
    with open(summary_path, "r") as f:
        summary = json.load(f)
    summary["gate_passed"] = acceptance_report["gate_passed"]
    summary["criteria"] = acceptance_report["criteria"]
    summary["caretaker_language_regression_passed"] = caretaker_metrics["regression_thresholds_passed"]
    summary["remeasured"] = {
        "source": "rerun_evaluations RERUN_ONLY=011",
        "note": "decision fields refreshed from the recomputed detailed reports",
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    return True


def rerun_011(suite) -> None:
    """Recompute mvp-0.11 dynamics evaluations from existing checkpoints (no retraining)."""
    from mochi.experiments.mvp011_pipeline import (
        RESULTS_DIR,
        WORLD_DYNAMICS,
        evaluate_mvp011_caretaker_language,
        evaluate_mvp011_closed_loop,
    )

    print("\n=== Loading MVP-0.11 models (no retraining) ===", flush=True)
    childes = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu")
    childes.load_bridge_checkpoint(CKPT / "childes_mvp011_bridge.pt")

    # The baseline ancestor (qyxu1994/instanton-baseline) has no pinned
    # revision, so its bridge artifacts carry no ancestor_revision; the
    # strict production loader refuses those. Same handling as the 0.7b
    # baseline: the historical loader keeps every honest check and applies
    # no migrations to current-layout 6-verb payloads.
    baseline = MochiCausalBrain("qyxu1994/instanton-baseline", device="cpu", seed=PORT_INIT_SEED)
    load_historical_bridge_checkpoint(baseline, CKPT / "baseline_mvp011_bridge.pt")

    mlp = SimpleMLPController(device="cpu")
    mlp.load_checkpoint(CKPT / "simple_mlp_mvp011.pt")

    models = {"childes": childes, "baseline": baseline, "simple_mlp": mlp}

    print("\n=== MVP-0.11 offline holdouts (recompute) ===", flush=True)
    evaluate_offline_holdouts(models, suite, results_dir=RESULTS_DIR, force_recompute=True)

    print(f"\n=== MVP-0.11 closed-loop under {WORLD_DYNAMICS} dynamics (recompute) ===", flush=True)
    evaluate_mvp011_closed_loop(models, results_dir=RESULTS_DIR, force_recompute=True)

    print("\n=== MVP-0.11 acceptance trace under mvp-0.11 dynamics (recompute) ===", flush=True)
    report = run_canonical_acceptance_trace(childes, results_dir=RESULTS_DIR, seed=42, dynamics=WORLD_DYNAMICS)
    print(f"Gate: {'PASSED' if report['gate_passed'] else 'FAILED'}", flush=True)
    print(f"Criteria: {report['criteria']}", flush=True)

    print("\n=== MVP-0.11 caretaker/language regression metrics (recompute) ===", flush=True)
    caretaker_metrics = evaluate_mvp011_caretaker_language(childes, results_dir=RESULTS_DIR)

    # The summary must agree with the freshly recomputed detailed reports;
    # otherwise a failed re-measurement would sit beside a stale pass.
    if sync_011_summary(RESULTS_DIR, report, caretaker_metrics):
        print(f"Synced {RESULTS_DIR / 'pipeline_summary.json'} decision fields", flush=True)


def rerun_07_closed_loop() -> None:
    """Recompute the mvp-0.7 closed-loop comparison under the fixed causal
    metric (deterministic MLP probability replay + neural/gating attribution)
    using the reproducible run's final checkpoints. No retraining."""
    import json

    from mochi.grounding.closed_loop import ClosedLoopEvaluator
    from mochi.grounding.teacher import InformationLimitedTeacherBrain

    print("\n=== Loading MVP-0.7 final models (no retraining) ===", flush=True)
    childes = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu")
    childes.load_weights(CKPT / "childes_online_final.pt")

    baseline = MochiCausalBrain("qyxu1994/instanton-baseline", device="cpu")
    baseline.load_weights(CKPT / "baseline_online_final.pt")

    mlp = SimpleMLPController(device="cpu")
    mlp.load_checkpoint(CKPT / "simple_mlp_online_final.pt")

    rand_config = GPT2Config(vocab_size=50257, n_positions=512, n_embd=512, n_layer=6, n_head=8)
    random_brain = MochiCausalBrain(config=rand_config, device="cpu")
    random_brain.load_weights(CKPT / "random_transformer_control.pt")

    closed_eval = ClosedLoopEvaluator(episodes=5, max_steps_per_episode=50, base_seed=100)
    cl_results = {}
    print("Evaluating closed-loop: mlp_final...", flush=True)
    cl_results["mlp_final"] = closed_eval.evaluate_controller(mlp, "SimpleMLPController (Online)", attach_memory_bank=True)
    print("Evaluating closed-loop: childes_final...", flush=True)
    cl_results["childes_final"] = closed_eval.evaluate_controller(childes, "MochiCausalBrain (childes-heavy, Online)", attach_memory_bank=True)
    print("Evaluating closed-loop: baseline_final...", flush=True)
    cl_results["baseline_final"] = closed_eval.evaluate_controller(baseline, "MochiCausalBrain (baseline, Online)", attach_memory_bank=True)
    print("Evaluating closed-loop: random_control...", flush=True)
    cl_results["random_control"] = closed_eval.evaluate_controller(random_brain, "MochiCausalBrain (random-frozen-control)", attach_memory_bank=True)
    print("Evaluating closed-loop: teacher...", flush=True)
    teacher = InformationLimitedTeacherBrain()
    cl_results["teacher"] = closed_eval.evaluate_controller(teacher, "InformationLimitedTeacherBrain", attach_memory_bank=True)

    out = Path("research/results/mvp-0.7/closed_loop_comparison.json")
    with open(out, "w") as f:
        json.dump(cl_results, f, indent=2)
    print(f"Wrote {out}", flush=True)

    # Synchronize the pipeline summary's closed-loop section with the same
    # recomputed results, so no committed artifact still carries the old
    # stochastic metrics (re-review finding 5).
    summary_path = Path("research/results/mvp-0.7/pipeline_summary.json")
    if summary_path.exists():
        with open(summary_path, "r") as f:
            summary = json.load(f)
        summary["final_closed_loop_comparison"] = cl_results
        summary["final_closed_loop_comparison_remeasured"] = {
            "source": str(out),
            "reason": "deterministic probability replay + neural/gating attribution",
        }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Synced {summary_path} final_closed_loop_comparison", flush=True)



def rerun_07b(suite) -> None:
    print("\n=== Loading MVP-0.7b models ===", flush=True)
    childes = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu")
    childes.load_bridge_checkpoint(CKPT / "childes_mvp07b_bridge.pt")

    baseline = MochiCausalBrain("qyxu1994/instanton-baseline", device="cpu", seed=PORT_INIT_SEED)
    load_historical_bridge_checkpoint(baseline, CKPT / "baseline_mvp07b_bridge.pt")

    mlp = SimpleMLPController(device="cpu")
    mlp.load_legacy_checkpoint(CKPT / "simple_mlp_mvp07b.pt")

    models = {"childes": childes, "baseline": baseline, "simple_mlp": mlp}

    print("\n=== MVP-0.7b offline holdouts (recompute) ===", flush=True)
    evaluate_offline_holdouts(models, suite, results_dir=RESULTS_07B, force_recompute=True)

    print("\n=== MVP-0.7b closed-loop comparison (recompute) ===", flush=True)
    evaluate_closed_loop_comparison(models, results_dir=RESULTS_07B, force_recompute=True)

    print("\n=== MVP-0.7b acceptance trace (recompute) ===", flush=True)
    report = run_canonical_acceptance_trace(childes)
    print(f"Gate: {'PASSED' if report['gate_passed'] else 'FAILED'}", flush=True)
    print(f"Criteria: {report['criteria']}", flush=True)


def rerun_07a_port(suite) -> None:
    if PORT_RESULTS_07A.resolve() == NATIVE_RESULTS_07A.resolve():
        raise ValueError(
            f"Refusing to overwrite the preserved native-era results at {NATIVE_RESULTS_07A}. "
            f"Layout-port evaluations belong in {PORT_RESULTS_07A}."
        )
    print("\n=== Loading MVP-0.7a models as an explicitly seeded layout port ===", flush=True)
    a_childes = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=PORT_INIT_SEED)
    load_historical_bridge_checkpoint(a_childes, CKPT / "childes_mvp07a_bridge.pt")

    a_baseline = MochiCausalBrain("qyxu1994/instanton-baseline", device="cpu", seed=PORT_INIT_SEED)
    load_historical_bridge_checkpoint(a_baseline, CKPT / "baseline_mvp07a_bridge.pt")

    a_mlp = SimpleMLPController(device="cpu")
    a_mlp.load_legacy_checkpoint(CKPT / "simple_mlp_mvp07a.pt")

    rand_config = GPT2Config(vocab_size=50257, n_positions=512, n_embd=512, n_layer=6, n_head=8)
    random_controls = []
    for s in (42, 123, 456):
        r_path = CKPT / f"random_control_seed{s}_bridge.pt"
        if not r_path.exists():
            print(f"SKIP missing random control {r_path}", flush=True)
            continue
        rand_brain = MochiCausalBrain(config=rand_config, device="cpu", seed=s)
        load_historical_bridge_checkpoint(rand_brain, r_path)
        random_controls.append((s, rand_brain))

    a_models = {
        "childes": a_childes,
        "baseline": a_baseline,
        "simple_mlp": a_mlp,
        "random_controls": random_controls,
    }

    PORT_RESULTS_07A.mkdir(parents=True, exist_ok=True)
    print("\n=== MVP-0.7a layout-port holdout evaluations ===", flush=True)
    run_holdout_evaluations(a_models, suite, results_dir=PORT_RESULTS_07A, force_recompute=True)

    print("\n=== MVP-0.7a layout-port closed-loop evaluations ===", flush=True)
    run_closed_loop_evaluations(a_models, results_dir=PORT_RESULTS_07A, force_recompute=True)

    # Provenance record for the port measurement.
    prov = {
        "measurement": "explicitly requested layout-port evaluation",
        "native_results_dir": str(NATIVE_RESULTS_07A),
        "port_results_dir": str(PORT_RESULTS_07A),
        "init_seed_for_seeded_modules": PORT_INIT_SEED,
        "models": {
            name: (getattr(mod, "historical_checkpoint_provenance", None) or {})
            for name, mod in a_models.items()
            if name != "random_controls"
        },
        "random_controls": {
            f"seed{s}": (getattr(mod, "historical_checkpoint_provenance", None) or {})
            for s, mod in random_controls
        },
    }
    import json

    (PORT_RESULTS_07A / "PORT_PROVENANCE.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")
    print(f"Port provenance written to {PORT_RESULTS_07A / 'PORT_PROVENANCE.json'}", flush=True)


if __name__ == "__main__":
    main()
