"""MVP-0.11 Complete Pipeline: Environment Dynamics.

Trains and evaluates controllers under the mvp-0.11 world dynamics profile
(event-based novelty, need-modulated EAT reward, seeded per-seed layouts):

1. Benchmark dataset regeneration (identical splits to MVP-0.7b: the
   procedural generator is dynamics-agnostic).
2. Boundary states plus on-policy rollouts collected in mvp-0.11 worlds,
   both from the frozen MVP-0.10 bridge and from a fresh exploration MLP.
3. MVP-0.10 curriculum rehearsal (social language, caretaker, autonomous
   anchors) to protect PUSH and language grounding from forgetting while the
   childes bridge adapts to the new dynamics.
4. Training of Childes-Heavy (continued from the canonical MVP-0.10 bridge),
   Baseline, and SimpleMLP controllers.
5. Offline evaluation on the untouched benchmark splits.
6. 10-world-seed closed-loop evaluation under mvp-0.11 dynamics.
7. Deterministic learned-Mochling cold-start acceptance gate under
   mvp-0.11 dynamics.
8. Caretaker and language-causality regression metrics for the new bridge
   (same thresholds as MVP-0.10).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from mochi.brain.causal import MochiCausalBrain, load_historical_bridge_checkpoint
from mochi.checkpoints import (
    CHECKPOINT_CATALOG,
    load_stamped_result,
    metrics_provenance_stamp,
    model_config_fingerprint,
    model_effective_digest,
    save_stamped_result,
    sha256_file,
    suite_content_digest,
)
from mochi.experiments.mvp07b_pipeline import (
    evaluate_offline_holdouts,
    run_canonical_acceptance_trace,
    set_seed,
)
from mochi.grounding.baselines import SimpleMLPController
from mochi.grounding.caretaker_curriculum import (
    CaretakerCurriculumGenerator,
    evaluate_caretaker_metrics,
)
from mochi.grounding.closed_loop import ClosedLoopEvaluator
from mochi.grounding.dataset import ProceduralDatasetGenerator
from mochi.grounding.rollout import BoundaryStateGenerator, RolloutCollector
from mochi.grounding.social_curriculum import (
    SocialLanguageCurriculumGenerator,
    evaluate_language_causality,
)
from mochi.grounding.teacher import InformationLimitedTeacherBrain
from mochi.grounding.trainer import SensorimotorTrainer
from mochi.memory.bank import EngramMemoryBank

WORLD_DYNAMICS = "mvp-0.11"
RESULTS_DIR = Path("research/results/mvp-0.11")
BASE_CHILDES_CHECKPOINT = Path("checkpoints/grounding/childes_mvp010_bridge.pt")


def _verify_base_checkpoint(path: Path) -> str:
    """Refuse to build on a substituted base checkpoint."""
    digest = sha256_file(path)
    expected = CHECKPOINT_CATALOG["mvp-0.10"].expected_sha256
    if digest != expected:
        raise ValueError(
            f"Base checkpoint {path} sha256 {digest} does not match the "
            f"catalogued mvp-0.10 digest {expected}"
        )
    return digest


def prepare_mvp011_datasets(
    data_dir: str | Path = "data/grounding",
    num_boundary: int = 300,
    seed: int = 1042,
    device: str = "cpu",
) -> Tuple[List[Any], List[Any], Dict[str, List[Any]]]:
    """Generate the mvp-0.11 training set: benchmark + boundary + dynamics rollouts + rehearsal."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    print("--- Regenerating Benchmark Suite (dynamics-agnostic splits) ---")
    gen = ProceduralDatasetGenerator(seed=42)
    paths = gen.generate_benchmark_suite(data_path, num_train=600, num_eval=150)

    train_orig = gen.load_jsonl(paths["train"])
    val_orig = gen.load_jsonl(paths["val"])
    suite = {
        "val": val_orig,
        "test": gen.load_jsonl(paths["test"]),
        "compositional_test": gen.load_jsonl(paths["compositional_test"]),
        "counterfactual_test": gen.load_jsonl(paths["counterfactual_test"]),
    }

    print(f"--- Generating {num_boundary} Boundary States ---")
    bgen = BoundaryStateGenerator(seed=seed)
    boundary_samples = bgen.generate_boundary_samples(num_samples=num_boundary)

    print("--- Collecting On-Policy Rollouts under mvp-0.11 dynamics ---")
    base_digest = _verify_base_checkpoint(BASE_CHILDES_CHECKPOINT)
    rollout_brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device=device, seed=42)
    rollout_brain.load_bridge_checkpoint(BASE_CHILDES_CHECKPOINT)
    collector_010 = RolloutCollector(base_seed=500, world_dynamics=WORLD_DYNAMICS)
    rollout_010, stats_010 = collector_010.collect_rollout_states(rollout_brain, episodes=3, max_steps=35)
    print(f"MVP-0.10-bridge rollout stats: {stats_010}")

    mlp_temp = SimpleMLPController(device=device, seed=42)
    collector_mlp = RolloutCollector(base_seed=500, world_dynamics=WORLD_DYNAMICS)
    rollout_mlp, stats_mlp = collector_mlp.collect_rollout_states(mlp_temp, episodes=3, max_steps=35)
    print(f"Exploration-MLP rollout stats: {stats_mlp}")

    print("--- Regenerating MVP-0.10 Curricula as Rehearsal ---")
    social_gen = SocialLanguageCurriculumGenerator(seed=42)
    social_samples = social_gen.generate_curriculum(num_push=120, num_language=300, num_composition=150)
    caretaker_gen = CaretakerCurriculumGenerator(seed=42)
    caretaker_samples = caretaker_gen.generate_curriculum(
        num_pointing=80,
        num_counterpoint_pairs=50,
        num_touch=50,
        num_hold=30,
        num_idle=60,
    )
    base_gen = ProceduralDatasetGenerator(seed=42)
    anchor_samples = base_gen.generate_curriculum_split(num_samples=160, split_name="train", seed=42)

    combined = (
        list(train_orig)
        + boundary_samples
        + rollout_010
        + rollout_mlp
        + social_samples
        + caretaker_samples
        + anchor_samples
    )
    random.Random(842).shuffle(combined)
    print(f"Total MVP-0.11 Training Samples: {len(combined)}")
    print(f"  (base mvp-0.10 checkpoint sha256: {base_digest[:16]}...)")

    return combined, val_orig, suite


def train_mvp011_models(
    train_samples: List[Any],
    val_samples: List[Any],
    checkpoints_dir: str | Path = "checkpoints/grounding",
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: str = "cpu",
    force_retrain: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train the MVP-0.11 controllers on the dynamics-augmented dataset.

    The Childes-Heavy controller continues from the canonical MVP-0.10 bridge
    (6-verb vocabulary, caretaker + language grounding preserved through
    rehearsal); Baseline and SimpleMLP train fresh for controlled comparison.
    """
    ckpt_dir = Path(checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    models: Dict[str, Any] = {}
    training_meta: Dict[str, Any] = {}

    # 1. Childes-Heavy Controller (continued from mvp-0.10)
    ch_path = ckpt_dir / "childes_mvp011_bridge.pt"
    set_seed(42)
    childes = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device=device, seed=42)
    if ch_path.exists() and not force_retrain:
        print(f"\n--- Loading Existing Childes-Heavy Checkpoint ({ch_path.name}) ---")
        childes.load_bridge_checkpoint(ch_path)
        # Recover the training provenance recorded inside the artifact so a
        # cached run reports the same base-checkpoint identity as a fresh
        # training run instead of silently returning empty metadata.
        state = torch.load(ch_path, map_location="cpu", weights_only=True)
        recorded_base = (state.get("metadata") or {}).get("base_checkpoint_sha256")
        current_base = sha256_file(BASE_CHILDES_CHECKPOINT)
        if recorded_base is not None and recorded_base != current_base:
            raise ValueError(
                f"Cached {ch_path.name} was trained from base checkpoint "
                f"{recorded_base[:16]}..., but the current base artifact digest is "
                f"{current_base[:16]}...; refusing to mix provenance."
            )
        training_meta["childes"] = {"base_checkpoint_sha256": recorded_base or current_base}
        training_meta["childes"]["training_run"] = "cached_artifact"
    else:
        print("\n--- Training Childes-Heavy Controller (MVP-0.11, from mvp-0.10 bridge) ---")
        base_digest = _verify_base_checkpoint(BASE_CHILDES_CHECKPOINT)
        childes.load_bridge_checkpoint(BASE_CHILDES_CHECKPOINT)
        trainer_ch = SensorimotorTrainer(childes, lr=lr)
        trainer_ch.train_epochs(
            train_samples, val_samples=val_samples, epochs=epochs, batch_size=batch_size, shuffle_seed=42
        )
        trainer_ch.verify_backbone_unchanged()
        childes.save_bridge_checkpoint(
            ch_path,
            extra_meta={
                "epochs": epochs,
                "train_samples": len(train_samples),
                "base_checkpoint_sha256": base_digest,
                "world_dynamics": WORLD_DYNAMICS,
            },
        )
        training_meta["childes"] = {"base_checkpoint_sha256": base_digest}
        training_meta["childes"]["training_run"] = "fresh"
    models["childes"] = childes

    # 2. Baseline Controller (fresh ancestor, controlled comparison)
    b_path = ckpt_dir / "baseline_mvp011_bridge.pt"
    set_seed(42)
    baseline = MochiCausalBrain("qyxu1994/instanton-baseline", device=device, seed=42)
    if b_path.exists() and not force_retrain:
        print(f"\n--- Loading Existing Baseline Checkpoint ({b_path.name}) ---")
        # The instanton-baseline ancestor has no pinned revision, so its
        # bridge artifacts carry no ancestor_revision and the strict
        # production loader refuses them (same handling as the 0.7b
        # baseline in scripts/rerun_evaluations.py). The research loader
        # keeps every honest check (single-read snapshot, digest, ancestor
        # hash, preflight-before-mutate) and applies no migrations to this
        # complete current-layout 6-verb payload.
        load_historical_bridge_checkpoint(baseline, b_path)
    else:
        print("\n--- Training Baseline Controller (MVP-0.11) ---")
        trainer_b = SensorimotorTrainer(baseline, lr=lr)
        trainer_b.train_epochs(
            train_samples, val_samples=val_samples, epochs=epochs, batch_size=batch_size, shuffle_seed=42
        )
        baseline.save_bridge_checkpoint(
            b_path,
            extra_meta={"epochs": epochs, "train_samples": len(train_samples), "world_dynamics": WORLD_DYNAMICS},
        )
    models["baseline"] = baseline

    # 3. SimpleMLP Baseline (fresh, controlled comparison)
    mlp_path = ckpt_dir / "simple_mlp_mvp011.pt"
    set_seed(42)
    mlp = SimpleMLPController(device=device, seed=42)
    if mlp_path.exists() and not force_retrain:
        print(f"\n--- Loading Existing SimpleMLP Checkpoint ({mlp_path.name}) ---")
        mlp.load_checkpoint(mlp_path)
    else:
        print("\n--- Training SimpleMLP Controller (MVP-0.11) ---")
        mlp.train_epochs(
            train_samples, val_samples=val_samples, epochs=epochs, batch_size=batch_size, shuffle_seed=42
        )
        mlp.save_checkpoint(mlp_path)
    models["simple_mlp"] = mlp

    return models, training_meta


def evaluate_mvp011_closed_loop(
    models: Dict[str, Any],
    results_dir: str | Path = RESULTS_DIR,
    episodes: int = 10,
    max_steps: int = 50,
    base_seed: int = 100,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """Run 10-world-seed closed-loop evaluations under mvp-0.11 dynamics.

    Unlike the legacy closed-loop (identical world layout every episode),
    each episode seed yields a distinct seeded entity layout here.
    """
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)
    cl_path = res_path / "closed_loop_comparison.json"

    stamp = metrics_provenance_stamp(
        [],
        model_digests={
            key: model_effective_digest(mod, extra=model_config_fingerprint(mod))
            for key, mod in models.items()
        },
        episodes=episodes,
        max_steps=max_steps,
        base_seed=base_seed,
        world_dynamics=WORLD_DYNAMICS,
    )
    if not force_recompute:
        cached = load_stamped_result(cl_path, stamp)
        if cached is not None:
            print("Loading existing mvp-0.11 closed-loop comparison from disk (stamp verified)...")
            return cached
        if cl_path.exists():
            print("Stale cached mvp-0.11 closed-loop comparison; recomputing...")

    closed_eval = ClosedLoopEvaluator(
        episodes=episodes,
        max_steps_per_episode=max_steps,
        base_seed=base_seed,
        world_dynamics=WORLD_DYNAMICS,
    )
    cl_results: Dict[str, Any] = {}

    print("\nEvaluating Closed-Loop (mvp-0.11 dynamics): Childes-Heavy...")
    cl_results["childes"] = closed_eval.evaluate_controller(models["childes"], "Childes-Heavy-011", attach_memory_bank=True)

    print("Evaluating Closed-Loop (mvp-0.11 dynamics): Baseline...")
    cl_results["baseline"] = closed_eval.evaluate_controller(models["baseline"], "Baseline-011", attach_memory_bank=True)

    print("Evaluating Closed-Loop (mvp-0.11 dynamics): SimpleMLP...")
    cl_results["simple_mlp"] = closed_eval.evaluate_controller(models["simple_mlp"], "SimpleMLP-011", attach_memory_bank=True)

    print("Evaluating Closed-Loop (mvp-0.11 dynamics): Teacher Reference...")
    teacher = InformationLimitedTeacherBrain()
    cl_results["teacher"] = closed_eval.evaluate_controller(teacher, "Teacher_Reference", attach_memory_bank=True)

    save_stamped_result(cl_path, cl_results, stamp)
    return cl_results


def evaluate_mvp011_caretaker_language(
    childes_brain: MochiCausalBrain,
    results_dir: str | Path = RESULTS_DIR,
) -> Dict[str, Any]:
    """Re-measure caretaker and language-causality metrics and check MVP-0.10 thresholds.

    The MVP-0.11 bridge continues from the MVP-0.10 checkpoint; a dynamics
    milestone must not silently regress its supervised capabilities.

    State contract: the regression is a CHECKPOINT-ONLY skill-retention
    measurement. The brain is evaluated with an empty episodic memory bank AND
    an empty rolling dialogue context, regardless of what the caller attached
    or said before (e.g. the acceptance-trace bank, or a live caretaker
    dialogue); both are restored in ``finally``, including a caller whose
    bank was originally ``None``. Without this contract the measured deltas
    depend on unrecorded leftover experimental state (a retained dialogue
    frame shifts the pointing delta to 0.4819 and the touch WAIT rate to 5%);
    with it, the measurement is order-independent and reproducible from the
    checkpoint alone.
    """
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)

    prior_bank = getattr(childes_brain, "memory_bank", None)
    prior_context_tokens = list(childes_brain.context.token_ids)
    childes_brain.attach_memory_bank(EngramMemoryBank(capacity=20))
    childes_brain.context.clear()
    try:
        print(
            "\n--- Evaluating Caretaker & Language Metrics "
            "(mvp-0.11 bridge, cold empty-bank and empty-dialogue state) ---"
        )
        c_metrics = evaluate_caretaker_metrics(childes_brain, num_trials=40, seed=777)
        l_metrics = evaluate_language_causality(childes_brain, num_trials=40, seed=777)
    finally:
        childes_brain.context.token_ids[:] = prior_context_tokens
        childes_brain.attach_memory_bank(prior_bank)

    metrics = {
        **c_metrics,
        **l_metrics,
        "ancestor_hash": childes_brain.get_ancestor_hash(),
        "bridge_parameters": childes_brain.trainable_parameter_count(),
        "verb_list": [v.value for v in childes_brain.verb_list],
        "evaluation_state": {
            "memory_bank": "empty_cold_start",
            "dialogue_context": "cleared_during_evaluation",
            "caller_state_restored": "memory_bank_and_dialogue_context_including_absent_bank",
            "note": "checkpoint-only retention; independent of preceding experiments",
        },
    }

    failures = []
    if l_metrics["mean_delta_p_red"] <= 0.05:
        failures.append("language failed to shift red target probability")
    if l_metrics["mean_delta_p_green"] <= 0.05:
        failures.append("language failed to shift green target probability")
    if l_metrics["overall_language_causal_rate"] < 0.70:
        failures.append("language causal rate below 0.70")
    if c_metrics["pointing_responsiveness_rate"] < 0.75:
        failures.append("pointing responsiveness below 0.75")
    metrics["regression_thresholds_passed"] = not failures
    metrics["regression_failures"] = failures

    out_path = res_path / "caretaker_language_metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"    Mean Pointing Target Delta: +{c_metrics['mean_pointing_prob_delta']:.4f}")
    print(f"    Pointing Responsiveness: {c_metrics['pointing_responsiveness_rate'] * 100:.1f}%")
    print(f"    Touch Soothe Rate: {c_metrics['touch_soothe_rate'] * 100:.1f}%")
    print(f"    Mean ΔP(target=red | 'red'): +{l_metrics['mean_delta_p_red']:.4f}")
    print(f"    Mean ΔP(target=green | 'green'): +{l_metrics['mean_delta_p_green']:.4f}")
    print(f"    Language Causal Rate: {l_metrics['overall_language_causal_rate'] * 100:.1f}%")
    print(f"    Regression thresholds passed: {metrics['regression_thresholds_passed']}")

    return metrics


def run_complete_mvp011_pipeline(
    results_dir: str | Path = RESULTS_DIR,
    epochs: int = 5,
    force_retrain: bool = False,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """Execute the end-to-end MVP-0.11 pipeline."""
    print("================================================================================")
    print("STARTING MVP-0.11 PIPELINE: ENVIRONMENT DYNAMICS")
    print(f"  world dynamics profile: {WORLD_DYNAMICS}")
    print("================================================================================")

    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)

    # 1. Dataset Generation
    train_samples, val_samples, suite = prepare_mvp011_datasets()

    # 2. Model Training
    models, training_meta = train_mvp011_models(train_samples, val_samples, epochs=epochs, force_retrain=force_retrain)

    # 3. Offline Holdout Evaluations (dynamics-agnostic splits)
    holdout_reports = evaluate_offline_holdouts(
        models, suite, results_dir=res_path, force_recompute=force_recompute
    )

    # 4. Closed-Loop Evaluations under mvp-0.11 dynamics (10 seeds)
    cl_results = evaluate_mvp011_closed_loop(models, results_dir=res_path, force_recompute=force_recompute)

    # 5. Cold-Start Acceptance Gate Trace under mvp-0.11 dynamics
    acceptance_report = run_canonical_acceptance_trace(
        models["childes"], results_dir=res_path, seed=42, dynamics=WORLD_DYNAMICS
    )

    # 6. Caretaker/Language regression metrics
    cl_metrics = evaluate_mvp011_caretaker_language(models["childes"], results_dir=res_path)

    summary = {
        "milestone": "mvp-0.11",
        "world_dynamics": WORLD_DYNAMICS,
        "gate_passed": acceptance_report["gate_passed"],
        "criteria": acceptance_report["criteria"],
        "caretaker_language_regression_passed": cl_metrics["regression_thresholds_passed"],
        "training": training_meta,
        "models": {
            "childes": "childes_mvp011_bridge.pt",
            "baseline": "baseline_mvp011_bridge.pt",
            "simple_mlp": "simple_mlp_mvp011.pt",
        },
    }
    with open(res_path / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================================================================================")
    print("MVP-0.11 PIPELINE COMPLETE")
    print(f"Gate Decision: {'PASSED' if acceptance_report['gate_passed'] else 'FAILED'}")
    print(f"Caretaker/Language Regression: {'PASSED' if cl_metrics['regression_thresholds_passed'] else 'FAILED'}")
    print("================================================================================")

    return {
        "holdout_reports": holdout_reports,
        "closed_loop_results": cl_results,
        "acceptance_report": acceptance_report,
        "caretaker_language_metrics": cl_metrics,
        "summary": summary,
    }


if __name__ == "__main__":
    run_complete_mvp011_pipeline()
