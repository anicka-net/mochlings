"""Tests for the MVP-0.11 pipeline wiring (no training runs here).

Covers the integrity guard on the base checkpoint, the dynamics binding in
evaluation stamps, and the rerun script's 011 mode registration.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest

from mochi.checkpoints import CHECKPOINT_CATALOG
from mochi.experiments import mvp011_pipeline
from mochi.experiments.mvp011_pipeline import (
    BASE_CHILDES_CHECKPOINT,
    RESULTS_DIR,
    WORLD_DYNAMICS,
    _verify_base_checkpoint,
)


def test_pipeline_targets_mvp_011_dynamics():
    assert WORLD_DYNAMICS == "mvp-0.11"
    assert RESULTS_DIR == Path("research/results/mvp-0.11")


def test_base_checkpoint_verification_accepts_catalogued_file():
    digest = _verify_base_checkpoint(BASE_CHILDES_CHECKPOINT)
    assert digest == CHECKPOINT_CATALOG["mvp-0.10"].expected_sha256


def test_base_checkpoint_verification_rejects_substituted_file(tmp_path):
    fake = tmp_path / "childes_mvp010_bridge.pt"
    fake.write_bytes(b"substituted-bytes")
    with pytest.raises(ValueError, match="does not match the catalogued mvp-0.10 digest"):
        _verify_base_checkpoint(fake)


def test_cached_pipeline_loads_all_three_saved_artifacts():
    """The cached (no-retrain) path must load the artifacts the pipeline saved.

    Regression for the review finding that the full pipeline failed on its
    own baseline artifact (no pinned ancestor revision -> strict loader
    refusal). Executed against the real saved checkpoints.
    """
    from mochi.experiments.mvp011_pipeline import train_mvp011_models

    if not BASE_CHILDES_CHECKPOINT.exists():
        pytest.skip("local canonical checkpoints not present")

    models, meta = train_mvp011_models([], [], epochs=0, force_retrain=False)
    assert sorted(models) == ["baseline", "childes", "simple_mlp"]
    assert meta["childes"]["training_run"] == "cached_artifact"
    assert meta["childes"]["base_checkpoint_sha256"] == CHECKPOINT_CATALOG["mvp-0.10"].expected_sha256


def test_closed_loop_stamp_binds_world_dynamics():
    """The stamp must distinguish legacy and mvp-0.11 closed-loop results."""
    source = inspect.getsource(mvp011_pipeline.evaluate_mvp011_closed_loop)
    assert "world_dynamics=WORLD_DYNAMICS" in source


def test_acceptance_trace_records_dynamics():
    from mochi.experiments.mvp07b_pipeline import run_canonical_acceptance_trace

    signature = inspect.signature(run_canonical_acceptance_trace)
    assert signature.parameters["dynamics"].default == "legacy"


def test_rollout_collector_accepts_dynamics_profile():
    from mochi.grounding.rollout import RolloutCollector

    collector = RolloutCollector(base_seed=500, world_dynamics="mvp-0.11")
    assert collector.world_dynamics == "mvp-0.11"


def test_rerun_script_registers_011_mode():
    spec = importlib.util.find_spec("scripts.rerun_evaluations")
    assert spec is not None
    # The script is not a package module; verify by source instead.
    source = Path("scripts/rerun_evaluations.py").read_text(encoding="utf-8")
    assert 'only == "011"' in source
    assert "def rerun_011" in source


class _StubBrain:
    """Minimal stand-in exposing the state surface the caretaker contract uses."""

    def __init__(self):
        self.memory_bank = ["fake-engram"] * 4
        self.attached = []

    def attach_memory_bank(self, bank):
        self.attached.append(bank)
        self.memory_bank = bank

    def get_ancestor_hash(self):
        return "stub-hash"

    def trainable_parameter_count(self):
        return 0

    verb_list = []


def test_caretaker_regression_uses_cold_empty_bank_and_restores_caller_state(monkeypatch, tmp_path):
    """The caretaker regression must be a checkpoint-only (cold) measurement.

    Regression for the review finding that the metrics depended on the
    episodic bank left attached by a preceding experiment (post-acceptance
    warm bank measured +0.5285 / 82.5% instead of the cold +0.9502 / 100%).
    The contract: an empty bank is attached for the evaluation and the
    caller's bank is restored afterwards, regardless of evaluator failures.
    """
    from mochi.experiments import mvp011_pipeline as pipe

    captured = {}

    def fake_caretaker(brain, num_trials, seed):
        captured["bank_len_during_eval"] = len(brain.memory_bank)
        return {
            "mean_pointing_prob_delta": 0.5,
            "pointing_responsiveness_rate": 0.5,
            "touch_soothe_rate": 0.5,
        }

    def fake_language(brain, num_trials, seed):
        captured["bank_len_during_language"] = len(brain.memory_bank)
        return {
            "mean_delta_p_red": 0.5,
            "mean_delta_p_green": 0.5,
            "overall_language_causal_rate": 0.5,
        }

    monkeypatch.setattr(pipe, "evaluate_caretaker_metrics", fake_caretaker)
    monkeypatch.setattr(pipe, "evaluate_language_causality", fake_language)

    brain = _StubBrain()
    caller_bank = brain.memory_bank
    metrics = pipe.evaluate_mvp011_caretaker_language(brain, results_dir=tmp_path)

    assert captured["bank_len_during_eval"] == 0
    assert captured["bank_len_during_language"] == 0
    assert brain.memory_bank is caller_bank
    assert metrics["evaluation_state"]["memory_bank"] == "empty_cold_start"
    assert metrics["evaluation_state"]["caller_bank_restored"] is True


def test_caretaker_regression_restores_state_on_evaluator_failure(monkeypatch, tmp_path):
    from mochi.experiments import mvp011_pipeline as pipe

    def boom(brain, num_trials, seed):
        raise RuntimeError("evaluator exploded")

    monkeypatch.setattr(pipe, "evaluate_caretaker_metrics", boom)

    brain = _StubBrain()
    caller_bank = brain.memory_bank
    with pytest.raises(RuntimeError, match="evaluator exploded"):
        pipe.evaluate_mvp011_caretaker_language(brain, results_dir=tmp_path)
    assert brain.memory_bank is caller_bank


def _load_rerun_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "rerun_evaluations_under_test", Path("scripts/rerun_evaluations.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rerun_summary_sync_flips_pass_to_fail(tmp_path):
    """A failed re-measurement must not leave a stale successful summary behind.

    Regression for the review finding that rerun_011 rewrote the detailed
    acceptance and caretaker reports but never refreshed pipeline_summary.json.
    """
    import json

    module = _load_rerun_module()
    summary_path = tmp_path / "pipeline_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "milestone": "mvp-0.11",
                "gate_passed": True,
                "criteria": {"samples_unknown_object": True},
                "caretaker_language_regression_passed": True,
                "training": {"childes": {"base_checkpoint_sha256": "abc"}},
            }
        )
    )

    failed_acceptance = {"gate_passed": False, "criteria": {"samples_unknown_object": False}}
    failed_caretaker = {"regression_thresholds_passed": False}

    assert module.sync_011_summary(tmp_path, failed_acceptance, failed_caretaker) is True

    summary = json.loads(summary_path.read_text())
    assert summary["gate_passed"] is False
    assert summary["criteria"] == {"samples_unknown_object": False}
    assert summary["caretaker_language_regression_passed"] is False
    # Historical fields are preserved and the refresh is recorded.
    assert summary["training"] == {"childes": {"base_checkpoint_sha256": "abc"}}
    assert summary["remeasured"]["source"] == "rerun_evaluations RERUN_ONLY=011"

    # Missing summary file: sync reports nothing to refresh, no crash.
    assert module.sync_011_summary(tmp_path / "empty", failed_acceptance, failed_caretaker) is False
