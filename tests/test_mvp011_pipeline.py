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


_SAVED_ARTIFACTS = (
    "childes_mvp011_bridge.pt",
    "baseline_mvp011_bridge.pt",
    "simple_mlp_mvp011.pt",
)


def test_cached_pipeline_loads_all_three_saved_artifacts(tmp_path):
    """The cached (no-retrain) path must load the artifacts the pipeline saved.

    Regression for the review finding that the full pipeline failed on its
    own baseline artifact (no pinned ancestor revision -> strict loader
    refusal). Executed against isolated copies of the real saved
    checkpoints: the test must never enter a fresh-training branch, so it
    can never create repository artifacts when it runs.
    """
    import shutil

    from mochi.experiments.mvp011_pipeline import train_mvp011_models

    missing = [name for name in _SAVED_ARTIFACTS if not (BASE_CHILDES_CHECKPOINT.parent / name).exists()]
    if not BASE_CHILDES_CHECKPOINT.exists() or missing:
        pytest.skip(
            "saved mvp-0.11 artifacts not present locally "
            f"(base missing: {not BASE_CHILDES_CHECKPOINT.exists()}, saved missing: {missing})"
        )

    for name in _SAVED_ARTIFACTS:
        shutil.copy2(BASE_CHILDES_CHECKPOINT.parent / name, tmp_path / name)
    files_before = {p.name for p in tmp_path.iterdir()}

    models, meta = train_mvp011_models(
        [], [], epochs=0, force_retrain=False, checkpoints_dir=tmp_path
    )
    assert sorted(models) == ["baseline", "childes", "simple_mlp"]
    assert meta["childes"]["training_run"] == "cached_artifact"
    assert meta["childes"]["base_checkpoint_sha256"] == CHECKPOINT_CATALOG["mvp-0.10"].expected_sha256
    # No fresh-training branch was entered: nothing new was written.
    assert {p.name for p in tmp_path.iterdir()} == files_before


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


class _StubContext:
    """Minimal stand-in for RollingInteractionContext."""

    def __init__(self, tokens=None):
        self.token_ids = list(tokens or [])

    def clear(self):
        self.token_ids.clear()


class _StubBrain:
    """Minimal stand-in exposing the state surface the caretaker contract uses."""

    def __init__(self, bank=("fake-engram",) * 4, tokens=(7, 8, 9)):
        self.memory_bank = list(bank) if bank is not None else None
        self.attached = []
        self.context = _StubContext(tokens)

    def attach_memory_bank(self, bank):
        self.attached.append(bank)
        self.memory_bank = bank

    def get_ancestor_hash(self):
        return "stub-hash"

    def trainable_parameter_count(self):
        return 0

    verb_list = []


def test_caretaker_regression_uses_cold_state_and_restores_caller_state(monkeypatch, tmp_path):
    """The caretaker regression must be a checkpoint-only (cold) measurement.

    Regression for the review findings that the metrics depended on the
    episodic bank left attached by a preceding experiment (post-acceptance
    warm bank measured +0.5285 / 82.5% instead of the cold +0.9502 / 100%)
    and on retained caller dialogue (which shifts the pointing delta to
    0.4819 and the touch WAIT rate to 5%). Contract: an empty bank AND an
    empty dialogue context are installed for the evaluation; the caller's
    bank and context tokens are restored afterwards, including a caller
    whose bank was originally None.
    """
    from mochi.experiments import mvp011_pipeline as pipe

    captured = {}

    def fake_caretaker(brain, num_trials, seed):
        captured["bank_len_during_eval"] = len(brain.memory_bank) if brain.memory_bank is not None else None
        captured["context_len_during_eval"] = len(brain.context.token_ids)
        return {
            "mean_pointing_prob_delta": 0.5,
            "pointing_responsiveness_rate": 0.5,
            "touch_soothe_rate": 0.5,
        }

    def fake_language(brain, num_trials, seed):
        captured["bank_len_during_language"] = len(brain.memory_bank) if brain.memory_bank is not None else None
        captured["context_len_during_language"] = len(brain.context.token_ids)
        return {
            "mean_delta_p_red": 0.5,
            "mean_delta_p_green": 0.5,
            "overall_language_causal_rate": 0.5,
        }

    monkeypatch.setattr(pipe, "evaluate_caretaker_metrics", fake_caretaker)
    monkeypatch.setattr(pipe, "evaluate_language_causality", fake_language)

    for bank in (["fake-engram"] * 4, None):
        brain = _StubBrain(bank=bank)
        caller_bank = brain.memory_bank
        caller_tokens = list(brain.context.token_ids)
        metrics = pipe.evaluate_mvp011_caretaker_language(brain, results_dir=tmp_path)

        assert captured["bank_len_during_eval"] == 0
        assert captured["bank_len_during_language"] == 0
        assert captured["context_len_during_eval"] == 0
        assert captured["context_len_during_language"] == 0
        # Caller state restored exactly, including an originally absent bank.
        assert brain.memory_bank is caller_bank
        assert brain.context.token_ids == caller_tokens
        assert metrics["evaluation_state"]["memory_bank"] == "empty_cold_start"
        assert metrics["evaluation_state"]["dialogue_context"] == "cleared_during_evaluation"
        assert "including_absent_bank" in metrics["evaluation_state"]["caller_state_restored"]


def test_caretaker_regression_restores_state_on_evaluator_failure(monkeypatch, tmp_path):
    from mochi.experiments import mvp011_pipeline as pipe

    def boom(brain, num_trials, seed):
        raise RuntimeError("evaluator exploded")

    monkeypatch.setattr(pipe, "evaluate_caretaker_metrics", boom)

    for bank in (["fake-engram"] * 4, None):
        brain = _StubBrain(bank=bank)
        caller_bank = brain.memory_bank
        caller_tokens = list(brain.context.token_ids)
        with pytest.raises(RuntimeError, match="evaluator exploded"):
            pipe.evaluate_mvp011_caretaker_language(brain, results_dir=tmp_path)
        assert brain.memory_bank is caller_bank
        assert brain.context.token_ids == caller_tokens


def test_caretaker_regression_is_dialogue_order_independent_real_brain(tmp_path):
    """Executed against the real checkpoint: retained caller dialogue must
    not change the cold caretaker numbers, and must be restored afterwards.

    Reproduces the re-review's dialogue condition: a brain holding the
    legitimate frame "Caretaker: red\\nMochi:" (via the real tokenizer) and
    no attached bank must measure the same cold metrics as an empty brain,
    with its dialogue and absent bank intact afterwards.
    """
    from mochi.brain.causal import MochiCausalBrain
    from mochi.experiments.mvp011_pipeline import evaluate_mvp011_caretaker_language

    ckpt = BASE_CHILDES_CHECKPOINT.parent / "childes_mvp011_bridge.pt"
    if not ckpt.exists():
        pytest.skip("saved mvp-0.11 childes artifact not present locally")

    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu")
    brain.load_bridge_checkpoint(ckpt)
    brain.attach_memory_bank(None)

    dialogue = "Caretaker: red\nMochi:"
    brain.context.append_text(dialogue, brain.tokenizer)
    tokens_with_dialogue = list(brain.context.token_ids)
    assert len(tokens_with_dialogue) > 0

    metrics = evaluate_mvp011_caretaker_language(brain, results_dir=tmp_path / "cold")

    # Cold, dialogue-independent numbers (the re-review measured 0.9502 /
    # 100% / 100% for the empty-context condition and 0.4819 / 100% / 5%
    # when caller dialogue was retained without this contract).
    assert metrics["mean_pointing_prob_delta"] == pytest.approx(0.9502, abs=1e-4)
    assert metrics["pointing_responsiveness_rate"] == pytest.approx(1.0)
    assert metrics["touch_soothe_rate"] == pytest.approx(1.0)
    assert metrics["regression_thresholds_passed"] is True
    # Caller state restored exactly: dialogue tokens intact, bank still absent.
    assert brain.context.token_ids == tokens_with_dialogue
    assert brain.memory_bank is None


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
