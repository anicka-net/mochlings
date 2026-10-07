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
