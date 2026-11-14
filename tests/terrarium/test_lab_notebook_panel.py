"""Tests for LabNotebookPanel styling, responsive layout, scrolling, and epistemic integrity."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PANEL_SCRIPT = REPO_ROOT / "terrarium" / "scripts" / "lab_notebook_panel.gd"
STYLE_HELPER = REPO_ROOT / "terrarium" / "scripts" / "inspector_panel_style.gd"
VALIDATOR_SCRIPT = REPO_ROOT / "terrarium" / "scripts" / "lab_notebook_panel_tests.gd"
MAIN_GD = REPO_ROOT / "terrarium" / "scripts" / "main.gd"

FORBIDDEN_SUBSTRINGS = (
    "is_edible",
    "nutrition",
    "EntityType",
)


def test_lab_notebook_static_contracts():
    """Notebook shares dark inspector styling, scrolling, clamping, and epistemic honesty."""
    panel = PANEL_SCRIPT.read_text(encoding="utf-8")
    style = STYLE_HELPER.read_text(encoding="utf-8")
    main_gd = MAIN_GD.read_text(encoding="utf-8")

    for forbidden in FORBIDDEN_SUBSTRINGS:
        assert forbidden not in panel, f"forbidden substring in notebook: {forbidden}"
        assert forbidden not in style, f"forbidden substring in inspector style helper: {forbidden}"

    assert "inspector_panel_style.gd" in panel
    assert "ScrollContainer" in panel
    assert "SCROLL_MODE_DISABLED" in panel
    assert "_apply_viewport_layout" in panel
    assert "receive_player_ack" in panel
    assert "receive_player_ack" in main_gd
    assert "Vector2(992, 430)" not in main_gd, "hardcoded notebook position must not remain in main.gd"


def test_lab_notebook_headless_validator(tmp_path):
    """The headless SceneTree validator passes under godot --headless."""
    godot = shutil.which("godot")
    if not godot:
        pytest.skip("godot executable not found on PATH")
    assert VALIDATOR_SCRIPT.exists()
    project = tmp_path / "terrarium"
    shutil.copytree(REPO_ROOT / "terrarium", project,
                    ignore=shutil.ignore_patterns(".godot", "saves"))
    env = dict(os.environ,
               XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    result = subprocess.run(
        [godot, "--headless", "--path", str(project), "-s",
         "res://scripts/lab_notebook_panel_tests.gd"],
        env=env, capture_output=True, text=True, timeout=60)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "SCRIPT ERROR" not in output, output
    assert "[FAIL]" not in output, output
    assert "0 failed" in output, output
