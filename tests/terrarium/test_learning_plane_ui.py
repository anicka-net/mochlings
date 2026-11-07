"""Tests for the F3 learning plane panel (MVP-0.14 slice 2)."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PANEL_SCRIPT = REPO_ROOT / "terrarium" / "scripts" / "learning_plane_panel.gd"
VALIDATOR_SCRIPT = REPO_ROOT / "terrarium" / "scripts" / "learning_plane_panel_tests.gd"
SCENE_FILE = REPO_ROOT / "terrarium" / "scenes" / "main.tscn"
MAIN_GD = REPO_ROOT / "terrarium" / "scripts" / "main.gd"
UI_GD = REPO_ROOT / "terrarium" / "scripts" / "ui_controller.gd"

# The panel is presentation-only: it must not name privileged simulator
# semantics, command channels, or sequence plumbing.
FORBIDDEN_SUBSTRINGS = (
    "is_edible",
    "nutrition",
    "EntityType",
    "send_command",
    "command_requested",
    "player_seq",
    "valid_verb_mask",
)


def test_learning_plane_panel_static_contracts():
    """The panel keeps the read-only, no-privileged-labels contract."""
    text = PANEL_SCRIPT.read_text(encoding="utf-8")
    for forbidden in FORBIDDEN_SUBSTRINGS:
        assert forbidden not in text, f"forbidden substring in panel: {forbidden}"
    assert "learning_plane" in text, "panel must consume the learning_plane view"
    assert "KEY_F3" in text, "panel must be gated behind F3"


def test_learning_plane_panel_scene_wiring():
    """Scene and orchestrator wire the panel as a hidden F3 overlay."""
    scene = SCENE_FILE.read_text(encoding="utf-8")
    assert "[node name=\"LearningPlanePanel\"" in scene
    assert "[node name=\"BtnLearning\"" in scene
    assert "Learning (F3)" in scene
    assert "path=\"res://scripts/learning_plane_panel.gd\"" in scene
    panel_block = scene[scene.find("[node name=\"LearningPlanePanel\""):]
    assert "visible = false" in panel_block[:400], "panel must start hidden"
    assert "script = ExtResource(\"8_lp\")" in panel_block[:400]

    main_gd = MAIN_GD.read_text(encoding="utf-8")
    assert "update_learning_plane" in main_gd
    assert "toggle_learning_requested" in main_gd

    ui_gd = UI_GD.read_text(encoding="utf-8")
    assert "toggle_learning_requested" in ui_gd
    assert "BtnLearning" in ui_gd


def test_learning_plane_panel_headless_validator(tmp_path):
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
         "res://scripts/learning_plane_panel_tests.gd"],
        env=env, capture_output=True, text=True, timeout=60)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "[FAIL]" not in output, output
    assert "[ALL PASS]" in output, output


def test_science_panel_headless_validator(tmp_path):
    """The F1 Science overlay's layout/scroll validator (this module is the Godot-job home for
    the UI validators, alongside the care-card, creature-selector and population-selector ones)."""
    godot = shutil.which("godot")
    if not godot:
        pytest.skip("godot executable not found on PATH")
    validator = REPO_ROOT / "terrarium" / "scripts" / "science_panel_tests.gd"
    assert validator.exists()
    project = tmp_path / "terrarium"
    shutil.copytree(REPO_ROOT / "terrarium", project,
                    ignore=shutil.ignore_patterns(".godot", "saves"))
    env = dict(os.environ,
               XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    result = subprocess.run(
        [godot, "--headless", "--path", str(project), "-s",
         "res://scripts/science_panel_tests.gd"],
        env=env, capture_output=True, text=True, timeout=180)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "[FAIL]" not in output, output
    assert "[ALL PASS] SCIENCE PANEL VALIDATOR" in output, output


def test_creature_selector_headless(tmp_path):
    godot = shutil.which("godot")
    if godot is None:
        pytest.skip("godot executable not found on PATH")
    source = Path(__file__).resolve().parents[2] / "terrarium"
    project = tmp_path / "terrarium"
    shutil.copytree(source, project, ignore=shutil.ignore_patterns(".godot", "saves"))
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    result = subprocess.run(
        [godot, "--headless", "--path", str(project), "-s",
         "res://scripts/creature_selector_tests.gd"],
        env=env, capture_output=True, text=True, timeout=30)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "[ALL PASS]" in output and "[FAIL]" not in output, output
    assert "SCRIPT ERROR" not in output, output



def test_population_selector_validator_headless(tmp_path):
    """Multi-Mochling population rendering, selection wiring, and isolation."""
    godot = shutil.which("godot")
    if godot is None:
        pytest.skip("godot executable not found on PATH")
    source = Path(__file__).resolve().parents[2] / "terrarium"
    project = tmp_path / "terrarium"
    shutil.copytree(source, project, ignore=shutil.ignore_patterns(".godot", "saves"))
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    result = subprocess.run(
        [godot, "--headless", "--path", str(project), "-s",
         "res://scripts/population_selector_validator.gd"],
        env=env, capture_output=True, text=True, timeout=45)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "[ALL PASS]" in output and "[FAIL]" not in output, output
    assert "SCRIPT ERROR" not in output, output


def test_care_card_headless_validator(tmp_path):
    """The headless care card validator passes under godot --headless."""
    godot = shutil.which("godot")
    if not godot:
        pytest.skip("godot executable not found on PATH")
    validator = REPO_ROOT / "terrarium" / "scripts" / "care_card_tests.gd"
    assert validator.exists()
    project = tmp_path / "terrarium"
    shutil.copytree(REPO_ROOT / "terrarium", project,
                    ignore=shutil.ignore_patterns(".godot", "saves"))
    env = dict(os.environ,
               XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    result = subprocess.run(
        [godot, "--headless", "--path", str(project), "-s",
         "res://scripts/care_card_tests.gd"],
        env=env, capture_output=True, text=True, timeout=60)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "[FAIL]" not in output, output
    assert "[ALL PASS] CARE CARD VALIDATOR" in output, output


def test_family_ui_headless_validator(tmp_path):
    """The headless family UI and lineage validator passes under godot --headless."""
    godot = shutil.which("godot")
    if not godot:
        pytest.skip("godot executable not found on PATH")
    validator = REPO_ROOT / "terrarium" / "scripts" / "family_ui_tests.gd"
    assert validator.exists()
    project = tmp_path / "terrarium"
    shutil.copytree(REPO_ROOT / "terrarium", project,
                    ignore=shutil.ignore_patterns(".godot", "saves"))
    env = dict(os.environ,
               XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    result = subprocess.run(
        [godot, "--headless", "--path", str(project), "-s",
         "res://scripts/family_ui_tests.gd"],
        env=env, capture_output=True, text=True, timeout=60)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "SCRIPT ERROR" not in output, output
    assert "[FAIL]" not in output, output
    assert "[ALL PASS] FAMILY UI VALIDATOR" in output, output


def test_hand_feed_control_headless_validator(tmp_path):
    """The headless hand-feed caretaker affordance validator passes under godot --headless."""
    godot = shutil.which("godot")
    if not godot:
        pytest.skip("godot executable not found on PATH")
    validator = REPO_ROOT / "terrarium" / "scripts" / "hand_feed_tests.gd"
    assert validator.exists()
    project = tmp_path / "terrarium"
    shutil.copytree(REPO_ROOT / "terrarium", project,
                    ignore=shutil.ignore_patterns(".godot", "saves"))
    env = dict(os.environ,
               XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    result = subprocess.run(
        [godot, "--headless", "--path", str(project), "-s",
         "res://scripts/hand_feed_tests.gd"],
        env=env, capture_output=True, text=True, timeout=60)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "SCRIPT ERROR" not in output, output
    assert "[FAIL]" not in output, output
    assert "[ALL PASS] HAND-FEED CONTROL VALIDATOR" in output, output


def test_rest_execution_separation_headless_validator(tmp_path):
    """The headless rest and execution separation validator passes under godot --headless."""
    godot = shutil.which("godot")
    if not godot:
        pytest.skip("godot executable not found on PATH")
    validator = REPO_ROOT / "terrarium" / "scripts" / "rest_execution_tests.gd"
    assert validator.exists()
    project = tmp_path / "terrarium"
    shutil.copytree(REPO_ROOT / "terrarium", project,
                    ignore=shutil.ignore_patterns(".godot", "saves"))
    env = dict(os.environ,
               XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    result = subprocess.run(
        [godot, "--headless", "--path", str(project), "-s",
         "res://scripts/rest_execution_tests.gd"],
        env=env, capture_output=True, text=True, timeout=60)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "SCRIPT ERROR" not in output, output
    assert "[FAIL]" not in output, output
    assert "[ALL PASS] REST & EXECUTION SEPARATION VALIDATOR" in output, output


def test_collection_ui_headless(tmp_path):
    godot = shutil.which('godot')
    if not godot:
        pytest.skip('godot executable not found on PATH')
    project = tmp_path / 'terrarium'
    shutil.copytree(REPO_ROOT / 'terrarium', project, ignore=shutil.ignore_patterns('.godot', 'saves'))
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / 'data'),
               XDG_CONFIG_HOME=str(tmp_path / 'config'), XDG_CACHE_HOME=str(tmp_path / 'cache'))
    result = subprocess.run([godot, '--headless', '--path', str(project), '-s',
                             'res://scripts/collection_tests.gd'],
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '[ALL PASS] COLLECTION VALIDATOR' in result.stdout
    assert 'SCRIPT ERROR' not in result.stdout + result.stderr


def test_pairing_visuals_and_free_camera_headless_validator(tmp_path):
    """The headless pairing visuals and free camera validator passes under godot --headless."""
    godot = shutil.which("godot")
    if not godot:
        pytest.skip("godot executable not found on PATH")
    validator = REPO_ROOT / "terrarium" / "scripts" / "family_camera_tests.gd"
    assert validator.exists()
    project = tmp_path / "terrarium"
    shutil.copytree(REPO_ROOT / "terrarium", project,
                    ignore=shutil.ignore_patterns(".godot", "saves"))
    env = dict(os.environ,
               XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    result = subprocess.run(
        [godot, "--headless", "--path", str(project), "-s",
         "res://scripts/family_camera_tests.gd"],
        env=env, capture_output=True, text=True, timeout=60)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "SCRIPT ERROR" not in output, output
    assert "[FAIL]" not in output, output
    assert "[ALL PASS] PAIRING VISUALS & FREE CAMERA VALIDATOR" in output, output


EXHAUSTION_VALIDATOR = REPO_ROOT / "terrarium" / "scripts" / "exhaustion_presentation_tests.gd"


def test_exhaustion_presentation_static_contracts():
    """Exhaustion presentation names the body gate, not a controller guess."""
    card = (REPO_ROOT / "terrarium" / "scripts" / "care_card.gd").read_text(encoding="utf-8")
    assert "is_exhausted" in card and "exhausted_ticks" in card
    assert "nonlethal exhaustion" in card, "cozy-v2 must be identified in the care pace label"
    # The panel never invents the reason: the warning text comes from the view.
    assert 'row.get("warning"' in card
    feed = (REPO_ROOT / "terrarium" / "scripts" / "hand_feed_control.gd").read_text(encoding="utf-8")
    assert 'matched_row.get("hint"' in feed, "hand-feed must surface the backend rescue hint"


def test_exhaustion_presentation_headless_validator(tmp_path):
    """Distinct state labels (hungry/tired/sleeping/exhausted/recovering) render."""
    godot = shutil.which("godot")
    if not godot:
        pytest.skip("godot executable not found on PATH")
    assert EXHAUSTION_VALIDATOR.exists()
    project = tmp_path / "terrarium"
    shutil.copytree(REPO_ROOT / "terrarium", project,
                    ignore=shutil.ignore_patterns(".godot", "saves"))
    env = dict(os.environ,
               XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    result = subprocess.run(
        [godot, "--headless", "--path", str(project), "-s",
         "res://scripts/exhaustion_presentation_tests.gd"],
        env=env, capture_output=True, text=True, timeout=120)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "[FAIL]" not in output, output
    assert "[ALL PASS]" in output, output
