"""Regression tests for the F1 Science telemetry panel layout (scrollable, viewport-bounded).

The reported defect: `DebugOverlay/VBox` held the telemetry directly and `ActionProbsText` had
`fit_content = true`, so extended language telemetry grew the panel past its offsets and off the
screen. The fix wraps the content in a vertical `ScrollContainer` and clamps the panel rect to the
viewport. These tests guard the static contract and run the headless Godot validator, which
exercises overflow, viewport bounds at several sizes, wheel ownership, long names and repeated
updates while scrolled.
"""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
OVERLAY_SCRIPT = REPO_ROOT / "terrarium" / "scripts" / "debug_overlay.gd"
VALIDATOR_SCRIPT = REPO_ROOT / "terrarium" / "scripts" / "science_panel_tests.gd"
SCENE_FILE = REPO_ROOT / "terrarium" / "scenes" / "main.tscn"


def _overlay_block() -> str:
    scene = SCENE_FILE.read_text(encoding="utf-8")
    start = scene.index('[node name="DebugOverlay"')
    end = scene.index('[node name="MemoryViewer"')
    return scene[start:end]


def test_science_panel_content_scrolls_vertically():
    """The telemetry must live under a ScrollContainer, exactly like the F2 memory viewer."""
    block = _overlay_block()
    assert '[node name="Scroll" type="ScrollContainer" parent="DebugOverlay"]' in block
    assert '[node name="VBox" type="VBoxContainer" parent="DebugOverlay/Scroll"]' in block
    # Every telemetry row moved with it; a leftover direct child would overflow again.
    parents = [line for line in block.splitlines() if line.startswith('[node name=')]
    for line in parents:
        if 'parent="DebugOverlay"' in line:
            assert 'name="Scroll"' in line, f"stray direct child of DebugOverlay: {line}"
        elif 'parent="DebugOverlay/Scroll' in line:
            assert 'name="Scroll"' not in line, f"unexpected second scroll container: {line}"


def test_science_panel_never_scrolls_sideways():
    """Long lines must wrap inside the panel instead of sliding horizontally off the edge."""
    block = _overlay_block()
    assert "horizontal_scroll_mode = 0" in block  # ScrollContainer.SCROLL_MODE_DISABLED
    overlay = OVERLAY_SCRIPT.read_text(encoding="utf-8")
    assert "SCROLL_MODE_DISABLED" in overlay
    # Labels carrying actor and model names must wrap rather than push the panel wider.
    for label in ("HeaderLabel", "ModelInfoLabel", "LatencyLabel", "WorkingStateLabel",
                  "EpistemicLabel"):
        marker = f'[node name="{label}" type="Label" parent="DebugOverlay/Scroll/VBox"]'
        section = block[block.index(marker):]
        assert "autowrap_mode = 3" in section.split("[node name=", 1)[1], f"{label} does not wrap"


def test_science_panel_is_bounded_to_the_viewport():
    """The panel rect is clamped to the viewport, so a resize cannot push it off the screen."""
    overlay = OVERLAY_SCRIPT.read_text(encoding="utf-8")
    assert "func _apply_viewport_layout(" in overlay
    assert "get_viewport().size_changed.connect(_apply_viewport_layout)" in overlay, (
        "the clamp must run again after the window is resized"
    )
    assert "PANEL_MAX_WIDTH" in overlay and "PANEL_MAX_HEIGHT" in overlay


def test_science_panel_keeps_its_designed_frame():
    """The fix must not redesign the panel: same anchors, offsets and CRT styling."""
    block = _overlay_block()
    assert "anchor_left = 1.0" in block and "anchor_right = 1.0" in block
    assert "offset_left = -380.0" in block
    assert "offset_top = 36.0" in block
    assert "offset_right = -16.0" in block
    assert "offset_bottom = 440.0" in block
    overlay = OVERLAY_SCRIPT.read_text(encoding="utf-8")
    assert "Color(\"#2A9D8F\")" in overlay, "phosphor border colour was changed"
    assert "border_width_left = 2" in overlay


def test_science_panel_does_not_touch_telemetry_semantics():
    """The change is layout only: no privileged field, no command channel, no new input."""
    overlay = OVERLAY_SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("is_edible", "nutrition", "EntityType", "send_command", "player_seq"):
        assert forbidden not in overlay, f"forbidden substring in overlay: {forbidden}"
    # The WAIT-streak note documents a neural input; it must keep saying so.
    assert "NEURAL INPUT" in overlay


def test_science_panel_headless_validator(tmp_path):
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
         "res://scripts/science_panel_tests.gd"],
        env=env, capture_output=True, text=True, timeout=180)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "[FAIL]" not in output, output
    assert "[ALL PASS] SCIENCE PANEL VALIDATOR" in output, output
