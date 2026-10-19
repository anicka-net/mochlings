"""Exercise speech sequencing and connection state against the styled Godot UI."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_conversation_feedback_validator(tmp_path):
    godot = shutil.which("godot")
    if not godot:
        pytest.skip("godot executable not found on PATH")
    root = Path(__file__).resolve().parents[2]
    project = tmp_path / "terrarium"
    shutil.copytree(root / "terrarium", project,
                    ignore=shutil.ignore_patterns(".godot", "saves"))
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "data"),
               XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    result = subprocess.run(
        [godot, "--headless", "--path", str(project), "-s",
         "res://scripts/conversation_feedback_validator.gd"],
        env=env, capture_output=True, text=True, timeout=30)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "All Conversation Feedback Validator Tests Passed" in output, output
    assert "ERROR:" not in output, output
