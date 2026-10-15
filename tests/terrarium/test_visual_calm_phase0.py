import shutil
import subprocess
from pathlib import Path
import pytest


def test_mochling_view_static_calm_checks():
    """Verify terrarium/scripts/mochling_view.gd has no deprecated affect or ambient wobble code."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    mochling_view_path = repo_root / "terrarium/scripts/mochling_view.gd"
    content = mochling_view_path.read_text(encoding="utf-8")

    forbidden_substrings = [
        "zZz",
        "#48CAE4",
        "_sparkle_particles",
        "_draw_sparkle_node",
        "blush",
        "waddle_hop",
        "hop_amp",
        "SPRING_K",
        "_squash_vel",
        "glint_bob",
        "slow_t",
        "cat mouth",
        "randf_range(3.2",
        '"sleep"',
        'touch_contact_glow", glow_val',
    ]

    for item in forbidden_substrings:
        assert item not in content, f"Forbidden substring '{item}' found in mochling_view.gd"


def test_terrarium_view_static_calm_checks():
    """Verify terrarium/scripts/terrarium_view.gd has no ambient dust, lamp glows, bob, or entity-id rendering."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    tv_path = repo_root / "terrarium/scripts/terrarium_view.gd"
    content = tv_path.read_text(encoding="utf-8")

    forbidden_substrings = [
        "_dust_motes",
        "_draw_radial_lamp_glow",
        "_draw_wandering_mote",
        "bob_pos",
        "Arched Skylight",
    ]

    for item in forbidden_substrings:
        assert item not in content, f"Forbidden substring '{item}' found in terrarium_view.gd"

    # Slice the function text from 'func _draw_entity' to the next '\nfunc '
    assert "func _draw_entity" in content
    start = content.index("func _draw_entity")
    next_func = content.find("\nfunc ", start + 1)
    if next_func == -1:
        draw_entity_text = content[start:]
    else:
        draw_entity_text = content[start:next_func]

    assert 'eid == "wandering_mote"' not in draw_entity_text, (
        'Forbidden \'eid == "wandering_mote"\' found inside _draw_entity in terrarium_view.gd'
    )

    forbidden_keys = ['"kind"', '"is_edible"', '"nutrition"', '"name"']
    for key in forbidden_keys:
        assert key not in draw_entity_text, (
            f"Forbidden dictionary key {key} found in _draw_entity in terrarium_view.gd"
        )


def test_presentation_unit_tests_headless(tmp_path):
    """Run presentation_unit_tests.gd in headless Godot on an isolated copy of terrarium."""
    godot_bin = shutil.which("godot")
    if not godot_bin:
        pytest.skip("godot executable not found on PATH")

    repo_root = Path(__file__).resolve().parent.parent.parent
    src_terrarium = repo_root / "terrarium"
    dst_terrarium = tmp_path / "terrarium"

    def ignore_patterns(dir_path, names):
        ignored = set()
        if ".godot" in names:
            ignored.add(".godot")
        if "saves" in names:
            ignored.add("saves")
        return ignored

    shutil.copytree(src_terrarium, dst_terrarium, ignore=ignore_patterns)

    cmd = [
        godot_bin,
        "--headless",
        "--path",
        str(dst_terrarium),
        "-s",
        "res://scripts/presentation_unit_tests.gd",
    ]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=60,
    )

    combined_output = f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.returncode == 0, f"Godot exited with returncode {proc.returncode}.\n{combined_output}"
    assert "[FAIL]" not in proc.stdout, f"Failure reported in Godot unit tests.\n{combined_output}"
    assert "[ALL PASS]" in proc.stdout, f"Expected [ALL PASS] banner missing in output.\n{combined_output}"
