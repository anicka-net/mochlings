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


def test_player_view_ui_reduction():
    """Verify Task D3 player-view UI reduction invariants."""
    import re

    repo_root = Path(__file__).resolve().parent.parent.parent
    main_tscn_path = repo_root / "terrarium/scenes/main.tscn"
    main_tscn = main_tscn_path.read_text(encoding="utf-8")

    # 1. TopBar offset_bottom <= 28
    topbar_match = re.search(r'\[node name="TopBar"[^\]]*\].*?(?=\n\[|\Z)', main_tscn, re.DOTALL)
    assert topbar_match is not None, "TopBar node not found in main.tscn"
    offset_match = re.search(r"offset_bottom = ([0-9.]+)", topbar_match.group(0))
    assert offset_match is not None, "offset_bottom not found on TopBar in main.tscn"
    assert float(offset_match.group(1)) <= 28.0, f"TopBar offset_bottom {offset_match.group(1)} > 28"

    # 2. No node named "Title" under TopBar
    assert '[node name="Title"' not in main_tscn

    # 3. ConversationBar has "visible = false"
    convbar_match = re.search(r'\[node name="ConversationBar"[^\]]*\].*?(?=\n\[|\Z)', main_tscn, re.DOTALL)
    assert convbar_match is not None, "ConversationBar node not found in main.tscn"
    assert "visible = false" in convbar_match.group(0), "ConversationBar should have visible = false"

    # 4. None of these emoji appear anywhere in main.tscn:
    forbidden_emojis = ["🌸", "💾", "📂", "🔄", "🔬", "🧠", "❓", "💬", "⏸", "⏭", "▶"]
    for emoji in forbidden_emojis:
        assert emoji not in main_tscn, f"Forbidden emoji '{emoji}' found in main.tscn"

    # 5. terrarium_view.gd: no "Nutritious", "Playful Toy", "Sturdy Obstacle", "Nursery Shelf", "\"desc\"" substrings.
    tv_path = repo_root / "terrarium/scripts/terrarium_view.gd"
    tv_content = tv_path.read_text(encoding="utf-8")
    forbidden_tv = ["Nutritious", "Playful Toy", "Sturdy Obstacle", "Nursery Shelf", '"desc"']
    for sub in forbidden_tv:
        assert sub not in tv_content, f"Forbidden substring '{sub}' found in terrarium_view.gd"

    # 6. ui_controller.gd: no "⏸" or "▶".
    ui_path = repo_root / "terrarium/scripts/ui_controller.gd"
    ui_content = ui_path.read_text(encoding="utf-8")
    forbidden_ui = ["⏸", "▶"]
    for sub in forbidden_ui:
        assert sub not in ui_content, f"Forbidden emoji '{sub}' found in ui_controller.gd"


def test_d5_visual_calm_checks():
    """Verify Task D5 nest hollow, selection feedback, and caretaker cursor calm checks."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    tv_path = repo_root / "terrarium/scripts/terrarium_view.gd"
    content = tv_path.read_text(encoding="utf-8")

    assert "#F72585" not in content, "Forbidden '#F72585' found in terrarium_view.gd"
    assert "COLOR_NEST_RIM" not in content, "Forbidden 'COLOR_NEST_RIM' found in terrarium_view.gd"
    assert "func _draw_nest_hollow" in content, "_draw_nest_hollow function missing in terrarium_view.gd"

    # called from both habitat draw functions
    assert "func _draw_flat_habitat" in content
    flat_start = content.index("func _draw_flat_habitat")
    flat_next = content.find("\nfunc ", flat_start + 1)
    flat_text = content[flat_start:flat_next] if flat_next != -1 else content[flat_start:]
    assert "_draw_nest_hollow" in flat_text, "_draw_nest_hollow not called in _draw_flat_habitat"

    assert "func _draw_layered_habitat" in content
    layered_start = content.index("func _draw_layered_habitat")
    layered_next = content.find("\nfunc ", layered_start + 1)
    layered_text = content[layered_start:layered_next] if layered_next != -1 else content[layered_start:]
    assert "_draw_nest_hollow" in layered_text, "_draw_nest_hollow not called in _draw_layered_habitat"

    # inside the text of func _draw_nest_hollow (slice to next "\nfunc "): no "draw_circle" and no "draw_arc"
    nest_start = content.index("func _draw_nest_hollow")
    nest_next = content.find("\nfunc ", nest_start + 1)
    nest_text = content[nest_start:nest_next] if nest_next != -1 else content[nest_start:]
    assert "draw_circle" not in nest_text, "Forbidden 'draw_circle' found inside _draw_nest_hollow"
    assert "draw_arc" not in nest_text, "Forbidden 'draw_arc' found inside _draw_nest_hollow"

    # "_pointer_seen" present; inside func _draw_caretaker_cursor: no "glow"
    assert "_pointer_seen" in content, "_pointer_seen missing in terrarium_view.gd"

    assert "func _draw_caretaker_cursor" in content
    cursor_start = content.index("func _draw_caretaker_cursor")
    cursor_next = content.find("\nfunc ", cursor_start + 1)
    cursor_text = content[cursor_start:cursor_next] if cursor_next != -1 else content[cursor_start:]
    assert "glow" not in cursor_text, "Forbidden 'glow' found inside _draw_caretaker_cursor"


