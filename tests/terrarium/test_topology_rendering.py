"""Tests for layered habitat rendered from topology_data with painted textures (Task D7)."""

import re
from pathlib import Path


def test_terrarium_view_topology_rendering_static_checks():
    repo_root = Path(__file__).resolve().parent.parent.parent
    tv_path = repo_root / "terrarium" / "scripts" / "terrarium_view.gd"
    assert tv_path.exists(), f"Missing {tv_path}"
    content = tv_path.read_text(encoding="utf-8")

    # Static: terrarium_view.gd contains no obsolete hardcoded surface/ramp helpers
    obsolete_helpers = [
        "_draw_surface_ledge",
        "_draw_wooden_ramp",
        "_draw_stone_ramp",
        "_draw_bridge_ledge",
        "_draw_garden_terrace",
    ]
    for helper in obsolete_helpers:
        assert helper not in content, f"Obsolete helper '{helper}' found in terrarium_view.gd"

    # Static: the text of func _draw_layered_habitat contains 'topology_data' and no numeric literal pattern
    # r"Vector2\(\s*\d+\.\d+\s*,\s*\d+\.\d+\s*\)" (no hardcoded sim coordinates).
    assert "func _draw_layered_habitat" in content, "Missing func _draw_layered_habitat in terrarium_view.gd"
    start = content.index("func _draw_layered_habitat")
    next_func = content.find("\nfunc ", start + 1)
    func_text = content[start:] if next_func == -1 else content[start:next_func]

    assert "topology_data" in func_text, "func _draw_layered_habitat must read 'topology_data'"
    hardcoded_vec2_matches = re.findall(r"Vector2\(\s*\d+\.\d+\s*,\s*\d+\.\d+\s*\)", func_text)
    assert not hardcoded_vec2_matches, (
        f"Hardcoded sim coordinate literal(s) found in _draw_layered_habitat: {hardcoded_vec2_matches}"
    )


def test_draw_entity_category_honesty_static_checks():
    repo_root = Path(__file__).resolve().parent.parent.parent
    tv_path = repo_root / "terrarium" / "scripts" / "terrarium_view.gd"
    content = tv_path.read_text(encoding="utf-8")

    assert "func _draw_entity" in content, "Missing func _draw_entity in terrarium_view.gd"
    start = content.index("func _draw_entity")
    next_func = content.find("\nfunc ", start + 1)
    func_text = content[start:] if next_func == -1 else content[start:next_func]

    forbidden_keys = ['"kind"', '"is_edible"', '"nutrition"', '"name"']
    for key in forbidden_keys:
        assert key not in func_text, f"Forbidden key {key} found inside _draw_entity in terrarium_view.gd"


def test_foreground_layer_clamps_below_walk_lines():
    repo_root = Path(__file__).resolve().parent.parent.parent
    fg_path = repo_root / "terrarium" / "scripts" / "foreground_layer.gd"
    assert fg_path.exists(), f"Missing {fg_path}"
    content = fg_path.read_text(encoding="utf-8")

    assert "clamp" in content or "maxf" in content, (
        "foreground_layer.gd must contain an explicit clamp or maxf to stay below walk lines"
    )
