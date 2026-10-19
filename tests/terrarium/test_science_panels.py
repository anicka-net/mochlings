"""Static contracts for the science-register panels (F1 telemetry, F2 episodic memory).

These guard presentation-only regressions: text that Godot cannot render, and card rows that
overflow the panel instead of wrapping, both of which read as broken instrumentation.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
MEMORY = (ROOT / "terrarium/scripts/memory_viewer.gd").read_text(encoding="utf-8")
OVERLAY = (ROOT / "terrarium/scripts/debug_overlay.gd").read_text(encoding="utf-8")
SCENE = (ROOT / "terrarium/scenes/main.tscn").read_text(encoding="utf-8")

# BBCode tags understood by Godot 4 RichTextLabel. Anything else is printed literally.
GODOT_BBCODE = {
    "b", "i", "u", "s", "code", "center", "left", "right", "fill", "indent", "url", "hint",
    "color", "bgcolor", "fgcolor", "font", "font_size", "outline_size", "outline_color",
    "table", "cell", "ul", "ol", "img", "p", "lb", "rb", "kbd", "dropcap", "lang", "opentype_features",
}


def _bbcode_tags(source: str) -> set[str]:
    """Tags inside GDScript string literals only: array literals like [k, n] are not BBCode."""
    tags: set[str] = set()
    for literal in re.findall(r'"((?:[^"\\]|\\.)*)"', source):
        for m in re.finditer(r"\[/?\s*([a-z_]+)[^\]]*\]", literal):
            tags.add(m.group(1).lower())
    return tags


def test_overlay_uses_only_bbcode_tags_godot_understands():
    tags = _bbcode_tags(OVERLAY)
    unknown = tags - GODOT_BBCODE
    assert not unknown, f"unknown BBCode tags are printed literally: {sorted(unknown)}"


def test_memory_cards_cannot_overflow_the_panel():
    """Rows must wrap or clip instead of widening the scroll area."""
    assert "SCROLL_MODE_DISABLED" in MEMORY, "horizontal scrolling must stay disabled"
    assert "clip_text = true" in MEMORY, "card labels must clip rather than push the row wider"


def test_memory_cards_rebuild_only_when_content_changes():
    """A per-frame rebuild would reset the scroll position and churn nodes ~20x a second."""
    assert "_last_signature" in MEMORY
    assert "if signature == _last_signature" in MEMORY


def test_both_panels_are_opt_in_science_register():
    """The bible keeps instrumentation off by default; only explicit F1/F2 shows it."""
    for node in ("DebugOverlay", "MemoryViewer"):
        block = SCENE.split(f'[node name="{node}"', 1)[1].split("[node name=", 1)[0]
        assert "visible = false" in block, f"{node} must start hidden"
    assert "KEY_F2" in MEMORY
    assert "KEY_F1" in OVERLAY


def test_talk_window_is_findable_and_legible():
    """The collapsed talk bar must read as a control, and the open bar must be a solid panel.

    Guards two observed regressions: the toggle rendered as unstyled chrome in the dead HUD band,
    and the open bar drew no background at all, so dialogue text bled over the world.
    """
    ui = (ROOT / "terrarium/scripts/ui_controller.gd").read_text(encoding="utf-8")
    assert "tooltip_text" in ui and "Experimental prefix dialogue" in ui
    assert "_style_talk_bar" in ui, "the talk bar needs a panel style or it draws nothing"
    # Key hint keeps the control discoverable without opening the help panel.
    bar_block = SCENE.split('[node name="BtnTalkToggle"', 1)[1].split("[node name=", 1)[0]
    assert "(T)" in bar_block, "the collapsed talk control should advertise its key"


def test_ui_draws_above_the_foreground_fern_layer():
    """ForegroundLayer sits at z_index 1, so UI at z_index 0 renders underneath it."""
    fg_z = re.search(r"fg\.z_index = (\d+)", (ROOT / "terrarium/scripts/terrarium_view.gd").read_text(encoding="utf-8"))
    assert fg_z, "foreground layer z_index not found"
    fg = int(fg_z.group(1))
    for node in ("UIController", "DebugOverlay", "MemoryViewer"):
        block = SCENE.split(f'[node name="{node}"', 1)[1].split("[node name=", 1)[0]
        z = re.search(r"^z_index = (\d+)$", block, re.M)
        assert z, f"{node} has no explicit z_index"
        assert int(z.group(1)) > fg, f"{node} (z={z.group(1)}) would be hidden behind the foreground layer (z={fg})"


def test_player_chrome_shares_one_material_language():
    """The toolbar, help panel and talk bar must be styled, not left on the engine default theme."""
    ui = (ROOT / "terrarium/scripts/ui_controller.gd").read_text(encoding="utf-8")
    for fn in ("_style_toolbar", "_style_help_panel", "_style_talk_bar", "_style_strip_button"):
        assert f"func {fn}(" in ui, f"missing chrome style {fn}"
    # Every top-strip button must be restyled, so no default bevel survives.
    strip = ui.split("func _style_toolbar", 1)[1].split("func _style_strip_button", 1)[0]
    for btn in ("btn_play_pause", "btn_step", "btn_speed_1x", "btn_speed_2x", "btn_speed_4x",
                "btn_save", "btn_load", "btn_reset", "btn_debug", "btn_memory", "btn_help"):
        assert btn in strip, f"{btn} is not restyled by _style_toolbar"


def test_help_panel_fits_its_content():
    """The help text is 15 lines and clips (behind a scrollbar) if the frame is too small."""
    block = SCENE.split('[node name="HelpPanel"', 1)[1].split("[node name=", 1)[0]
    top = float(re.search(r"offset_top = (-?[\d.]+)", block).group(1))
    bottom = float(re.search(r"offset_bottom = (-?[\d.]+)", block).group(1))
    assert (bottom - top) >= 400.0, f"help panel is too short for its content: {bottom - top}px"


def test_mode_buttons_reflect_real_panel_state():
    """A pressed-looking mode button must mean the panel is actually open, by key or by click."""
    ui = (ROOT / "terrarium/scripts/ui_controller.gd").read_text(encoding="utf-8")
    main = (ROOT / "terrarium/scripts/main.gd").read_text(encoding="utf-8")
    memory = (ROOT / "terrarium/scripts/memory_viewer.gd").read_text(encoding="utf-8")
    assert "func set_mode_states(" in ui
    # Both toggle paths must report: the node signals, so F1/F2 outside the toolbar still sync.
    assert "signal viewer_toggled" in memory
    assert "overlay_toggled.connect" in main and "viewer_toggled.connect" in main
    for node in ("BtnDebug", "BtnMemory"):
        block = SCENE.split(f'[node name="{node}"', 1)[1].split("[node name=", 1)[0]
        assert "toggle_mode = true" in block, f"{node} must be a toggle button"
