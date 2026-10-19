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
