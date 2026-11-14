extends RefCounted

# Shared visual style helpers for Mochi's dark translucent research inspector panels
# (Memories F2, Learning Plane F3, and Lab Notebook N). Keeps surface, border,
# typography, control states, dividers, and scrollbars consistent without coupling
# panel state or simulation semantics.

const ACCENT := Color("#2A9D8F")
const ACTIVE := Color("#E9C46A")
const TEXT_MAIN := Color("#E6ECE8")
const TEXT_DIM := Color("#9AA5A0")
const WARN := Color("#E76F51")

const PANEL_BG := Color(0.06, 0.09, 0.11, 0.92)
const PANEL_SHADOW := Color(0, 0, 0, 0.45)
const CARD_BG := Color(1, 1, 1, 0.045)
const DIVIDER_COLOR := Color(0.165, 0.616, 0.561, 0.28)


static func make_panel_stylebox(margin_h: int = 14, margin_v: int = 12) -> StyleBoxFlat:
	var style := StyleBoxFlat.new()
	style.bg_color = PANEL_BG
	style.border_color = ACCENT
	style.set_border_width_all(2)
	style.set_corner_radius_all(12)
	style.shadow_color = PANEL_SHADOW
	style.shadow_size = 12
	style.content_margin_left = margin_h
	style.content_margin_right = margin_h
	style.content_margin_top = margin_v
	style.content_margin_bottom = margin_v
	return style


static func make_card_stylebox(
	border_accent: Color = Color(0.165, 0.616, 0.561, 0.55),
	bg_color: Color = CARD_BG,
) -> StyleBoxFlat:
	var cs := StyleBoxFlat.new()
	cs.bg_color = bg_color
	cs.set_corner_radius_all(6)
	cs.border_width_left = 3
	cs.border_color = border_accent
	cs.content_margin_left = 8
	cs.content_margin_right = 10
	cs.content_margin_top = 6
	cs.content_margin_bottom = 6
	return cs


static func make_divider() -> HSeparator:
	var hs := HSeparator.new()
	var line := StyleBoxLine.new()
	line.color = DIVIDER_COLOR
	line.thickness = 1
	hs.add_theme_stylebox_override("separator", line)
	return hs


static func style_scrollbar(scroll_box: ScrollContainer) -> void:
	if scroll_box == null:
		return
	var vbar := scroll_box.get_v_scroll_bar()
	if vbar == null:
		return
	vbar.custom_minimum_size.x = 6.0

	var track := StyleBoxFlat.new()
	track.bg_color = Color(0.03, 0.05, 0.06, 0.45)
	track.set_corner_radius_all(3)
	track.content_margin_left = 6
	vbar.add_theme_stylebox_override("scroll", track)
	vbar.add_theme_stylebox_override("scroll_focus", track)

	for state_pair in [
		["grabber", Color(0.165, 0.616, 0.561, 0.78)],
		["grabber_highlight", ACCENT],
		["grabber_pressed", Color(0.22, 0.72, 0.66, 1.0)],
	]:
		var g := StyleBoxFlat.new()
		g.bg_color = state_pair[1]
		g.set_corner_radius_all(3)
		vbar.add_theme_stylebox_override(state_pair[0], g)


static func style_button(
	btn: Button,
	is_chip: bool = false,
	is_selected: bool = false,
	accent_override: Color = Color(0, 0, 0, 0),
) -> void:
	if btn == null:
		return
	var accent := accent_override if accent_override.a > 0.0 else ACCENT
	var pad_h := 7 if is_chip else 10
	var pad_v := 3 if is_chip else 5

	var normal := StyleBoxFlat.new()
	if is_chip:
		normal.bg_color = Color(0.165, 0.616, 0.561, 0.30) if is_selected else Color(1, 1, 1, 0.04)
		normal.border_color = ACTIVE if is_selected else Color(accent, 0.42)
	else:
		normal.bg_color = Color(0.165, 0.616, 0.561, 0.24) if is_selected else Color(0.10, 0.15, 0.18, 0.90)
		normal.border_color = accent if is_selected else Color(accent, 0.50)
	normal.set_border_width_all(2 if (is_chip and is_selected) else 1)
	normal.set_corner_radius_all(6)
	normal.content_margin_left = pad_h
	normal.content_margin_right = pad_h
	normal.content_margin_top = pad_v
	normal.content_margin_bottom = pad_v

	var hover := normal.duplicate() as StyleBoxFlat
	hover.bg_color = Color(0.165, 0.616, 0.561, 0.36 if is_selected else 0.22)
	hover.border_color = ACTIVE if (is_chip and is_selected) else accent

	var pressed := normal.duplicate() as StyleBoxFlat
	pressed.bg_color = Color(0.165, 0.616, 0.561, 0.38)
	pressed.border_color = ACTIVE if is_chip else accent

	var focus := normal.duplicate() as StyleBoxFlat
	focus.border_color = ACTIVE
	focus.set_border_width_all(2)

	var disabled := normal.duplicate() as StyleBoxFlat
	disabled.bg_color = Color(1, 1, 1, 0.02)
	disabled.border_color = Color(TEXT_DIM, 0.25)

	btn.add_theme_stylebox_override("normal", normal)
	btn.add_theme_stylebox_override("hover", hover)
	btn.add_theme_stylebox_override("pressed", pressed)
	btn.add_theme_stylebox_override("hover_pressed", pressed)
	btn.add_theme_stylebox_override("focus", focus)
	btn.add_theme_stylebox_override("disabled", disabled)

	var main_color := ACTIVE if (is_chip and is_selected) else TEXT_MAIN
	btn.add_theme_color_override("font_color", main_color)
	btn.add_theme_color_override("font_hover_color", ACTIVE if (is_chip and is_selected) else Color("#FFFFFF"))
	btn.add_theme_color_override("font_pressed_color", ACTIVE if is_chip else Color("#FFFFFF"))
	btn.add_theme_color_override("font_hover_pressed_color", ACTIVE if is_chip else Color("#FFFFFF"))
	btn.add_theme_color_override("font_focus_color", main_color)
	btn.add_theme_color_override("font_disabled_color", Color(TEXT_DIM, 0.55))
	btn.add_theme_font_size_override("font_size", 11 if is_chip else 12)


static func is_focus_in_panel(viewport: Viewport, panel_name: String) -> bool:
	if viewport == null:
		return false
	var n: Node = viewport.gui_get_focus_owner()
	while n != null:
		if n.name == panel_name:
			return (n is CanvasItem) and (n as CanvasItem).visible
		n = n.get_parent()
	return false
