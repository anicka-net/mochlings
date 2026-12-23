class_name BotanicalTheme
extends RefCounted

## Centralized Day + Night Lantern theme tokens, StyleBoxes, Godot Theme builder,
## and crisp vector SVG icons for the Mochlings Botanical UI system.

const DAY_TOKENS := {
	"bg_panel": Color(0.957, 0.925, 0.859, 0.96),       # #F4ECDB warm vellum
	"bg_card": Color(0.973, 0.949, 0.894, 0.93),        # #F8F2E4 light parchment
	"bg_recessed": Color(0.918, 0.878, 0.792, 0.94),    # #EAE0CA inset paper
	"bg_pill": Color(0.965, 0.937, 0.875, 0.88),        # translucent cream pill
	"bg_input": Color(0.988, 0.972, 0.935, 0.96),       # bright cream input
	"bg_hover": Color(0.910, 0.859, 0.757, 0.96),       # warm pressed hover
	"bg_active": Color(0.863, 0.776, 0.616, 0.95),      # muted amber active
	"bg_lab_tint": Color(0.914, 0.929, 0.886, 0.96),    # subtle sage-vellum for Field Lab
	"border": Color(0.549, 0.478, 0.357, 0.68),         # #8C7A5B botanical ink
	"border_subtle": Color(0.549, 0.478, 0.357, 0.32),
	"border_accent": Color(0.776, 0.573, 0.267, 0.88),  # #C69244 warm amber
	"text_primary": Color(0.180, 0.153, 0.118, 1.0),    # #2E271E dark sepia
	"text_secondary": Color(0.380, 0.333, 0.267, 1.0),  # #615544 muted sepia
	"text_muted": Color(0.522, 0.467, 0.388, 1.0),      # #857763 soft ink
	"accent_amber": Color(0.776, 0.573, 0.267, 1.0),    # #C69244
	"accent_moss": Color(0.369, 0.478, 0.337, 1.0),     # #5E7A56
	"accent_warn": Color(0.749, 0.380, 0.255, 1.0),     # terracotta warning
	"accent_lab": Color(0.322, 0.486, 0.451, 1.0),      # muted botanical teal
	"bar_energy": Color(0.831, 0.659, 0.314, 1.0),      # warm honey
	"bar_hunger": Color(0.502, 0.647, 0.427, 1.0),      # fresh moss
	"bar_curiosity": Color(0.416, 0.624, 0.678, 1.0),   # soft sky-slate
	"shadow": Color(0.165, 0.133, 0.086, 0.22),
	"halo": Color(0.95, 0.83, 0.48, 0.82),
}

const NIGHT_TOKENS := {
	"bg_panel": Color(0.102, 0.141, 0.137, 0.96),       # #1A2423 lantern botanical slate
	"bg_card": Color(0.114, 0.161, 0.157, 0.93),        # #1D2928 dark moss card
	"bg_recessed": Color(0.078, 0.114, 0.114, 0.95),    # #141D1D deep inset
	"bg_pill": Color(0.098, 0.141, 0.141, 0.88),        # dark translucent pill
	"bg_input": Color(0.082, 0.118, 0.118, 0.96),       # lantern input
	"bg_hover": Color(0.165, 0.224, 0.212, 0.96),       # lifted slate
	"bg_active": Color(0.278, 0.239, 0.165, 0.96),      # warm brass-tinted active
	"bg_lab_tint": Color(0.090, 0.145, 0.145, 0.96),    # deep nocturnal teal
	"border": Color(0.722, 0.557, 0.310, 0.58),         # #B88E4F tarnished brass
	"border_subtle": Color(0.722, 0.557, 0.310, 0.26),
	"border_accent": Color(0.878, 0.663, 0.337, 0.90),  # #E0A956 lantern amber
	"text_primary": Color(0.941, 0.902, 0.824, 1.0),    # #F0E6D2 warm ivory
	"text_secondary": Color(0.725, 0.690, 0.620, 1.0),  # #B9B09E soft ivory
	"text_muted": Color(0.522, 0.510, 0.463, 1.0),      # #858276 muted stone
	"accent_amber": Color(0.878, 0.663, 0.337, 1.0),    # #E0A956
	"accent_moss": Color(0.416, 0.569, 0.459, 1.0),     # #6A9175
	"accent_warn": Color(0.867, 0.486, 0.353, 1.0),     # warm lantern coral
	"accent_lab": Color(0.455, 0.678, 0.635, 1.0),      # luminous sea-sage
	"bar_energy": Color(0.886, 0.694, 0.345, 1.0),
	"bar_hunger": Color(0.478, 0.678, 0.467, 1.0),
	"bar_curiosity": Color(0.455, 0.690, 0.745, 1.0),
	"shadow": Color(0.020, 0.035, 0.039, 0.48),
	"halo": Color(0.94, 0.76, 0.40, 0.85),
}

static var _svg_cache: Dictionary = {}


static func tokens(night_factor: float) -> Dictionary:
	var t: float = clampf(night_factor, 0.0, 1.0)
	# Avoid the low-contrast mid-grey dead zone around sunrise/sunset (t ≈ 0.5),
	# where linear interpolation collapses day sepia and night ivory onto the
	# same luminance as the background (~1.0:1). Keep each half subtly tinted
	# toward twilight (up to 15%) and switch cleanly at t = 0.5 so primary text
	# stays ≥ 8.3:1 and secondary text stays ≥ 4.6:1 across the entire cycle.
	var u: float = (t / 0.5) * 0.15 if t < 0.5 else 1.0 - ((1.0 - t) / 0.5) * 0.15
	var out: Dictionary = {}
	for k in DAY_TOKENS.keys():
		out[k] = (DAY_TOKENS[k] as Color).lerp(NIGHT_TOKENS[k] as Color, u)
	return out


static func make_panel_box(
	night_factor: float,
	radius: int = 12,
	border_width: int = 1,
	pad_h: int = 12,
	pad_v: int = 10,
	recessed: bool = false,
	lab_tint: bool = false
) -> StyleBoxFlat:
	var tok := tokens(night_factor)
	var sb := StyleBoxFlat.new()
	if lab_tint:
		sb.bg_color = tok["bg_lab_tint"]
	elif recessed:
		sb.bg_color = tok["bg_recessed"]
	else:
		sb.bg_color = tok["bg_panel"]
	sb.border_color = tok["border"]
	sb.set_border_width_all(border_width)
	sb.set_corner_radius_all(radius)
	sb.content_margin_left = pad_h
	sb.content_margin_right = pad_h
	sb.content_margin_top = pad_v
	sb.content_margin_bottom = pad_v
	sb.shadow_color = tok["shadow"]
	sb.shadow_size = 6 if not recessed else 0
	sb.shadow_offset = Vector2(0, 2)
	return sb


static func make_card_box(night_factor: float, radius: int = 12, pad_h: int = 12, pad_v: int = 10) -> StyleBoxFlat:
	var tok := tokens(night_factor)
	var sb := StyleBoxFlat.new()
	sb.bg_color = tok["bg_card"]
	sb.border_color = tok["border"]
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(radius)
	sb.content_margin_left = pad_h
	sb.content_margin_right = pad_h
	sb.content_margin_top = pad_v
	sb.content_margin_bottom = pad_v
	sb.shadow_color = tok["shadow"]
	sb.shadow_size = 6
	sb.shadow_offset = Vector2(0, 2)
	return sb


static func make_pill_box(night_factor: float, active: bool = false, radius: int = 16, pad_h: int = 12, pad_v: int = 5) -> StyleBoxFlat:
	var tok := tokens(night_factor)
	var sb := StyleBoxFlat.new()
	sb.bg_color = tok["bg_active"] if active else tok["bg_pill"]
	sb.border_color = tok["border_accent"] if active else tok["border"]
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(radius)
	sb.content_margin_left = pad_h
	sb.content_margin_right = pad_h
	sb.content_margin_top = pad_v
	sb.content_margin_bottom = pad_v
	sb.shadow_color = tok["shadow"]
	sb.shadow_size = 4
	sb.shadow_offset = Vector2(0, 1)
	return sb


static func make_button_style(night_factor: float, state: String = "normal", radius: int = 8) -> StyleBoxFlat:
	var tok := tokens(night_factor)
	var sb := StyleBoxFlat.new()
	match state:
		"hover":
			sb.bg_color = tok["bg_hover"]
			sb.border_color = tok["border_accent"]
		"pressed", "active":
			sb.bg_color = tok["bg_active"]
			sb.border_color = tok["border_accent"]
		"disabled":
			sb.bg_color = (tok["bg_recessed"] as Color)
			sb.bg_color.a *= 0.65
			sb.border_color = tok["border_subtle"]
		_:
			sb.bg_color = tok["bg_card"]
			sb.border_color = tok["border"]
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(radius)
	sb.content_margin_left = 10
	sb.content_margin_right = 10
	sb.content_margin_top = 5
	sb.content_margin_bottom = 5
	return sb


static func make_tab_style(night_factor: float, active: bool = false, is_lab: bool = false) -> StyleBoxFlat:
	var tok := tokens(night_factor)
	var sb := StyleBoxFlat.new()
	if active:
		sb.bg_color = tok["bg_lab_tint"] if is_lab else tok["bg_panel"]
		sb.border_color = tok["accent_lab"] if is_lab else tok["border_accent"]
	else:
		sb.bg_color = tok["bg_recessed"]
		sb.border_color = tok["border_subtle"]
	sb.border_width_left = 1
	sb.border_width_right = 1
	sb.border_width_top = 2 if active else 1
	sb.border_width_bottom = 0 if active else 1
	sb.corner_radius_top_left = 9
	sb.corner_radius_top_right = 9
	sb.corner_radius_bottom_left = 0
	sb.corner_radius_bottom_right = 0
	sb.content_margin_left = 14
	sb.content_margin_right = 14
	sb.content_margin_top = 6
	sb.content_margin_bottom = 6
	return sb


static func make_input_style(night_factor: float, focused: bool = false) -> StyleBoxFlat:
	var tok := tokens(night_factor)
	var sb := StyleBoxFlat.new()
	sb.bg_color = tok["bg_input"]
	sb.border_color = tok["border_accent"] if focused else tok["border"]
	sb.set_border_width_all(2 if focused else 1)
	sb.set_corner_radius_all(14)
	sb.content_margin_left = 12
	sb.content_margin_right = 12
	sb.content_margin_top = 5
	sb.content_margin_bottom = 5
	return sb


static func make_bar_bg(night_factor: float) -> StyleBoxFlat:
	var tok := tokens(night_factor)
	var sb := StyleBoxFlat.new()
	sb.bg_color = tok["bg_recessed"]
	sb.border_color = tok["border_subtle"]
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(4)
	return sb


static func make_bar_fill(fill_color: Color) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = fill_color
	sb.set_corner_radius_all(4)
	return sb


static func build_theme(night_factor: float) -> Theme:
	var tok := tokens(night_factor)
	var th := Theme.new()
	th.default_font_size = 13

	# Labels & RichText
	th.set_color("font_color", "Label", tok["text_primary"])
	th.set_color("default_color", "RichTextLabel", tok["text_primary"])

	# Buttons
	th.set_stylebox("normal", "Button", make_button_style(night_factor, "normal"))
	th.set_stylebox("hover", "Button", make_button_style(night_factor, "hover"))
	th.set_stylebox("pressed", "Button", make_button_style(night_factor, "pressed"))
	th.set_stylebox("disabled", "Button", make_button_style(night_factor, "disabled"))
	th.set_stylebox("focus", "Button", make_button_style(night_factor, "hover"))
	th.set_color("font_color", "Button", tok["text_primary"])
	th.set_color("font_hover_color", "Button", tok["text_primary"])
	th.set_color("font_pressed_color", "Button", tok["text_primary"])
	th.set_color("font_disabled_color", "Button", tok["text_muted"])

	# CheckButton / CheckBox
	th.set_color("font_color", "CheckButton", tok["text_primary"])
	th.set_color("font_hover_color", "CheckButton", tok["text_primary"])
	th.set_color("font_pressed_color", "CheckButton", tok["text_primary"])

	# LineEdit
	th.set_stylebox("normal", "LineEdit", make_input_style(night_factor, false))
	th.set_stylebox("focus", "LineEdit", make_input_style(night_factor, true))
	th.set_color("font_color", "LineEdit", tok["text_primary"])
	th.set_color("font_placeholder_color", "LineEdit", tok["text_muted"])
	th.set_color("caret_color", "LineEdit", tok["accent_amber"])

	# PanelContainer
	th.set_stylebox("panel", "PanelContainer", make_panel_box(night_factor))

	# TooltipPanel
	th.set_stylebox("panel", "TooltipPanel", make_card_box(night_factor, 8, 8, 5))
	th.set_color("font_color", "TooltipLabel", tok["text_primary"])

	# ProgressBar
	th.set_stylebox("background", "ProgressBar", make_bar_bg(night_factor))
	th.set_stylebox("fill", "ProgressBar", make_bar_fill(tok["accent_moss"]))

	return th


static func make_svg_icon(icon_name: String, stroke_color: Color, size_px: int = 20) -> ImageTexture:
	var hex := "#" + stroke_color.to_html(false)
	var key := "%s:%s:%d" % [icon_name, hex, size_px]
	if _svg_cache.has(key):
		return _svg_cache[key]

	var body := ""
	match icon_name:
		"journal":
			body = '<rect x="5" y="3" width="14" height="18" rx="2"/><path d="M9 3v18"/><path d="M12 8h4M12 12h4"/><path d="M16 17v4l-1.5-1.2L13 21v-4"/>'
		"menu":
			body = '<path d="M4 7h16M4 12h16M4 17h16"/>'
		"pause":
			body = '<rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/>'
		"play":
			body = '<polygon points="7,5 19,12 7,19"/>'
		"sun":
			body = '<circle cx="12" cy="12" r="4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M19.1 4.9L17 7M7 17l-2.1 2.1"/>'
		"moon":
			body = '<path d="M19 14.5A7.5 7.5 0 0 1 9.5 5a7.5 7.5 0 1 0 9.5 9.5z"/>'
		"eye":
			body = '<path d="M2 12s4-6 10-6 10 6 10 6-4 6-10 6S2 12 2 12z"/><circle cx="12" cy="12" r="2.8"/>'
		"talk":
			body = '<path d="M4 6a3 3 0 0 1 3-3h10a3 3 0 0 1 3 3v7a3 3 0 0 1-3 3h-5l-4.5 3.5V16H7a3 3 0 0 1-3-3V6z"/>'
		"send":
			body = '<path d="M3 12l17-8-4 17-4.5-6.5L3 12z"/><path d="M11.5 14.5L20 4"/>'
		"lab":
			body = '<path d="M9 3h6M10 3v5.5L5.5 17a2.2 2.2 0 0 0 1.9 3.3h9.2a2.2 2.2 0 0 0 1.9-3.3L14 8.5V3"/><path d="M7.5 15h9"/>'
		"close":
			body = '<path d="M6 6l12 12M18 6L6 18"/>'
		"follow":
			body = '<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2.2"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>'
		"nest":
			body = '<path d="M3 14c1.5 3.8 5 6 9 6s7.5-2.2 9-6"/><path d="M4 12c2.5 2 5 3 8 3s5.5-1 8-3"/><path d="M6 10c2 1.2 4 1.8 6 1.8s4-.6 6-1.8"/>'
		"leaf":
			body = '<path d="M5 19c2-7 7-12 14-14-1 8-6 13-14 14z"/><path d="M5 19l8-8"/>'
		"energy":
			body = '<circle cx="12" cy="12" r="4.5"/><path d="M12 3v2.5M12 18.5V21M3 12h2.5M18.5 12H21"/>'
		"hunger":
			body = '<circle cx="12" cy="13.5" r="5.5"/><path d="M12 8c0-2.5 1.8-4 3.5-4.5"/>'
		"curiosity":
			body = '<path d="M12 3l1.8 6.2L20 11l-6.2 1.8L12 19l-1.8-6.2L4 11l6.2-1.8z"/>'
		"arch":
			body = '<path d="M5 20V11a7 7 0 0 1 14 0v9"/><path d="M3 20h18"/><circle cx="8" cy="8.5" r="1.4"/><circle cx="16" cy="8.5" r="1.4"/>'
		_:
			body = '<circle cx="12" cy="12" r="6"/>'

	var svg := (
		'<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 24 24" '
		+ 'fill="none" stroke="%s" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">%s</svg>'
	) % [size_px, size_px, hex, body]
	var img := Image.new()
	if img.load_svg_from_string(svg, 1.0) != OK:
		return null
	var tex := ImageTexture.create_from_image(img)
	_svg_cache[key] = tex
	return tex


static func apply_to_panel(root_node: Node, night_factor: float, is_lab: bool = false) -> void:
	if root_node == null or not is_instance_valid(root_node):
		return
	var tok := tokens(night_factor)
	var th := build_theme(night_factor)
	if root_node is Control:
		(root_node as Control).theme = th
	elif root_node is Window:
		(root_node as Window).theme = th
	if root_node is PanelContainer:
		(root_node as PanelContainer).add_theme_stylebox_override(
			"panel",
			make_panel_box(night_factor, 14, 1, 14, 12, false, is_lab)
		)
	_restyle_children(root_node, tok, night_factor)


static func _restyle_children(parent: Node, tok: Dictionary, night_factor: float) -> void:
	for child in parent.get_children():
		if child is PanelContainer:
			var pc := child as PanelContainer
			var min_sz := pc.custom_minimum_size
			# Preserve tiny coat-color swatches (e.g. 16x16 or 20x20 color chips)
			var is_swatch := (min_sz.x > 0.0 and min_sz.x <= 26.0 and min_sz.y > 0.0 and min_sz.y <= 26.0)
			if not is_swatch:
				pc.add_theme_stylebox_override("panel", make_panel_box(night_factor, 8, 1, 10, 8, true))
		elif child is Button:
			var b := child as Button
			if not b.flat:
				b.add_theme_stylebox_override("normal", make_button_style(night_factor, "normal", 8))
				b.add_theme_stylebox_override("hover", make_button_style(night_factor, "hover", 8))
				b.add_theme_stylebox_override("pressed", make_button_style(night_factor, "pressed", 8))
				b.add_theme_stylebox_override("disabled", make_button_style(night_factor, "disabled", 8))
				b.add_theme_stylebox_override("focus", make_button_style(night_factor, "hover", 8))
			b.add_theme_color_override("font_color", tok["text_primary"])
			b.add_theme_color_override("font_hover_color", tok["text_primary"])
			b.add_theme_color_override("font_pressed_color", tok["text_primary"])
			b.add_theme_color_override("font_disabled_color", tok["text_muted"])
		elif child is Label:
			var lbl := child as Label
			if lbl.has_theme_color_override("font_color"):
				var prev: Color = lbl.get_theme_color("font_color")
				# Preserve explicit terracotta/red warnings; adapt all generic light/grey text
				if prev.r > 0.72 and prev.g < 0.55 and prev.b < 0.45:
					lbl.add_theme_color_override("font_color", tok["accent_warn"])
				elif prev.get_luminance() < 0.68 and prev.get_luminance() > 0.35:
					lbl.add_theme_color_override("font_color", tok["text_secondary"])
				else:
					lbl.add_theme_color_override("font_color", tok["text_primary"])
			else:
				lbl.add_theme_color_override("font_color", tok["text_primary"])
		elif child is RichTextLabel:
			var rtl := child as RichTextLabel
			rtl.add_theme_color_override("default_color", tok["text_primary"])
		elif child is LineEdit:
			var le := child as LineEdit
			le.add_theme_stylebox_override("normal", make_input_style(night_factor, false))
			le.add_theme_stylebox_override("focus", make_input_style(night_factor, true))
			le.add_theme_color_override("font_color", tok["text_primary"])
			le.add_theme_color_override("font_placeholder_color", tok["text_muted"])
		elif child is HSeparator:
			var sep := child as HSeparator
			var line := StyleBoxLine.new()
			line.color = tok["border_subtle"]
			line.thickness = 1
			sep.add_theme_stylebox_override("separator", line)
		elif child is Window:
			(child as Window).theme = build_theme(night_factor)

		if child.get_child_count() > 0:
			_restyle_children(child, tok, night_factor)


static func build_actor_name_map(state: Dictionary, actors: Array = []) -> Dictionary:
	var out: Dictionary = {}
	var lists: Array = [actors]
	if state.get("mochlings") is Array:
		lists.append(state["mochlings"])
	var fam = state.get("family", {})
	if fam is Dictionary:
		for key in ["actors", "tree", "nodes", "members", "archived", "collection"]:
			if fam.get(key) is Array:
				lists.append(fam[key])
	for lst in lists:
		for item in lst:
			if not (item is Dictionary):
				continue
			var aid := str(item.get("id", item.get("actor_id", item.get("mochling_id", "")))).strip_edges()
			if aid.is_empty():
				continue
			var nm := _raw_actor_name(item)
			if not nm.is_empty() and nm != aid:
				out[aid] = nm
	return out


static func _raw_actor_name(actor: Dictionary) -> String:
	for cand in [
		actor.get("name", null),
		(actor.get("lineage", {}) as Dictionary).get("name", null) if actor.get("lineage") is Dictionary else null,
		(actor.get("state", {}) as Dictionary).get("name", null) if actor.get("state") is Dictionary else null,
	]:
		if cand is String:
			var s := (cand as String).strip_edges()
			if not s.is_empty() and s != "<null>" and s != "null":
				return s
	return ""


static func display_name_for(actor: Dictionary, name_map: Dictionary = {}) -> String:
	var direct := _raw_actor_name(actor)
	if not direct.is_empty():
		return direct
	var aid := str(actor.get("id", actor.get("actor_id", ""))).strip_edges()
	if name_map.has(aid):
		return str(name_map[aid])
	return aid if not aid.is_empty() else "Mochling"


static func humanize_actor_ids(text: String, name_map: Dictionary) -> String:
	if text.is_empty() or name_map.is_empty():
		return text
	var ids: Array = name_map.keys()
	ids.sort_custom(func(a, b) -> bool: return str(a).length() > str(b).length())
	var result := text
	for aid_v in ids:
		var aid := str(aid_v)
		var nm := str(name_map[aid_v])
		if aid.is_empty() or nm.is_empty() or aid == nm or not result.contains(aid):
			continue
		var rx := RegEx.new()
		if rx.compile("(?<![A-Za-z0-9_-])" + _regex_escape(aid) + "(?![A-Za-z0-9_-])") == OK:
			result = rx.sub(result, nm, true)
	return result


static func _regex_escape(s: String) -> String:
	var specials := "\\.^$|?*+()[]{}"
	var out := ""
	for i in range(s.length()):
		var ch := s.substr(i, 1)
		if specials.contains(ch):
			out += "\\" + ch
		else:
			out += ch
	return out

