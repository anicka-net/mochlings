extends PanelContainer

signal dismissed(event_id: String)
signal sources_toggled(expanded: bool)
signal lab_toggled(expanded: bool)

# ExplanationCard — Living Lab contextual field-notebook card (living-lab-explain/1).
# Presentation-only component. Reads ONLY the assembled ExplanationEvent dictionary
# from `explanation_events.json` (`title_key`, `caption_key`, `parameters`,
# `evidence_classes`, `source_refs`, `absence`). Never reads `fixtures.json`, never
# derives causal claims on the client, never authors free-text titles/captions,
# never displays utterances in action cards, and never uses colour alone for evidence.

const InspectorStyle = preload("res://scripts/inspector_panel_style.gd")

# --- Shared Design Tokens (Dark Research Inspector Theme) ---
const COLOR_PAPER := Color(0.06, 0.09, 0.11, 0.94)
const COLOR_NUMERALS_BG := Color(0.09, 0.13, 0.16, 0.96)
const COLOR_ABSENCE_BG := Color(0.10, 0.13, 0.16, 0.96)
const COLOR_LAB_BG := Color(0.06, 0.09, 0.11, 0.96)
const COLOR_BORDER_WOOD := Color("#2A9D8F")
const COLOR_BORDER_RULE := Color(1.0, 1.0, 1.0, 0.14)

const COLOR_INK_PRIMARY := Color("#E6ECE8")
const COLOR_INK_NUMERALS := Color("#F2F6F4")
const COLOR_INK_META := Color("#9AA5A0")

const COLOR_CHIP_OBSERVED_BG := Color("#12302C")
const COLOR_CHIP_OBSERVED_BORDER := Color("#2A9D8F")
const COLOR_CHIP_OBSERVED_INK := Color("#A7EDE3")

const COLOR_CHIP_COMPUTED_BG := Color("#132838")
const COLOR_CHIP_COMPUTED_BORDER := Color("#457B9D")
const COLOR_CHIP_COMPUTED_INK := Color("#B7DDF5")

const COLOR_CHIP_PARTIAL_BG := Color("#2B2014")
const COLOR_CHIP_PARTIAL_BORDER := Color("#D48C46")
const COLOR_CHIP_PARTIAL_INK := Color("#F4CFA6")

const COLOR_CHIP_UNKNOWN_BG := Color("#1E2326")
const COLOR_CHIP_UNKNOWN_BORDER := Color("#6B777D")
const COLOR_CHIP_UNKNOWN_INK := Color("#C9D1D5")

const COLOR_FOCUS_RING := Color("#2A9D8F")

const CARD_MIN_WIDTH: float = 220.0
const CARD_DEFAULT_WIDTH: float = 296.0
const CARD_MAX_WIDTH: float = 320.0
const AMBIENT_MAX_BUBBLE_WIDTH: float = 216.0
const AMBIENT_H_PADDING: float = 44.0
const REDUCED_MOTION_FADE_MAX_SEC: float = 0.12
const BASE_NUMERAL_FONT_SIZE: int = 11

# Uniform ambient glyph ID used on the creature for every notable event kind.
# Never varies by entity type, shape, or domain so world truth never leaks on the playfield.
const UNIFORM_AMBIENT_GLYPH := "notebook_pin"

# The assembled explanation events document containing the runtime `keys` registry.
#
# An exported game ships only files inside the resource tree, so the packaged copy
# (`res://art/guides/living-lab/explanation_events.json`, written byte-identically by
# artifacts/living-lab-20261102/harness/package_registry.py) is the authoritative
# runtime source. The repository artefact path below is a development fallback for
# running from source; it is never the only copy, and both are verified to be
# identical by the harness and by the headless card tests.
const PACKAGED_EXPLANATION_EVENTS_PATH := "res://art/guides/living-lab/explanation_events.json"
const DEFAULT_EXPLANATION_EVENTS_PATH := "res://../artifacts/living-lab-20261102/explanation_events.json"

# Epistemic strength order from strongest (0) to weakest (5).
# The primary Evidence chip always shows the WEAKEST class present in `evidence_classes`.
const EVIDENCE_WEAKNESS_RANK := {
	"observed": 0,
	"computed": 1,
	"partial": 2,
	"counterfactual_model_input": 3,
	"experimentally_supported": 4,
	"hypothesis_unknown": 5,
}

# Distinct non-colour glyphs per evidence class (never colour-only).
const EVIDENCE_GLYPHS := {
	"observed": "eye",
	"computed": "calculator",
	"partial": "half_eye",
	"hypothesis_unknown": "question",
	"experimentally_supported": "flask",
	"counterfactual_model_input": "rewind",
}

const EVIDENCE_LABELS := {
	"observed": "Observed",
	"computed": "Computed",
	"partial": "Partial / not recorded",
	"hypothesis_unknown": "Unknown",
	"experimentally_supported": "Experimental",
	"counterfactual_model_input": "Counterfactual",
}

const FORBIDDEN_UTTERANCE_KEYS := [
	"last_mochi_utterance",
	"last_caretaker_utterance",
	"last_mochi_utterance_seq",
]

var reduced_motion: bool = false
var font_scale: float = 1.0
var is_sources_expanded: bool = false
var is_lab_expanded: bool = false

var _event: Dictionary = {}
var _key_registry: Dictionary = {}
var _active_tween: Tween = null
var _last_transition_kind: String = "none"
var _last_transition_duration: float = 0.0
var _last_anchor_screen: Vector2 = Vector2(480.0, 400.0)
var _last_creature_rect: Rect2 = Rect2(416.0, 356.0, 128.0, 128.0)
var _last_viewport_rect: Rect2 = Rect2(0.0, 0.0, 1280.0, 720.0)
var _last_avoid_rects: Array = []
var _ambient_rect: Rect2 = Rect2()
var _ambient_font_size: int = 11
var _lab_panel_rect: Rect2 = Rect2()
var _actor_label_rect: Rect2 = Rect2()
var _actor_label_text: String = ""
var _entity_label_rect: Rect2 = Rect2()
var _entity_label_text: String = ""

var _lbl_ambient: Label
var _scroll: ScrollContainer
var _body_vbox: VBoxContainer
var _lbl_title: Label
var _lbl_meta: Label
var _btn_dismiss: Button
var _lbl_caption: Label
var _chips_row: HFlowContainer
var _numerals_panel: PanelContainer
var _numerals_box: VBoxContainer
var _actions_row: HBoxContainer
var _btn_sources: Button
var _btn_lab: Button
var _sources_panel: PanelContainer
var _sources_box: VBoxContainer
var _absence_panel: PanelContainer
var _absence_box: VBoxContainer
var _lab_panel: PanelContainer
var _lab_box: VBoxContainer

var _rendered_chips: Array = []
var _rendered_numeral_lines: Array[String] = []
var _rendered_numeral_font_sizes: Array[int] = []
var _rendered_source_lines: Array[String] = []
var _rendered_absence_lines: Array[String] = []
var _rendered_lab_lines: Array[String] = []


class EvidenceChip extends PanelContainer:
	var evidence_class: String = "observed"
	var glyph_id: String = "eye"
	var label_text: String = "Observed"
	var _icon_node: ChipGlyphIcon
	var _lbl_node: Label

	func _init(p_class: String, p_glyph: String, p_label: String, p_font_scale: float = 1.0) -> void:
		evidence_class = p_class
		glyph_id = p_glyph
		label_text = p_label
		name = "Chip_" + p_class

		var style := StyleBoxFlat.new()
		style.set_corner_radius_all(4)
		style.content_margin_left = 6
		style.content_margin_right = 7
		style.content_margin_top = 2
		style.content_margin_bottom = 2

		var ink_col := COLOR_CHIP_OBSERVED_INK
		match p_class:
			"observed":
				style.bg_color = COLOR_CHIP_OBSERVED_BG
				style.border_color = COLOR_CHIP_OBSERVED_BORDER
				style.set_border_width_all(1)
				ink_col = COLOR_CHIP_OBSERVED_INK
			"computed":
				style.bg_color = COLOR_CHIP_COMPUTED_BG
				style.border_color = COLOR_CHIP_COMPUTED_BORDER
				style.set_border_width_all(1)
				style.border_width_left = 3
				ink_col = COLOR_CHIP_COMPUTED_INK
			"partial":
				style.bg_color = COLOR_CHIP_PARTIAL_BG
				style.border_color = COLOR_CHIP_PARTIAL_BORDER
				style.set_border_width_all(1)
				style.border_width_left = 3
				style.border_width_right = 2
				ink_col = COLOR_CHIP_PARTIAL_INK
			_:
				style.bg_color = COLOR_CHIP_UNKNOWN_BG
				style.border_color = COLOR_CHIP_UNKNOWN_BORDER
				style.set_border_width_all(1)
				style.set_corner_radius_all(2)
				ink_col = COLOR_CHIP_UNKNOWN_INK

		add_theme_stylebox_override("panel", style)

		var hbox := HBoxContainer.new()
		hbox.add_theme_constant_override("separation", 5)
		add_child(hbox)

		_icon_node = ChipGlyphIcon.new(glyph_id, ink_col)
		hbox.add_child(_icon_node)

		_lbl_node = Label.new()
		_lbl_node.name = "ChipLabel"
		_lbl_node.text = _glyph_prefix(glyph_id) + " " + label_text
		_lbl_node.add_theme_color_override("font_color", ink_col)
		_lbl_node.add_theme_font_size_override("font_size", int(round(11.0 * p_font_scale)))
		hbox.add_child(_lbl_node)

	static func _glyph_prefix(g: String) -> String:
		match g:
			"eye":
				return "(\u25c9)"
			"calculator":
				return "[#]"
			"half_eye":
				return "(\u25d0)"
			"question":
				return "<?>"
			"flask":
				return "[\u25b3]"
			"rewind":
				return "[\u21ba]"
			_:
				return "[?]"


class ChipGlyphIcon extends Control:
	var glyph_id: String = "eye"
	var stroke_color: Color = Color.BLACK

	func _init(p_glyph: String, p_col: Color) -> void:
		glyph_id = p_glyph
		stroke_color = p_col
		custom_minimum_size = Vector2(14, 14)
		mouse_filter = Control.MOUSE_FILTER_IGNORE

	func _draw() -> void:
		var c := size * 0.5
		match glyph_id:
			"eye":
				var pts_eye := PackedVector2Array([
					Vector2(1.5, c.y),
					Vector2(c.x - 2.0, c.y - 3.8),
					Vector2(c.x + 2.0, c.y - 3.8),
					Vector2(size.x - 1.5, c.y),
					Vector2(c.x + 2.0, c.y + 3.8),
					Vector2(c.x - 2.0, c.y + 3.8),
					Vector2(1.5, c.y),
				])
				draw_polyline(pts_eye, stroke_color, 1.4)
				draw_circle(c, 1.8, stroke_color)
			"calculator":
				var r := Rect2(Vector2(2.0, 1.5), Vector2(size.x - 4.0, size.y - 3.0))
				draw_rect(r, stroke_color, false, 1.4)
				draw_line(Vector2(r.position.x, r.position.y + 3.5), Vector2(r.end.x, r.position.y + 3.5), stroke_color, 1.2)
				draw_circle(Vector2(c.x - 2.0, c.y + 1.0), 1.0, stroke_color)
				draw_circle(Vector2(c.x + 2.0, c.y + 1.0), 1.0, stroke_color)
				draw_circle(Vector2(c.x - 2.0, c.y + 3.6), 1.0, stroke_color)
				draw_circle(Vector2(c.x + 2.0, c.y + 3.6), 1.0, stroke_color)
			"half_eye":
				# Half-eye contour + diagonal split line + half-pupil
				var pts_half := PackedVector2Array([
					Vector2(1.5, c.y),
					Vector2(c.x - 2.0, c.y - 3.8),
					Vector2(c.x + 2.0, c.y - 3.8),
					Vector2(size.x - 1.5, c.y),
					Vector2(c.x + 2.0, c.y + 3.8),
					Vector2(c.x - 2.0, c.y + 3.8),
					Vector2(1.5, c.y),
				])
				draw_polyline(pts_half, stroke_color, 1.3)
				draw_arc(c, 1.8, PI * 0.5, PI * 1.5, 8, stroke_color, 1.8)
				draw_line(Vector2(2.5, size.y - 2.0), Vector2(size.x - 2.5, 2.0), stroke_color, 1.4)
			"question":
				var d_pts := PackedVector2Array([
					Vector2(c.x, 1.0),
					Vector2(size.x - 1.0, c.y),
					Vector2(c.x, size.y - 1.0),
					Vector2(1.0, c.y),
					Vector2(c.x, 1.0),
				])
				draw_polyline(d_pts, stroke_color, 1.3)
				draw_arc(Vector2(c.x, c.y - 1.5), 2.0, PI * 1.1, TAU * 0.95, 10, stroke_color, 1.3)
				draw_line(Vector2(c.x + 0.4, c.y - 0.1), Vector2(c.x, c.y + 1.4), stroke_color, 1.3)
				draw_circle(Vector2(c.x, c.y + 3.2), 0.9, stroke_color)
			"flask":
				var f_pts := PackedVector2Array([
					Vector2(c.x - 1.8, 2.0),
					Vector2(c.x + 1.8, 2.0),
					Vector2(c.x + 1.8, 5.0),
					Vector2(size.x - 2.0, size.y - 2.0),
					Vector2(2.0, size.y - 2.0),
					Vector2(c.x - 1.8, 5.0),
					Vector2(c.x - 1.8, 2.0),
				])
				draw_polyline(f_pts, stroke_color, 1.3)
			"rewind":
				draw_arc(c, 4.5, PI * 0.25, PI * 1.85, 12, stroke_color, 1.4)
				draw_line(Vector2(c.x + 3.2, c.y - 3.2), Vector2(c.x + 0.8, c.y - 3.8), stroke_color, 1.4)
			_:
				draw_rect(Rect2(Vector2(2, 2), size - Vector2(4, 4)), stroke_color, false, 1.3)


func _init() -> void:
	name = "ExplanationCard"
	visible = false
	focus_mode = Control.FOCUS_ALL
	mouse_filter = Control.MOUSE_FILTER_STOP
	custom_minimum_size = Vector2(CARD_DEFAULT_WIDTH, 0.0)
	size = Vector2(CARD_DEFAULT_WIDTH, 180.0)
	_build_ui()


func _build_ui() -> void:
	var card_style := InspectorStyle.make_panel_stylebox(12, 10)
	add_theme_stylebox_override("panel", card_style)

	var main_vbox := VBoxContainer.new()
	main_vbox.name = "MainVBox"
	main_vbox.add_theme_constant_override("separation", 6)
	add_child(main_vbox)

	# 0. Ambient one-line header pill (kept synced for ambient inspection; never clipped)
	_lbl_ambient = Label.new()
	_lbl_ambient.name = "LblAmbient"
	_lbl_ambient.visible = false
	_lbl_ambient.autowrap_mode = TextServer.AUTOWRAP_OFF
	_lbl_ambient.clip_text = false
	_lbl_ambient.text_overrun_behavior = TextServer.OVERRUN_NO_TRIMMING
	_lbl_ambient.add_theme_color_override("font_color", COLOR_INK_META)
	_lbl_ambient.add_theme_font_size_override("font_size", 11)
	main_vbox.add_child(_lbl_ambient)

	# 1. Title row (rendered strictly from title_key + parameters) + dismiss button
	var header_row := HBoxContainer.new()
	header_row.name = "HeaderRow"
	header_row.add_theme_constant_override("separation", 6)
	main_vbox.add_child(header_row)

	var title_col := VBoxContainer.new()
	title_col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	title_col.add_theme_constant_override("separation", 1)
	header_row.add_child(title_col)

	_lbl_title = Label.new()
	_lbl_title.name = "LblTitle"
	_lbl_title.custom_minimum_size = Vector2(CARD_DEFAULT_WIDTH - 64.0, 0.0)
	_lbl_title.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_title.add_theme_color_override("font_color", COLOR_INK_PRIMARY)
	_lbl_title.add_theme_font_size_override("font_size", 14)
	title_col.add_child(_lbl_title)

	_lbl_meta = Label.new()
	_lbl_meta.name = "LblMeta"
	_lbl_meta.custom_minimum_size = Vector2(CARD_DEFAULT_WIDTH - 64.0, 0.0)
	_lbl_meta.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_meta.add_theme_color_override("font_color", COLOR_INK_META)
	_lbl_meta.add_theme_font_size_override("font_size", 11)
	title_col.add_child(_lbl_meta)

	_btn_dismiss = _make_notebook_button("BtnDismiss", "\u00d7", "Dismiss explanation card (Esc)")
	_btn_dismiss.pressed.connect(dismiss_card)
	header_row.add_child(_btn_dismiss)

	main_vbox.add_child(_make_rule())

	# Scrollable card body so expanded drawers stay inside any viewport height
	_scroll = ScrollContainer.new()
	_scroll.name = "BodyScroll"
	_scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_scroll.vertical_scroll_mode = ScrollContainer.SCROLL_MODE_AUTO
	_scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	InspectorStyle.style_scrollbar(_scroll)
	main_vbox.add_child(_scroll)

	_body_vbox = VBoxContainer.new()
	_body_vbox.name = "BodyVBox"
	_body_vbox.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_body_vbox.add_theme_constant_override("separation", 6)
	_scroll.add_child(_body_vbox)

	# 2. Licensed caption (rendered strictly from caption_key + parameters)
	_lbl_caption = Label.new()
	_lbl_caption.name = "LblCaption"
	_lbl_caption.custom_minimum_size = Vector2(CARD_DEFAULT_WIDTH - 36.0, 0.0)
	_lbl_caption.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_caption.add_theme_color_override("font_color", COLOR_INK_PRIMARY)
	_lbl_caption.add_theme_font_size_override("font_size", 12)
	_body_vbox.add_child(_lbl_caption)

	# 3. Evidence chip row (weakest class in evidence_classes + Partial chip when absence non-empty)
	_chips_row = HFlowContainer.new()
	_chips_row.name = "ChipsRow"
	_chips_row.add_theme_constant_override("h_separation", 6)
	_chips_row.add_theme_constant_override("v_separation", 4)
	_body_vbox.add_child(_chips_row)

	# 4. Compact numbers block (2-5 rows, equal typographic weight, contrast >= 7:1)
	_numerals_panel = PanelContainer.new()
	_numerals_panel.name = "NumeralsPanel"
	var num_style := StyleBoxFlat.new()
	num_style.bg_color = COLOR_NUMERALS_BG
	num_style.border_color = COLOR_BORDER_RULE
	num_style.set_border_width_all(1)
	num_style.set_corner_radius_all(4)
	num_style.content_margin_left = 8
	num_style.content_margin_right = 8
	num_style.content_margin_top = 5
	num_style.content_margin_bottom = 5
	_numerals_panel.add_theme_stylebox_override("panel", num_style)
	_body_vbox.add_child(_numerals_panel)

	_numerals_box = VBoxContainer.new()
	_numerals_box.name = "NumeralsBox"
	_numerals_box.add_theme_constant_override("separation", 2)
	_numerals_panel.add_child(_numerals_box)

	# 5. Expandable "Show sources" link + "Lab" toggle
	_actions_row = HBoxContainer.new()
	_actions_row.name = "ActionsRow"
	_actions_row.add_theme_constant_override("separation", 6)
	_body_vbox.add_child(_actions_row)

	_btn_sources = _make_notebook_button("BtnSources", "Show sources (0)", "Expand receipt references")
	_btn_sources.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_sources.pressed.connect(toggle_sources)
	_actions_row.add_child(_btn_sources)

	_btn_lab = _make_notebook_button("BtnLab", "Lab view", "Expand raw probability table and provenance")
	_btn_lab.pressed.connect(toggle_lab)
	_actions_row.add_child(_btn_lab)

	# Expandable Sources drawer
	_sources_panel = PanelContainer.new()
	_sources_panel.name = "SourcesPanel"
	_sources_panel.visible = false
	var src_style := StyleBoxFlat.new()
	src_style.bg_color = COLOR_ABSENCE_BG
	src_style.border_color = COLOR_BORDER_RULE
	src_style.set_border_width_all(1)
	src_style.set_corner_radius_all(4)
	src_style.content_margin_left = 7
	src_style.content_margin_right = 7
	src_style.content_margin_top = 4
	src_style.content_margin_bottom = 4
	_sources_panel.add_theme_stylebox_override("panel", src_style)
	_body_vbox.add_child(_sources_panel)

	_sources_box = VBoxContainer.new()
	_sources_box.name = "SourcesBox"
	_sources_box.add_theme_constant_override("separation", 2)
	_sources_panel.add_child(_sources_box)

	# 6. Absence lines ("Not recorded: <what> — <why>", each entry on its own line)
	_absence_panel = PanelContainer.new()
	_absence_panel.name = "AbsencePanel"
	_absence_panel.visible = false
	var abs_style := StyleBoxFlat.new()
	abs_style.bg_color = COLOR_ABSENCE_BG
	abs_style.border_color = COLOR_CHIP_PARTIAL_BORDER
	abs_style.border_width_left = 3
	abs_style.border_width_top = 1
	abs_style.border_width_right = 1
	abs_style.border_width_bottom = 1
	abs_style.set_corner_radius_all(3)
	abs_style.content_margin_left = 7
	abs_style.content_margin_right = 7
	abs_style.content_margin_top = 4
	abs_style.content_margin_bottom = 4
	_absence_panel.add_theme_stylebox_override("panel", abs_style)
	_body_vbox.add_child(_absence_panel)

	_absence_box = VBoxContainer.new()
	_absence_box.name = "AbsenceBox"
	_absence_box.add_theme_constant_override("separation", 3)
	_absence_panel.add_child(_absence_box)

	# 7. Expandable Lab drawer (Mode 3 — anchored relative to card rect so it never overlaps the card)
	_lab_panel = PanelContainer.new()
	_lab_panel.name = "LabPanel"
	_lab_panel.visible = false
	_lab_panel.top_level = true
	var lab_style := StyleBoxFlat.new()
	lab_style.bg_color = COLOR_LAB_BG
	lab_style.border_color = COLOR_BORDER_WOOD
	lab_style.set_border_width_all(1)
	lab_style.set_corner_radius_all(4)
	lab_style.content_margin_left = 7
	lab_style.content_margin_right = 7
	lab_style.content_margin_top = 5
	lab_style.content_margin_bottom = 5
	_lab_panel.add_theme_stylebox_override("panel", lab_style)
	main_vbox.add_child(_lab_panel)

	_lab_box = VBoxContainer.new()
	_lab_box.name = "LabBox"
	_lab_box.add_theme_constant_override("separation", 2)
	_lab_panel.add_child(_lab_box)


func _make_rule() -> HSeparator:
	var hs := HSeparator.new()
	var line := StyleBoxLine.new()
	line.color = COLOR_BORDER_RULE
	line.thickness = 1
	hs.add_theme_stylebox_override("separator", line)
	return hs


func _make_notebook_button(p_name: String, p_text: String, p_tooltip: String) -> Button:
	var btn := Button.new()
	btn.name = p_name
	btn.text = p_text
	btn.tooltip_text = p_tooltip
	btn.focus_mode = Control.FOCUS_ALL
	InspectorStyle.style_button(btn, false)
	return btn


func set_reduced_motion(enabled: bool) -> void:
	reduced_motion = enabled
	if _active_tween and _active_tween.is_valid():
		_active_tween.kill()
		_active_tween = null
	scale = Vector2.ONE


func set_font_scale(p_scale: float) -> void:
	font_scale = clampf(p_scale, 0.85, 1.45)
	if not _event.is_empty():
		render_event(_event)


func show_card(with_fade: bool = true) -> void:
	if _active_tween and _active_tween.is_valid():
		_active_tween.kill()
		_active_tween = null
	scale = Vector2.ONE
	visible = true
	if not with_fade:
		modulate.a = 1.0
		_last_transition_kind = "instant"
		_last_transition_duration = 0.0
		return
	var dur: float = 0.08 if reduced_motion else 0.12
	dur = minf(dur, REDUCED_MOTION_FADE_MAX_SEC)
	_last_transition_kind = "fade"
	_last_transition_duration = dur
	if is_inside_tree():
		modulate.a = 0.0
		_active_tween = create_tween()
		_active_tween.tween_property(self, "modulate:a", 1.0, dur)
	else:
		modulate.a = 1.0


func dismiss_card() -> void:
	if _active_tween and _active_tween.is_valid():
		_active_tween.kill()
		_active_tween = null
	scale = Vector2.ONE
	visible = false
	modulate.a = 1.0
	_last_transition_kind = "instant"
	_last_transition_duration = 0.0
	if has_focus():
		release_focus()
	dismissed.emit(str(_event.get("event_id", "")))


func toggle_sources() -> void:
	is_sources_expanded = not is_sources_expanded
	_sources_panel.visible = is_sources_expanded and not _rendered_source_lines.is_empty()
	_update_action_button_labels()
	place_card_avoiding(_last_anchor_screen, _last_creature_rect, _last_viewport_rect, _last_avoid_rects)
	sources_toggled.emit(is_sources_expanded)


func toggle_lab() -> void:
	is_lab_expanded = not is_lab_expanded
	_lab_panel.visible = is_lab_expanded and not _rendered_lab_lines.is_empty()
	_update_action_button_labels()
	place_card_avoiding(_last_anchor_screen, _last_creature_rect, _last_viewport_rect, _last_avoid_rects)
	lab_toggled.emit(is_lab_expanded)


func _unhandled_input(event: InputEvent) -> void:
	if not visible:
		return
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_ESCAPE:
			dismiss_card()
			var vp := get_viewport()
			if vp:
				vp.set_input_as_handled()


func _sync_scroll_bounds(max_avail_h: float) -> void:
	if _scroll == null or _body_vbox == null:
		return
	var header_h := 56.0
	if _lbl_title != null and _lbl_meta != null:
		header_h = maxf(48.0, _lbl_title.get_combined_minimum_size().y + _lbl_meta.get_combined_minimum_size().y + 38.0)
	var body_min_h := _body_vbox.get_combined_minimum_size().y
	var max_scroll_h := maxf(100.0, max_avail_h - header_h)
	_scroll.custom_minimum_size = Vector2(0.0, clampf(body_min_h, 64.0, max_scroll_h))


func _rect_overlap_area(a: Rect2, b: Rect2) -> float:
	if not a.intersects(b):
		return 0.0
	var inter := a.intersection(b)
	return maxf(0.0, inter.size.x) * maxf(0.0, inter.size.y)


# Places the card near `anchor_screen` while strictly avoiding `creature_rect`
# and any UI control rectangles in `avoid_rects`, clamped inside `viewport_rect`.
func place_card_avoiding(
	anchor_screen: Vector2,
	creature_rect: Rect2,
	viewport_rect: Rect2 = Rect2(0, 0, 1280, 720),
	avoid_rects: Array = []
) -> Rect2:
	_last_anchor_screen = anchor_screen
	_last_creature_rect = creature_rect
	_last_viewport_rect = viewport_rect
	_last_avoid_rects = avoid_rects.duplicate()

	var card_w := clampf(size.x if size.x >= CARD_MIN_WIDTH else CARD_DEFAULT_WIDTH, CARD_MIN_WIDTH, CARD_MAX_WIDTH)
	var top_safe := 36.0
	var max_avail_h := maxf(180.0, viewport_rect.size.y - top_safe - 16.0)
	_sync_scroll_bounds(max_avail_h)
	var min_sz := get_combined_minimum_size()
	var card_h := clampf(maxf(min_sz.y, 180.0), 180.0, max_avail_h)
	var card_sz := Vector2(card_w, card_h)

	var margin := 14.0
	var padded_creature := creature_rect.grow(12.0)

	var candidates: Array[Vector2] = [
		Vector2(padded_creature.end.x + margin, anchor_screen.y - card_sz.y * 0.35),
		Vector2(padded_creature.position.x - card_sz.x - margin, anchor_screen.y - card_sz.y * 0.35),
		Vector2(anchor_screen.x - card_sz.x * 0.5, padded_creature.position.y - card_sz.y - margin),
		Vector2(anchor_screen.x - card_sz.x * 0.5, padded_creature.end.y + margin),
		Vector2(viewport_rect.size.x - card_sz.x - 84.0, top_safe + 8.0),
		Vector2(312.0, top_safe + 8.0),
		Vector2(312.0, viewport_rect.size.y - card_sz.y - 16.0),
		Vector2(viewport_rect.size.x - card_sz.x - 84.0, viewport_rect.size.y - card_sz.y - 16.0),
		Vector2(viewport_rect.size.x * 0.5 - card_sz.x * 0.5, top_safe + 8.0),
	]

	var chosen_pos := Vector2(
		clampf(candidates[0].x, 12.0, maxf(12.0, viewport_rect.size.x - card_sz.x - 12.0)),
		clampf(candidates[0].y, top_safe, maxf(top_safe, viewport_rect.size.y - card_sz.y - 12.0))
	)
	var best_score: float = INF
	for cand in candidates:
		var clamped := Vector2(
			clampf(cand.x, 12.0, maxf(12.0, viewport_rect.size.x - card_sz.x - 12.0)),
			clampf(cand.y, top_safe, maxf(top_safe, viewport_rect.size.y - card_sz.y - 12.0))
		)
		var rect := Rect2(clamped, card_sz)
		var overlap_score: float = _rect_overlap_area(rect, padded_creature)
		for av in avoid_rects:
			if av is Rect2:
				overlap_score += _rect_overlap_area(rect, av) * 10.0
		if overlap_score == 0.0:
			chosen_pos = clamped
			break
		if overlap_score < best_score:
			best_score = overlap_score
			chosen_pos = clamped

	position = chosen_pos
	size = card_sz
	place_ambient_mark(anchor_screen, viewport_rect)
	_place_lab_panel_relative_to_card(viewport_rect)
	return Rect2(position, size)


# Places the Mode 1 ambient mark badge above `creature_anchor` and clamps it inside `viewport_rect`.
# Shrinks font size if needed so the measured text width always fits inside the bubble's inner width.
func place_ambient_mark(
	creature_anchor: Vector2,
	viewport_rect: Rect2 = Rect2(0, 0, 1280, 720),
	max_bubble_width: float = AMBIENT_MAX_BUBBLE_WIDTH
) -> Rect2:
	if get_ambient_glyph() == "none" or _lbl_ambient == null or _lbl_ambient.text.is_empty():
		_ambient_rect = Rect2(creature_anchor, Vector2.ZERO)
		return _ambient_rect
	var max_inner_w := maxf(60.0, max_bubble_width - AMBIENT_H_PADDING)
	var fnt: Font = _lbl_ambient.get_theme_default_font()
	var chosen_fsz := int(round(11.0 * font_scale))
	var text_w := 0.0
	while chosen_fsz >= 7:
		if fnt != null:
			text_w = fnt.get_string_size(_lbl_ambient.text, HORIZONTAL_ALIGNMENT_LEFT, -1, chosen_fsz).x
		else:
			text_w = float(_lbl_ambient.text.length()) * float(chosen_fsz) * 0.6
		if text_w <= max_inner_w or chosen_fsz == 7:
			break
		chosen_fsz -= 1
	_ambient_font_size = chosen_fsz
	_lbl_ambient.add_theme_font_size_override("font_size", _ambient_font_size)

	var pill_w := clampf(text_w + AMBIENT_H_PADDING, 84.0, max_bubble_width)
	var pill_h := 24.0
	var raw_x := creature_anchor.x - pill_w * 0.5
	var raw_y := creature_anchor.y - 74.0 - pill_h * 0.5
	var clamped_x := clampf(raw_x, 12.0, maxf(12.0, viewport_rect.size.x - pill_w - 12.0))
	var clamped_y := clampf(raw_y, 36.0, maxf(36.0, viewport_rect.size.y - pill_h - 12.0))
	_lbl_ambient.custom_minimum_size = Vector2(text_w + 8.0, pill_h)
	_lbl_ambient.size = Vector2(text_w + 8.0, pill_h)
	_ambient_rect = Rect2(Vector2(clamped_x, clamped_y), Vector2(pill_w, pill_h))
	return _ambient_rect


# Anchors the Mode 3 Lab panel relative to the card's actual rect (`Rect2(position, size)`):
# prefers below the card with an 8 px gap when vertical space permits, otherwise to the right
# or left of the card with a 12 px gap so it never intersects `get_card_rect()`.
func _place_lab_panel_relative_to_card(viewport_rect: Rect2 = Rect2(0, 0, 1280, 720)) -> Rect2:
	if _lab_panel == null or not _lab_panel.visible:
		_lab_panel_rect = Rect2(position, Vector2.ZERO)
		return _lab_panel_rect
	var card_rect := Rect2(position, size)
	var min_lab := _lab_panel.get_combined_minimum_size()
	var lab_w := clampf(maxf(min_lab.x, get_lab_inner_width() + 16.0), 200.0, size.x)
	var lab_h := maxf(min_lab.y, float(_rendered_lab_lines.size()) * 14.0 + 12.0)
	var gap := 10.0

	var cand_below := Vector2(
		clampf(card_rect.position.x, 12.0, maxf(12.0, viewport_rect.size.x - lab_w - 12.0)),
		card_rect.end.y + gap
	)
	var cand_right := Vector2(
		card_rect.end.x + gap,
		clampf(card_rect.end.y - lab_h, 36.0, maxf(36.0, viewport_rect.size.y - lab_h - 12.0))
	)
	var cand_left := Vector2(
		card_rect.position.x - lab_w - gap,
		clampf(card_rect.end.y - lab_h, 36.0, maxf(36.0, viewport_rect.size.y - lab_h - 12.0))
	)

	var cand_above := Vector2(
		clampf(card_rect.position.x, 12.0, maxf(12.0, viewport_rect.size.x - lab_w - 12.0)),
		card_rect.position.y - lab_h - gap
	)

	var chosen := cand_right
	var best_fallback := Vector2.ZERO
	var has_fallback := false
	for c in [cand_below, cand_left, cand_right, cand_above]:
		var r := Rect2(c, Vector2(lab_w, lab_h))
		if not viewport_rect.encloses(r) or r.intersects(card_rect):
			continue
		if not has_fallback:
			best_fallback = c
			has_fallback = true
		var hits_ui := false
		for av in _last_avoid_rects:
			if av is Rect2 and r.intersects(av):
				hits_ui = true
				break
		if not hits_ui:
			chosen = c
			has_fallback = false
			break
	if has_fallback:
		chosen = best_fallback

	_lab_panel.position = chosen
	_lab_panel.size = Vector2(lab_w, lab_h)
	_lab_panel_rect = Rect2(chosen, Vector2(lab_w, lab_h))
	return _lab_panel_rect


# Resolves the weakest evidence class in `ev_classes` according to EVIDENCE_WEAKNESS_RANK.
static func resolve_weakest_evidence_class(ev_classes: Array) -> String:
	if ev_classes.is_empty():
		return "hypothesis_unknown"
	var weakest := str(ev_classes[0])
	var weakest_rank := int(EVIDENCE_WEAKNESS_RANK.get(weakest, 5))
	for item in ev_classes:
		var c := str(item)
		var r := int(EVIDENCE_WEAKNESS_RANK.get(c, 5))
		if r > weakest_rank:
			weakest_rank = r
			weakest = c
	return weakest


# Uniform ambient mark rule: returns `"none"` for quiet events, and `UNIFORM_AMBIENT_GLYPH`
# (`"notebook_pin"`) for every other event. Never varies by entity type or domain.
static func get_uniform_ambient_glyph_for_event(event: Dictionary) -> String:
	if str(event.get("severity", "")) == "quiet":
		return "none"
	return UNIFORM_AMBIENT_GLYPH


# Resolves the recorded actor display name from `actor_name` or `parameters.actor_label`,
# falling back to `actor_id`. Never returns an invented name not present in the record.
static func resolve_actor_label(event: Dictionary) -> String:
	var direct_name := str(event.get("actor_name", "")).strip_edges()
	if not direct_name.is_empty() and direct_name != "<null>":
		return direct_name
	var params = event.get("parameters", {})
	if params is Dictionary:
		var param_label := str((params as Dictionary).get("actor_label", "")).strip_edges()
		if not param_label.is_empty() and param_label != "<null>":
			return param_label
	return str(event.get("actor_id", "")).strip_edges()


# Sets the runtime key registry loaded from `doc["keys"]` in `explanation_events.json`.
func set_key_registry(keys: Dictionary) -> void:
	_key_registry = keys.duplicate(true)


# Loads `doc["keys"]` from a parsed `explanation_events.json` document dictionary.
func load_key_registry_from_document(doc: Dictionary) -> Dictionary:
	var k = doc.get("keys", {})
	if k is Dictionary:
		_key_registry = (k as Dictionary).duplicate(true)
	return _key_registry.duplicate(true)


# Resolves the document path: the packaged in-tree copy first (it exists inside an
# exported build), then the repository artefact for running from source.
static func resolve_explanation_events_path() -> String:
	if FileAccess.file_exists(PACKAGED_EXPLANATION_EVENTS_PATH):
		return PACKAGED_EXPLANATION_EVENTS_PATH
	return DEFAULT_EXPLANATION_EVENTS_PATH


# Loads `doc["keys"]` at runtime from `explanation_events.json`.
# `FileAccess` accepts both `res://` (packaged/exported) and filesystem paths.
func load_key_registry_from_file(path: String = "") -> Dictionary:
	var use_path := path if not path.is_empty() else resolve_explanation_events_path()
	if not FileAccess.file_exists(use_path):
		return _key_registry.duplicate(true)
	var raw_text := FileAccess.get_file_as_string(use_path)
	var parsed = JSON.parse_string(raw_text)
	if parsed is Dictionary:
		return load_key_registry_from_document(parsed as Dictionary)
	return _key_registry.duplicate(true)


func get_key_registry() -> Dictionary:
	return _key_registry.duplicate(true)


# Renders a `title_key` or `caption_key` using the runtime `keys` dictionary from `explanation_events.json`.
static func format_from_keys(keys: Dictionary, template_key: String, params: Dictionary) -> String:
	var template := str(keys.get(template_key, ""))
	return _interpolate_template_static(template, params)


# Renders an assembled ExplanationEvent v1 dictionary from `explanation_events.json`.
# Uses `keys` if provided, or `_key_registry` loaded from `doc["keys"]` at runtime.
func render_event(event: Dictionary, keys: Dictionary = {}) -> void:
	if not keys.is_empty():
		_key_registry = keys.duplicate(true)
	elif _key_registry.is_empty():
		load_key_registry_from_file()

	_event = _sanitize_utterances(event.duplicate(true))
	_rendered_chips.clear()
	_rendered_numeral_lines.clear()
	_rendered_numeral_font_sizes.clear()
	_rendered_source_lines.clear()
	_rendered_absence_lines.clear()
	_rendered_lab_lines.clear()

	var title_key := str(_event.get("title_key", ""))
	var caption_key := str(_event.get("caption_key", ""))
	var params: Dictionary = _event.get("parameters", {}) if _event.get("parameters") is Dictionary else {}

	# 1. Title rendered strictly from runtime doc["keys"][title_key] + parameters (no free-text titles)
	var rendered_title := format_from_keys(_key_registry, title_key, params)
	_lbl_title.text = rendered_title
	_lbl_title.add_theme_font_size_override("font_size", int(round(14.0 * font_scale)))

	# Metadata line (actor_name/actor_id · epoch · tick · sim_time; never an invented name)
	var actor_id_str := str(_event.get("actor_id", "")).strip_edges()
	var actor_label_str := resolve_actor_label(_event)
	var actor_str := actor_id_str
	if not actor_label_str.is_empty() and actor_label_str != actor_id_str and not actor_id_str.is_empty():
		actor_str = "%s (%s)" % [actor_label_str, actor_id_str]
	elif not actor_label_str.is_empty():
		actor_str = actor_label_str
	var epoch_val = _event.get("timeline_epoch", null)
	var tick_val = _event.get("tick", null)
	var sim_val = _event.get("sim_time", null)
	var meta_parts: Array[String] = []
	if not actor_str.is_empty():
		meta_parts.append(actor_str)
	if epoch_val is int or epoch_val is float:
		meta_parts.append("epoch %d" % int(epoch_val))
	if tick_val is int or tick_val is float:
		meta_parts.append("tick %d" % int(tick_val))
	if sim_val is float or sim_val is int:
		meta_parts.append("%.1fs" % float(sim_val))
	_lbl_meta.text = " \u00b7 ".join(meta_parts)
	_lbl_meta.visible = not meta_parts.is_empty()
	_lbl_meta.add_theme_font_size_override("font_size", int(round(11.0 * font_scale)))

	# Ambient one-liner (from title_key; empty on quiet ticks)
	_lbl_ambient.add_theme_font_size_override("font_size", int(round(11.0 * font_scale)))
	if str(_event.get("severity", "")) == "quiet":
		_lbl_ambient.text = ""
	else:
		_lbl_ambient.text = rendered_title
	place_ambient_mark(_last_anchor_screen, _last_viewport_rect)

	# 2. Licensed caption rendered strictly from runtime doc["keys"][caption_key] + parameters
	_lbl_caption.text = format_from_keys(_key_registry, caption_key, params)
	_lbl_caption.add_theme_font_size_override("font_size", int(round(12.0 * font_scale)))

	# 3. Evidence chips:
	#    - Primary chip: WEAKEST class present in `evidence_classes`
	#    - Second chip: `partial` ("Partial / not recorded", glyph `half_eye`) whenever `absence` is non-empty
	for child in _chips_row.get_children():
		child.free()
	var ev_classes: Array = _event.get("evidence_classes", []) if _event.get("evidence_classes") is Array else []
	var weakest_class := resolve_weakest_evidence_class(ev_classes)
	_add_evidence_chip(weakest_class)

	var abs_list: Array = _event.get("absence", []) if _event.get("absence") is Array else []
	if not abs_list.is_empty():
		_add_evidence_chip("partial")

	# 4. Compact numerals block (equal typographic weight, no hero number, no growth bar/up-arrow)
	for child in _numerals_box.get_children():
		child.free()
	var num_rows: Array[String] = _build_numerals_from_event(_event)
	var uniform_num_font_size := int(round(float(BASE_NUMERAL_FONT_SIZE) * font_scale))
	for line_str in num_rows:
		_rendered_numeral_lines.append(line_str)
		_rendered_numeral_font_sizes.append(uniform_num_font_size)
		var l := Label.new()
		l.text = line_str
		l.custom_minimum_size = Vector2(CARD_DEFAULT_WIDTH - 44.0, 0.0)
		l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		l.add_theme_color_override("font_color", COLOR_INK_NUMERALS)
		l.add_theme_font_size_override("font_size", uniform_num_font_size)
		_numerals_box.add_child(l)
	_numerals_panel.visible = not _rendered_numeral_lines.is_empty()

	# 5. Source references list
	for child in _sources_box.get_children():
		child.free()
	var src_refs: Array = _event.get("source_refs", []) if _event.get("source_refs") is Array else []
	for ref in src_refs:
		var line_s := _format_source_ref(ref)
		_rendered_source_lines.append(line_s)
		var sl := Label.new()
		sl.text = "\u2022 " + line_s
		sl.custom_minimum_size = Vector2(CARD_DEFAULT_WIDTH - 44.0, 0.0)
		sl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		sl.add_theme_color_override("font_color", COLOR_INK_META)
		sl.add_theme_font_size_override("font_size", int(round(10.0 * font_scale)))
		_sources_box.add_child(sl)
	_sources_panel.visible = is_sources_expanded and not _rendered_source_lines.is_empty()

	# 6. Absence lines (each `absence` entry as its own line: "Not recorded: <what> — <why>")
	for child in _absence_box.get_children():
		child.free()
	for entry in abs_list:
		if entry is Dictionary:
			var what_s := str(entry.get("what", "")).strip_edges()
			var why_s := str(entry.get("why", "")).strip_edges()
			var abs_line := ""
			if not what_s.is_empty() and not why_s.is_empty():
				abs_line = "Not recorded: %s \u2014 %s" % [what_s, why_s]
			elif not what_s.is_empty():
				abs_line = "Not recorded: %s" % what_s
			if not abs_line.is_empty():
				_rendered_absence_lines.append(abs_line)
				var al := Label.new()
				al.text = abs_line
				al.custom_minimum_size = Vector2(CARD_DEFAULT_WIDTH - 42.0, 0.0)
				al.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
				al.add_theme_color_override("font_color", COLOR_INK_META)
				al.add_theme_font_size_override("font_size", int(round(11.0 * font_scale)))
				_absence_box.add_child(al)
	_absence_panel.visible = not _rendered_absence_lines.is_empty()

	# 7. Lab expansion rows (Mode 3) — each line wrapped to fit inside get_lab_inner_width()
	for child in _lab_box.get_children():
		child.free()
	var lab_font_sz := int(round(10.0 * font_scale))
	var max_lab_px := get_lab_inner_width()
	var raw_lab_rows: Array[String] = _build_lab_rows_from_event(_event)
	for raw_l in raw_lab_rows:
		var wrapped_lines: Array[String] = _wrap_line_to_pixel_width(raw_l, max_lab_px, lab_font_sz)
		for l_str in wrapped_lines:
			_rendered_lab_lines.append(l_str)
			var ll := Label.new()
			ll.text = l_str
			ll.custom_minimum_size = Vector2(max_lab_px, 0.0)
			ll.autowrap_mode = TextServer.AUTOWRAP_OFF
			ll.clip_text = false
			ll.text_overrun_behavior = TextServer.OVERRUN_NO_TRIMMING
			ll.add_theme_color_override("font_color", COLOR_INK_NUMERALS)
			ll.add_theme_font_size_override("font_size", lab_font_sz)
			_lab_box.add_child(ll)
	_lab_panel.visible = is_lab_expanded and not _rendered_lab_lines.is_empty()

	_update_action_button_labels()
	show_card(false)


func _add_evidence_chip(ev_class: String) -> void:
	var glyph := str(EVIDENCE_GLYPHS.get(ev_class, "question"))
	var label := str(EVIDENCE_LABELS.get(ev_class, ev_class))
	var chip := EvidenceChip.new(ev_class, glyph, label, font_scale)
	_chips_row.add_child(chip)
	_rendered_chips.append({
		"evidence_class": ev_class,
		"glyph": glyph,
		"label": label,
		"text": chip._lbl_node.text,
	})


func _sanitize_utterances(d: Dictionary) -> Dictionary:
	for k in FORBIDDEN_UTTERANCE_KEYS:
		d.erase(k)
	if d.get("parameters") is Dictionary:
		for k in FORBIDDEN_UTTERANCE_KEYS:
			d["parameters"].erase(k)
	if d.get("provenance") is Dictionary:
		for k in FORBIDDEN_UTTERANCE_KEYS:
			d["provenance"].erase(k)
	return d


# Builds the compact 2-5 row numerals block strictly from the assembled ExplanationEvent dict.
# Enforces:
#  - equal typographic weight for raw and post-mask;
#  - no hero number, no growth bar, no up-arrow;
#  - when |post_eat - raw_eat| > 0.15, the masked-out top raw verb is on the SAME line;
#  - neutral archival engram row (identical styling for successes and rejections).
# Builds the compact 2-5 row numerals block strictly from the assembled event's
# `parameters` -- the fields the verifier binds to recorded evidence. No display
# field bypasses that mechanism: this function never reads a `numerals` array,
# and it never substitutes a default for a missing parameter. When the field
# backing a clause is absent, that clause is not printed and the event's
# `absence` list carries the reason. Nothing here may print a number that the
# record does not contain.
func _build_numerals_from_event(ev: Dictionary) -> Array[String]:
	var rows: Array[String] = []
	var params: Dictionary = ev.get("parameters", {}) if ev.get("parameters") is Dictionary else {}
	var ev_kind := str(ev.get("event_kind", ""))
	var prop = ev.get("proposed_action", null)
	var exec_a = ev.get("executed_action", null)
	var status_str := str(ev.get("action_status", ""))
	var source_str := str(ev.get("execution_source", ""))

	# 1. Probability row (only the parts whose fields exist)
	if params.has("raw_eat") and params.has("post_eat") and params.has("raw_approach") and params.has("post_approach"):
		var raw_eat := float(params["raw_eat"])
		var post_eat := float(params["post_eat"])
		var raw_app := float(params["raw_approach"])
		var post_app := float(params["post_approach"])
		if absf(post_eat - raw_eat) > 0.15:
			# Masked-out top raw verb MUST be on the same line when |post - raw| > 0.15
			rows.append(
				"raw APPROACH %.4f \u2192 masked %.4f \u00b7 raw EAT %.4f \u2192 post-mask %.4f" % [
					raw_app, post_app, raw_eat, post_eat
				]
			)
		else:
			rows.append("raw EAT %.4f \u2192 post-mask %.4f" % [raw_eat, post_eat])
	elif params.has("post_wait"):
		var prob_parts: Array[String] = ["post-mask WAIT %s" % _py_num(params["post_wait"])]
		if params.has("mask_equal"):
			prob_parts.append("post-mask equals raw: %s" % _bool_str(params["mask_equal"]))
		if params.has("exploration"):
			prob_parts.append("exploration_fired: %s" % _bool_str(params["exploration"]))
		rows.append(" \u00b7 ".join(prob_parts))

	# 2. Proposal / execution / care row
	if ev_kind == "care_hand_feed":
		var care_parts: Array[String] = []
		if params.has("energy_before") and params.has("energy_after"):
			care_parts.append("energy %s \u2192 %s" % [_py_num(params["energy_before"]), _py_num(params["energy_after"])])
		if params.has("hunger_before") and params.has("hunger_after"):
			care_parts.append("hunger %s \u2192 %s" % [_py_num(params["hunger_before"]), _py_num(params["hunger_after"])])
		if params.has("nutrition"):
			care_parts.append("nutrition %s" % _py_num(params["nutrition"]))
		if not care_parts.is_empty():
			rows.append(" \u00b7 ".join(care_parts))
		var care_meta: Array[String] = []
		if params.has("entity_id"):
			care_meta.append("entity: %s" % str(params["entity_id"]))
		if params.has("decisions_before") and params.has("decisions_after"):
			care_meta.append("decision rows: %s \u2192 %s" % [
				_py_num(params["decisions_before"]), _py_num(params["decisions_after"])
			])
			if params.has("decisions_unchanged"):
				care_meta.append("unchanged: %s" % _bool_str(params["decisions_unchanged"]))
		elif params.has("decisions_before"):
			care_meta.append("decision rows: %s" % _py_num(params["decisions_before"]))
		if not care_meta.is_empty():
			rows.append(" \u00b7 ".join(care_meta))
	elif ev_kind == "body_gate_fired":
		var prop_parts: Array[String] = []
		if params.has("proposed_verb"):
			prop_parts.append("proposed: %s" % str(params["proposed_verb"]))
		if params.has("proposed_target"):
			prop_parts.append("on %s" % str(params["proposed_target"]))
		if not prop_parts.is_empty():
			rows.append(" ".join(prop_parts))
		var gate_parts: Array[String] = []
		if params.has("gate"):
			if params.has("gate_active"):
				gate_parts.append("body_gate %s active: %s" % [str(params["gate"]), _bool_str(params["gate_active"])])
			else:
				gate_parts.append("body_gate: %s" % str(params["gate"]))
		if not status_str.is_empty():
			gate_parts.append("status: %s" % status_str)
		if not source_str.is_empty():
			gate_parts.append("source: %s" % source_str)
		if not gate_parts.is_empty():
			rows.append(" \u00b7 ".join(gate_parts))
		var after_parts: Array[String] = []
		if params.has("energy_after"):
			after_parts.append("energy after step: %s" % _py_num(params["energy_after"]))
		if params.has("memory_written"):
			after_parts.append("memory_written: %s" % _value_or_none(params["memory_written"]))
		if not after_parts.is_empty():
			rows.append(" \u00b7 ".join(after_parts))
	elif ev_kind == "action_quiet":
		var quiet_parts: Array[String] = []
		if prop is Dictionary and params.has("proposed_verb"):
			quiet_parts.append("proposed: %s" % str(params["proposed_verb"]))
		elif prop is Dictionary:
			quiet_parts.append("proposed: %s" % str(prop.get("verb", "")))
		if exec_a is Dictionary:
			quiet_parts.append("executed: %s" % str(exec_a.get("verb", "")))
		if not status_str.is_empty():
			quiet_parts.append("status: %s" % status_str)
		if not source_str.is_empty():
			quiet_parts.append("source: %s" % source_str)
		if not quiet_parts.is_empty():
			rows.append(" \u00b7 ".join(quiet_parts))
		var quiet_state: Array[String] = []
		if params.has("target"):
			quiet_state.append("target: %s" % _value_or_none(params["target"]))
		if params.has("memory_written"):
			quiet_state.append("memory_written: %s" % _value_or_none(params["memory_written"]))
		if not quiet_state.is_empty():
			rows.append(" \u00b7 ".join(quiet_state))
	elif ev_kind == "action_rejected":
		var rej_parts: Array[String] = []
		if prop is Dictionary:
			rej_parts.append("proposed: %s" % str(prop.get("verb", "")))
		if params.has("cue"):
			rej_parts.append("on %s" % str(params["cue"]))
		if params.has("distance"):
			rej_parts.append("(distance %s)" % _py_num(params["distance"]))
		if not rej_parts.is_empty():
			rows.append(" ".join(rej_parts))
		var rej_exec: Array[String] = []
		if exec_a is Dictionary:
			rej_exec.append("executed: %s" % str(exec_a.get("verb", "")))
		if params.has("status"):
			rej_exec.append("validator status: %s (simulator world truth)" % str(params["status"]))
		if not rej_exec.is_empty():
			rows.append(" \u00b7 ".join(rej_exec))
	elif ev_kind == "garden_plant_inspect":
		var plant_parts: Array[String] = []
		if params.has("entity_id"):
			plant_parts.append("entity: %s" % str(params["entity_id"]))
		if params.has("species"):
			plant_parts.append("species: %s" % str(params["species"]))
		if not plant_parts.is_empty():
			rows.append(" \u00b7 ".join(plant_parts))
		rows.append("organism_can_perceive_ripeness: false \u00b7 state unknown to the creature")
	else:
		if exec_a is Dictionary:
			var dist_part := (" \u00b7 distance %s" % _py_num(params["distance"])) if params.has("distance") else ""
			rows.append(
				"executed: %s on %s%s \u00b7 status %s (%s)" % [
					str(exec_a.get("verb", "")),
					str(params.get("cue", exec_a.get("target_id", ""))),
					dist_part,
					status_str,
					source_str,
				]
			)

	# 3. Physiological deltas row (only when both fields exist)
	if params.has("d_energy") and params.has("d_hunger"):
		var reward_str := (" \u00b7 reward %s" % _py_num(params["reward"])) if params.has("reward") else ""
		rows.append(
			"energy %s \u00b7 hunger %s%s" % [
				_py_num(params["d_energy"], true),
				_py_num(params["d_hunger"], true),
				reward_str,
			]
		)

	# 4. Neutral archival engram row (identical styling for meals and rejections)
	if params.has("engram_id") and str(params["engram_id"]) != "":
		var eng_id := str(params["engram_id"])
		var cue_label := str(params.get("engram_cue", params.get("cue", "")))
		if not cue_label.is_empty():
			rows.append("engram %s \u00b7 cue \"%s\"" % [eng_id, cue_label])
		else:
			rows.append("engram %s" % eng_id)

	return rows


func _bool_str(v: Variant) -> String:
	return "true" if bool(v) else "false"


func _value_or_none(v: Variant) -> String:
	return "none" if v == null else str(v)


func _build_lab_rows_from_event(ev: Dictionary) -> Array[String]:
	var rows: Array[String] = []
	var prov: Dictionary = ev.get("provenance", {}) if ev.get("provenance") is Dictionary else {}
	var params: Dictionary = ev.get("parameters", {}) if ev.get("parameters") is Dictionary else {}

	rows.append(
		"event_id: %s \u00b7 domain: %s \u00b7 severity: %s" % [
			str(ev.get("event_id", "")),
			str(ev.get("domain", "")),
			str(ev.get("severity", "")),
		]
	)
	if params.has("raw_approach") or params.has("raw_eat") or params.has("post_wait"):
		var parts: Array[String] = []
		for k in ["raw_approach", "post_approach", "raw_eat", "post_eat", "post_wait"]:
			if params.has(k):
				parts.append("%s=%s" % [k, _py_num(params[k])])
		rows.append("probs: " + " \u00b7 ".join(parts))

	var changes: Array = ev.get("observed_changes", []) if ev.get("observed_changes") is Array else []
	for ch in changes:
		if ch is Dictionary:
			var f_name := str(ch.get("field", ""))
			if ch.get("delta") != null:
				rows.append("change %s: delta %s (%s)" % [f_name, _py_num(ch.get("delta"), true), str(ch.get("units", ""))])
			elif ch.get("before") == null:
				rows.append("change %s: after=%s (%s)" % [f_name, _py_num(ch.get("after")), str(ch.get("units", ""))])
			else:
				rows.append(
					"change %s: %s \u2192 %s (%s)" % [
						f_name,
						_py_num(ch.get("before")),
						_py_num(ch.get("after")),
						str(ch.get("units", "")),
					]
				)

	# Provenance is printed from the record only: an absent field is named as
	# absent rather than replaced by a plausible default (the card may not print
	# "mvp-0.11" for an event whose provenance does not say so).
	var prov_parts: Array[String] = []
	for prov_key in ["checkpoint_id", "care_profile", "environment_profile"]:
		if prov.has(prov_key) and not str(prov[prov_key]).is_empty():
			prov_parts.append(str(prov[prov_key]))
	if prov.has("fixture_case") and prov.has("session_id"):
		prov_parts.append("%s @ %s" % [str(prov["fixture_case"]), str(prov["session_id"])])
	if prov_parts.is_empty():
		rows.append("provenance: not recorded")
	else:
		rows.append("provenance: " + " \u00b7 ".join(prov_parts))
	return rows


func _format_source_ref(ref: Variant) -> String:
	if not (ref is Dictionary):
		return str(ref)
	var d: Dictionary = ref
	var src_name := str(d.get("source", "source"))
	var fpath := str(d.get("field_path", ""))
	var extra: Array[String] = []
	if d.get("actor_id") != null:
		extra.append(str(d.get("actor_id")))
	if d.get("timeline_epoch") != null:
		extra.append("epoch %d" % int(d.get("timeline_epoch")))
	if d.get("decision_tick") != null:
		extra.append("tick %d" % int(d.get("decision_tick")))
	if d.get("engram_id") != null:
		extra.append(str(d.get("engram_id")))
	if d.get("entity_id") != null:
		extra.append(str(d.get("entity_id")))
	if d.get("care_seq") != null:
		extra.append("care_seq %s" % str(d.get("care_seq")))
	var out := src_name
	if not fpath.is_empty():
		out += "." + fpath
	if not extra.is_empty():
		out += " (" + ", ".join(extra) + ")"
	return out


func _update_action_button_labels() -> void:
	if _btn_sources:
		var prefix := "Hide sources" if is_sources_expanded else "Show sources"
		_btn_sources.text = "%s (%d)" % [prefix, _rendered_source_lines.size()]
	if _btn_lab:
		_btn_lab.text = "Hide lab" if is_lab_expanded else "Lab view"
		_btn_lab.visible = not _rendered_lab_lines.is_empty()


# Formats a parameter value identically to Python's `str.format` (`{key}` and `{key:+}`).
static func _py_num(val: Variant, force_sign: bool = false) -> String:
	if val is int:
		var iv: int = val
		return ("+%d" % iv) if (force_sign and iv >= 0) else ("%d" % iv)
	if val is float:
		var fv: float = val
		# Check if integer-valued float in JSON (e.g. 0.0 vs 30):
		# Note: in explanation_events.json, `decisions` is 30, while `0.0` is a float for energy/post_approach.
		var s := str(fv)
		if not s.contains(".") and not s.contains("e"):
			s += ".0"
		if force_sign and fv >= 0.0 and not s.begins_with("+"):
			s = "+" + s
		return s
	return str(val)


static func _interpolate_template_static(template: String, params: Dictionary) -> String:
	var out := template
	for k in params.keys():
		var key_str := str(k)
		var val = params[k]
		# Integer-valued parameter `decisions` formats without `.0`
		var plain_str := ""
		if key_str == "decisions" and (val is int or val is float):
			plain_str = "%d" % int(val)
		elif val is float or val is int:
			plain_str = _py_num(val, false)
		else:
			plain_str = str(val)
		var signed_str := _py_num(val, true)
		out = out.replace("{" + key_str + ":+}", signed_str)
		out = out.replace("{" + key_str + "}", plain_str)
	return out


func _interpolate_template(template: String, params: Dictionary) -> String:
	return _interpolate_template_static(template, params)


# --- Public Inspection Accessors (used by explanation_card_tests.gd) ---

func get_title_text() -> String:
	return _lbl_title.text if _lbl_title else ""


func get_meta_text() -> String:
	return _lbl_meta.text if _lbl_meta else ""


func get_ambient_text() -> String:
	return _lbl_ambient.text if _lbl_ambient else ""


func get_ambient_glyph() -> String:
	return get_uniform_ambient_glyph_for_event(_event)


func get_ambient_rect() -> Rect2:
	return _ambient_rect


func get_ambient_font_size() -> int:
	return _ambient_font_size


func get_ambient_bubble_inner_width() -> float:
	if _ambient_rect.size.x <= 0.0:
		return 0.0
	return maxf(0.0, _ambient_rect.size.x - AMBIENT_H_PADDING)


func get_ambient_text_measured_width() -> float:
	if _lbl_ambient == null or _lbl_ambient.text.is_empty():
		return 0.0
	var fnt: Font = _lbl_ambient.get_theme_default_font()
	var fsz: int = _ambient_font_size if _ambient_font_size > 0 else int(round(11.0 * font_scale))
	if fnt == null:
		return float(_lbl_ambient.text.length()) * 7.0
	return fnt.get_string_size(_lbl_ambient.text, HORIZONTAL_ALIGNMENT_LEFT, -1, fsz).x


func is_ambient_text_truncated() -> bool:
	if _lbl_ambient == null or _lbl_ambient.text.is_empty():
		return false
	if _lbl_ambient.clip_text or _lbl_ambient.text_overrun_behavior != TextServer.OVERRUN_NO_TRIMMING:
		return true
	return get_ambient_text_measured_width() > get_ambient_bubble_inner_width() + 0.5


func get_lab_inner_width() -> float:
	var card_w := size.x if size.x >= CARD_MIN_WIDTH else CARD_DEFAULT_WIDTH
	# Subtract card content margins (12 + 12) + lab panel content margins (7 + 7) + borders (4)
	return maxf(140.0, card_w - 42.0)


func get_lab_panel_rect() -> Rect2:
	if _lab_panel == null or not _lab_panel.visible:
		return Rect2(position, Vector2.ZERO)
	return _lab_panel_rect


func get_lab_line_measured_widths() -> Array[float]:
	var widths: Array[float] = []
	var fnt: Font = get_theme_default_font()
	var fsz: int = int(round(10.0 * font_scale))
	for line_s in _rendered_lab_lines:
		if fnt != null:
			widths.append(fnt.get_string_size(line_s, HORIZONTAL_ALIGNMENT_LEFT, -1, fsz).x)
		else:
			widths.append(float(line_s.length()) * 6.0)
	return widths


func _wrap_line_to_pixel_width(text: String, max_px: float, font_size: int) -> Array[String]:
	var fnt: Font = get_theme_default_font()
	if text.is_empty():
		return []
	if fnt != null and fnt.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).x <= max_px:
		return [text]
	var words := text.split(" ", false)
	var out: Array[String] = []
	var cur := ""
	for w in words:
		var cand := w if cur.is_empty() else (cur + " " + w)
		var cand_w := fnt.get_string_size(cand, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size).x if fnt != null else float(cand.length()) * 6.0
		if cand_w <= max_px or cur.is_empty():
			cur = cand
		else:
			out.append(cur)
			cur = "  " + w
	if not cur.is_empty():
		out.append(cur)
	return out


func get_caption_text() -> String:
	return _lbl_caption.text if _lbl_caption else ""


func get_evidence_chips() -> Array:
	return _rendered_chips.duplicate(true)


func get_numeral_lines() -> Array[String]:
	return _rendered_numeral_lines.duplicate()


func get_numeral_font_sizes() -> Array[int]:
	return _rendered_numeral_font_sizes.duplicate()


func get_numerals_text() -> String:
	return "\n".join(_rendered_numeral_lines)


func is_absence_visible() -> bool:
	return _absence_panel.visible if _absence_panel else false


func get_absence_lines() -> Array[String]:
	return _rendered_absence_lines.duplicate()


func get_absence_text() -> String:
	return "\n".join(_rendered_absence_lines)


func get_source_lines() -> Array[String]:
	return _rendered_source_lines.duplicate()


func get_lab_lines() -> Array[String]:
	return _rendered_lab_lines.duplicate()


func get_last_transition_kind() -> String:
	return _last_transition_kind


func get_last_transition_duration() -> float:
	return _last_transition_duration


func get_card_rect() -> Rect2:
	return Rect2(position, size)


# Formats a playfield entity label using ONE rule everywhere:
# perceptible cue (colour + shape) plus distance when distance is recorded.
# Never prints raw simulator entity IDs (e.g. "red_berry", "berry_bush_1") or portion counts.
static func format_field_entity_label(cue: String, distance: Variant = null) -> String:
	var clean_cue := cue.strip_edges()
	if clean_cue.is_empty():
		return ""
	if distance != null and str(distance) != "":
		return "%s (%s)" % [clean_cue, _py_num(distance, false)]
	return clean_cue


# Places the actor name pill and the perceptible entity cue label with separate anchors
# so no two field labels (actor pill, entity cue label, ambient mark) ever intersect,
# and each label's measured text width fits strictly inside its own bubble.
func place_field_labels(
	creature_pos: Vector2,
	actor_pill_text: String,
	entity_pos: Vector2 = Vector2.ZERO,
	entity_cue_label: String = "",
	viewport_rect: Rect2 = Rect2(0, 0, 1280, 720)
) -> Dictionary:
	_actor_label_text = actor_pill_text
	_entity_label_text = entity_cue_label
	var fnt: Font = get_theme_default_font()
	var actor_fsz: int = int(round(10.0 * font_scale))
	var entity_fsz: int = int(round(10.0 * font_scale))

	var actor_tw: float = (
		fnt.get_string_size(actor_pill_text, HORIZONTAL_ALIGNMENT_LEFT, -1, actor_fsz).x
		if fnt != null else float(actor_pill_text.length()) * 6.0
	)
	var actor_pad_x := 14.0
	var actor_w := actor_tw + actor_pad_x
	var actor_h := 18.0
	# Anchor actor pill below-left of the creature
	var actor_x := clampf(
		creature_pos.x - actor_w * 0.5 - 6.0,
		viewport_rect.position.x + 8.0,
		maxf(viewport_rect.position.x + 8.0, viewport_rect.end.x - actor_w - 8.0)
	)
	var actor_y := clampf(
		creature_pos.y + 36.0,
		viewport_rect.position.y + 38.0,
		maxf(viewport_rect.position.y + 38.0, viewport_rect.end.y - actor_h - 8.0)
	)
	_actor_label_rect = Rect2(Vector2(actor_x, actor_y), Vector2(actor_w, actor_h))

	if entity_cue_label.is_empty():
		_entity_label_rect = Rect2()
	else:
		var ent_tw: float = (
			fnt.get_string_size(entity_cue_label, HORIZONTAL_ALIGNMENT_LEFT, -1, entity_fsz).x
			if fnt != null else float(entity_cue_label.length()) * 6.0
		)
		var ent_pad_x := 12.0
		var ent_w := ent_tw + ent_pad_x
		var ent_h := 16.0
		# Try separate anchors (below entity, above entity, right of entity) so it never intersects actor pill or ambient mark
		var candidates: Array[Vector2] = [
			Vector2(entity_pos.x - ent_w * 0.5, entity_pos.y + 26.0),
			Vector2(entity_pos.x - ent_w * 0.5, entity_pos.y - 20.0 - ent_h - 5.0),
			Vector2( _actor_label_rect.end.x + 10.0, entity_pos.y + 26.0),
			Vector2(entity_pos.x - ent_w * 0.5, _actor_label_rect.end.y + 8.0),
		]
		var chosen := candidates[0]
		for cand in candidates:
			var cx := clampf(
				cand.x,
				viewport_rect.position.x + 8.0,
				maxf(viewport_rect.position.x + 8.0, viewport_rect.end.x - ent_w - 8.0)
			)
			var cy := clampf(
				cand.y,
				viewport_rect.position.y + 38.0,
				maxf(viewport_rect.position.y + 38.0, viewport_rect.end.y - ent_h - 8.0)
			)
			var cand_r := Rect2(Vector2(cx, cy), Vector2(ent_w, ent_h))
			var hits_actor := cand_r.intersects(_actor_label_rect.grow(2.0))
			var hits_amb := (_ambient_rect.size.x > 0.0 and cand_r.intersects(_ambient_rect.grow(2.0)))
			if not hits_actor and not hits_amb:
				chosen = Vector2(cx, cy)
				break
		_entity_label_rect = Rect2(chosen, Vector2(ent_w, ent_h))

	return {
		"actor_rect": _actor_label_rect,
		"entity_rect": _entity_label_rect,
		"ambient_rect": _ambient_rect,
	}


func get_actor_label_rect() -> Rect2:
	return _actor_label_rect


func get_actor_label_bubble_inner_width() -> float:
	if _actor_label_rect.size.x <= 0.0:
		return 0.0
	return maxf(0.0, _actor_label_rect.size.x - 14.0)


func get_actor_label_text_measured_width() -> float:
	if _actor_label_text.is_empty():
		return 0.0
	var fnt: Font = get_theme_default_font()
	var fsz: int = int(round(10.0 * font_scale))
	if fnt == null:
		return float(_actor_label_text.length()) * 6.0
	return fnt.get_string_size(_actor_label_text, HORIZONTAL_ALIGNMENT_LEFT, -1, fsz).x


func get_entity_label_rect() -> Rect2:
	return _entity_label_rect


func get_entity_label_bubble_inner_width() -> float:
	if _entity_label_rect.size.x <= 0.0:
		return 0.0
	return maxf(0.0, _entity_label_rect.size.x - 12.0)


func get_entity_label_text_measured_width() -> float:
	if _entity_label_text.is_empty():
		return 0.0
	var fnt: Font = get_theme_default_font()
	var fsz: int = int(round(10.0 * font_scale))
	if fnt == null:
		return float(_entity_label_text.length()) * 6.0
	return fnt.get_string_size(_entity_label_text, HORIZONTAL_ALIGNMENT_LEFT, -1, fsz).x
