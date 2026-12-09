extends PanelContainer

# BirthRevealCard: Cozy, dismissible lineage reveal shown when a genuine new
# Mochling hatches during live play (never on initial load, reconnect, or reset).
# Shows parent + newborn coat swatches, inherited traits, and any rare coat
# mutation, with a one-click button to select the newborn.

signal select_newborn_requested(mochling_id: String)

var _child_id: String = ""
var _lbl_title: Label = null
var _lbl_sub: Label = null
var _swatch_row: HBoxContainer = null
var _lbl_traits: Label = null
var _lbl_mutation: Label = null
var _btn_select: Button = null
var _btn_close: Button = null


func _init() -> void:
	name = "BirthRevealCard"
	visible = false
	custom_minimum_size = Vector2(340, 145)
	size = Vector2(360, 165)

	var style := StyleBoxFlat.new()
	style.bg_color = Color(0.11, 0.145, 0.12, 0.94)
	style.border_color = Color("#DFAC5A")
	style.set_border_width_all(2)
	style.set_corner_radius_all(10)
	style.shadow_color = Color(0.0, 0.0, 0.0, 0.45)
	style.shadow_size = 10
	style.content_margin_left = 14
	style.content_margin_right = 14
	style.content_margin_top = 10
	style.content_margin_bottom = 10
	add_theme_stylebox_override("panel", style)

	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 6)
	add_child(vbox)

	var hdr := HBoxContainer.new()
	hdr.add_theme_constant_override("separation", 6)
	vbox.add_child(hdr)

	_lbl_title = Label.new()
	_lbl_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_title.add_theme_color_override("font_color", Color("#F3D58D"))
	_lbl_title.add_theme_font_size_override("font_size", 14)
	hdr.add_child(_lbl_title)

	_btn_close = Button.new()
	_btn_close.text = "x"
	_btn_close.custom_minimum_size = Vector2(24, 22)
	_btn_close.pressed.connect(func() -> void: visible = false)
	hdr.add_child(_btn_close)

	_lbl_sub = Label.new()
	_lbl_sub.add_theme_color_override("font_color", Color("#D8D3C4"))
	_lbl_sub.add_theme_font_size_override("font_size", 11)
	vbox.add_child(_lbl_sub)

	_swatch_row = HBoxContainer.new()
	_swatch_row.add_theme_constant_override("separation", 8)
	_swatch_row.alignment = BoxContainer.ALIGNMENT_CENTER
	vbox.add_child(_swatch_row)

	_lbl_traits = Label.new()
	_lbl_traits.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_traits.add_theme_color_override("font_color", Color("#BFD6CE"))
	_lbl_traits.add_theme_font_size_override("font_size", 11)
	vbox.add_child(_lbl_traits)

	_lbl_mutation = Label.new()
	_lbl_mutation.visible = false
	_lbl_mutation.add_theme_color_override("font_color", Color("#F0C869"))
	_lbl_mutation.add_theme_font_size_override("font_size", 11)
	vbox.add_child(_lbl_mutation)

	var btn_row := HBoxContainer.new()
	btn_row.alignment = BoxContainer.ALIGNMENT_END
	btn_row.add_theme_constant_override("separation", 8)
	vbox.add_child(btn_row)

	_btn_select = Button.new()
	_btn_select.text = "Meet Newborn"
	_btn_select.custom_minimum_size = Vector2(120, 26)
	_btn_select.pressed.connect(func() -> void:
		if not _child_id.is_empty():
			select_newborn_requested.emit(_child_id)
		visible = false
	)
	btn_row.add_child(_btn_select)


func show_birth(child_env: Dictionary, parent_a_env: Dictionary, parent_b_env: Dictionary) -> void:
	_child_id = str(child_env.get("id", ""))
	var child_name := str(child_env.get("name", _child_id))
	var lineage: Dictionary = child_env.get("lineage", {}) if child_env.get("lineage") is Dictionary else {}
	var gen := int(lineage.get("generation", 1))
	var state: Dictionary = child_env.get("state", {}) if child_env.get("state") is Dictionary else {}
	var app: Dictionary = state.get("appearance", {}) if state.get("appearance") is Dictionary else {}

	var pa_name := str(parent_a_env.get("name", parent_a_env.get("id", "Parent A")))
	var pb_name := str(parent_b_env.get("name", parent_b_env.get("id", "Parent B")))

	var pa_col := _extract_coat(parent_a_env)
	var pb_col := _extract_coat(parent_b_env)
	var ch_col := _extract_coat(child_env)

	_lbl_title.text = "New Mochling: %s (G%d)" % [child_name, gen]
	_lbl_sub.text = "Parents: %s & %s" % [pa_name, pb_name]
	_btn_select.text = "Select %s" % child_name

	for c in _swatch_row.get_children():
		c.queue_free()
		_swatch_row.remove_child(c)
	_swatch_row.add_child(_make_swatch_chip(pa_name, pa_col))
	_swatch_row.add_child(_make_symbol("+"))
	_swatch_row.add_child(_make_swatch_chip(pb_name, pb_col))
	_swatch_row.add_child(_make_symbol("->"))
	_swatch_row.add_child(_make_swatch_chip(child_name, ch_col))

	var traits: Dictionary = lineage.get("traits", {}) if lineage.get("traits") is Dictionary else {}
	var meta_str := "%.2fx" % float(traits.get("metabolic_rate", 1.0)) if traits.get("metabolic_rate") != null else "--"
	var rec_str := "%.2fx" % float(traits.get("fatigue_recovery", 1.0)) if traits.get("fatigue_recovery") != null else "--"
	var ear := str(app.get("ear_shape", "tuft"))
	var tail := str(app.get("tail_shape", "puff"))
	var pattern_type := str(app.get("pattern_type", traits.get("pattern_type", "dappled")))
	_lbl_traits.text = "Coat %s  |  Pattern: %s  |  Ears: %s  |  Tail: %s  |  Metab %s  |  Recov %s" % [ch_col, pattern_type, ear, tail, meta_str, rec_str]

	var is_new_coat := (ch_col.to_upper() != pa_col.to_upper() and ch_col.to_upper() != pb_col.to_upper() and not ch_col.is_empty())
	var mutation_parts: Array = []
	if is_new_coat:
		mutation_parts.append("New coat variation expressed (%s)!" % ch_col)
	if pattern_type == "starry":
		mutation_parts.append("Rare starry coat pattern!")
	_lbl_mutation.visible = not mutation_parts.is_empty()
	if not mutation_parts.is_empty():
		_lbl_mutation.text = "  ".join(mutation_parts)

	visible = true


func _extract_coat(env: Dictionary) -> String:
	var st = env.get("state", null)
	if st is Dictionary:
		var app = st.get("appearance", null)
		if app is Dictionary and app.has("base_color"):
			return str(app["base_color"])
	var lin = env.get("lineage", null)
	if lin is Dictionary:
		var tr = lin.get("traits", null)
		if tr is Dictionary and tr.has("coat"):
			return str(tr["coat"])
	return "#D8D3C4"


func _make_symbol(txt: String) -> Label:
	var l := Label.new()
	l.text = txt
	l.add_theme_color_override("font_color", Color("#9AA5A0"))
	l.add_theme_font_size_override("font_size", 11)
	return l


func _make_swatch_chip(label_text: String, hex_col: String) -> HBoxContainer:
	var box := HBoxContainer.new()
	box.add_theme_constant_override("separation", 4)
	var sw := ColorRect.new()
	sw.custom_minimum_size = Vector2(14, 14)
	sw.color = Color(hex_col) if Color.html_is_valid(hex_col) else Color("#D8D3C4")
	box.add_child(sw)
	var l := Label.new()
	l.text = label_text
	l.add_theme_color_override("font_color", Color("#E8E2D2"))
	l.add_theme_font_size_override("font_size", 11)
	box.add_child(l)
	return box
