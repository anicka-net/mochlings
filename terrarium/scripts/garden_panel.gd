extends PanelContainer

# GardenPanel: Read-only presentation panel for persistent garden plants.
# Reads exclusively from WorldState.garden:
#   {observation_mode, organism_can_perceive_ripeness,
#    plants: [{entity_id, species, portions, capacity, ripe, regrow_remaining, regrowth_seconds}]}
# Epistemic rule:
#   When organism_can_perceive_ripeness is false (g2_hidden), ripeness words
#   ("ripe", "empty", "depleted", "regrowing") are never shown; the panel
#   explicitly reports "state unknown to the creature".

const ACCENT := Color("#2A9D8F")
const CHROME_BG := Color("#222823")
const CHROME_BORDER := Color("#4A5648")
const TEXT_MAIN := Color("#E8E2D2")
const TEXT_DIM := Color("#A8B0A4")
const UNKNOWN_TEXT := "state unknown to the creature"

var _has_garden: bool = false
var _observation_mode: String = ""
var _can_perceive_ripeness: bool = false
var _plant_texts: Array[String] = []
var _epistemic_text: String = ""

var _vbox: VBoxContainer
var _lbl_header: Label
var _lbl_epistemic: Label
var _rows_box: VBoxContainer


func _init() -> void:
	name = "GardenPanel"
	visible = false
	# Default dock: right edge 12 px left of the supplies shelf (x=1208 at 1280 px
	# viewport), below the shelf, clear of the left HUD column and the glass arch.
	# TerrariumView._ready re-docks relative to the live shelf_origin.
	position = Vector2(916.0, 286.0)
	size = Vector2(280, 120)
	custom_minimum_size = Vector2(280, 96)

	var style := StyleBoxFlat.new()
	style.bg_color = Color(CHROME_BG.r, CHROME_BG.g, CHROME_BG.b, 0.94)
	style.border_color = Color(CHROME_BORDER.r, CHROME_BORDER.g, CHROME_BORDER.b, 0.95)
	style.set_border_width_all(1)
	style.set_corner_radius_all(6)
	style.content_margin_left = 10
	style.content_margin_top = 8
	style.content_margin_right = 10
	style.content_margin_bottom = 8
	add_theme_stylebox_override("panel", style)

	_vbox = VBoxContainer.new()
	_vbox.name = "VBox"
	_vbox.add_theme_constant_override("separation", 4)
	add_child(_vbox)

	_lbl_header = Label.new()
	_lbl_header.name = "HeaderLabel"
	_lbl_header.text = "Garden"
	_lbl_header.add_theme_color_override("font_color", TEXT_MAIN)
	_lbl_header.add_theme_font_size_override("font_size", 13)
	_vbox.add_child(_lbl_header)

	_lbl_epistemic = Label.new()
	_lbl_epistemic.name = "EpistemicLabel"
	_lbl_epistemic.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_epistemic.add_theme_color_override("font_color", TEXT_DIM)
	_lbl_epistemic.add_theme_font_size_override("font_size", 11)
	_vbox.add_child(_lbl_epistemic)

	_rows_box = VBoxContainer.new()
	_rows_box.name = "RowsContainer"
	_rows_box.add_theme_constant_override("separation", 2)
	_vbox.add_child(_rows_box)


func clear_panel() -> void:
	_has_garden = false
	_observation_mode = ""
	_can_perceive_ripeness = false
	_plant_texts.clear()
	_epistemic_text = ""
	visible = false
	if _lbl_header:
		_lbl_header.text = "Garden"
	if _lbl_epistemic:
		_lbl_epistemic.text = ""
	if _rows_box:
		for child in _rows_box.get_children():
			_rows_box.remove_child(child)
			child.queue_free()


func update_garden(state: Dictionary) -> void:
	if state.is_empty():
		clear_panel()
		return

	var garden_raw = null
	if state.has("garden"):
		garden_raw = state.get("garden")
	elif state.has("observation_mode") and state.has("plants"):
		garden_raw = state

	if not (garden_raw is Dictionary) or garden_raw.is_empty():
		clear_panel()
		return

	var garden: Dictionary = garden_raw
	var plants_raw = garden.get("plants", [])
	if not (plants_raw is Array):
		clear_panel()
		return

	_has_garden = true
	_observation_mode = str(garden.get("observation_mode", ""))
	_can_perceive_ripeness = bool(garden.get("organism_can_perceive_ripeness", false))
	visible = true

	if _lbl_header:
		if _observation_mode.is_empty():
			_lbl_header.text = "Garden"
		else:
			_lbl_header.text = "Garden · %s" % _observation_mode

	if _can_perceive_ripeness:
		var frame_regrow_sec := 0.0
		for entry_check in plants_raw:
			if entry_check is Dictionary and entry_check.get("regrowth_seconds", null) != null:
				frame_regrow_sec = float(entry_check.get("regrowth_seconds", 0.0))
				if frame_regrow_sec > 0.0:
					break
		if frame_regrow_sec > 0.0:
			_epistemic_text = "Plant state: perceptible · regrowth %.0fs" % frame_regrow_sec
		else:
			_epistemic_text = "Plant state: perceptible"
	else:
		_epistemic_text = "Plant state: " + UNKNOWN_TEXT
	if _lbl_epistemic:
		_lbl_epistemic.text = _epistemic_text

	_plant_texts.clear()
	if _rows_box:
		for child in _rows_box.get_children():
			_rows_box.remove_child(child)
			child.queue_free()

	for entry in plants_raw:
		if not (entry is Dictionary):
			continue
		var p: Dictionary = entry
		var eid: String = str(p.get("entity_id", ""))
		var species: String = str(p.get("species", ""))

		var line := ""
		if _can_perceive_ripeness:
			var portions: int = int(p.get("portions", 0))
			var capacity: int = int(p.get("capacity", 1))
			var is_ripe: bool = bool(p.get("ripe", false))
			var regrow_rem: float = float(p.get("regrow_remaining", 0.0))
			var regrow_sec_raw = p.get("regrowth_seconds", null)
			var has_regrow_sec: bool = regrow_sec_raw != null
			var regrow_sec: float = float(regrow_sec_raw) if has_regrow_sec else 0.0

			var ripeness_word := "depleted"
			if is_ripe:
				ripeness_word = "ripe"
			elif has_regrow_sec and regrow_sec > 0.0 and regrow_rem > 0.0 and regrow_rem < regrow_sec:
				ripeness_word = "regrowing (%.1fs)" % regrow_rem
			line = "%s (%s) · %d/%d · %s" % [eid, species, portions, capacity, ripeness_word]
		else:
			line = "%s (%s) · %s" % [eid, species, UNKNOWN_TEXT]

		_plant_texts.append(line)
		if _rows_box:
			var row_lbl := Label.new()
			row_lbl.text = line
			row_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
			row_lbl.add_theme_color_override("font_color", TEXT_MAIN)
			row_lbl.add_theme_font_size_override("font_size", 11)
			_rows_box.add_child(row_lbl)


func has_garden_data() -> bool:
	return _has_garden


func can_perceive_ripeness() -> bool:
	return _can_perceive_ripeness


func get_observation_mode() -> String:
	return _observation_mode


func get_epistemic_text() -> String:
	return _epistemic_text


func get_plant_count() -> int:
	return _plant_texts.size()


func get_plant_text(i: int) -> String:
	if i >= 0 and i < _plant_texts.size():
		return _plant_texts[i]
	return ""


func get_panel_text() -> String:
	if not _has_garden:
		return ""
	var lines: PackedStringArray = []
	if _lbl_header:
		lines.append(_lbl_header.text)
	if not _epistemic_text.is_empty():
		lines.append(_epistemic_text)
	for t in _plant_texts:
		lines.append(t)
	return "\n".join(lines)


func get_rendered_text() -> String:
	return get_panel_text()
