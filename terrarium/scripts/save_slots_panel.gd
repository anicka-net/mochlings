extends PanelContainer

# SaveSlotsPanel: Clean 5-slot Save / Load dialog for Project Mochi.
# Reads slot summaries from the backend via `list_saves` and emits explicit
# `save_world` / `load_world` commands with `saves/slot_N.json` filepaths.

signal save_slot_requested(filepath: String, slot_num: int)
signal load_slot_requested(filepath: String, slot_num: int)
signal refresh_requested()

const NUM_SLOTS := 5

var _mode: String = "save" # "save" or "load"
var _lbl_title: Label = null
var _lbl_status: Label = null
var _rows_box: VBoxContainer = null
var _slot_rows: Array = []


func _init() -> void:
	name = "SaveSlotsPanel"
	visible = false
	custom_minimum_size = Vector2(410, 270)
	size = Vector2(420, 285)

	var style := StyleBoxFlat.new()
	style.bg_color = Color(0.11, 0.145, 0.12, 0.96)
	style.border_color = Color("#5B6D54")
	style.set_border_width_all(2)
	style.set_corner_radius_all(10)
	style.shadow_color = Color(0.0, 0.0, 0.0, 0.5)
	style.shadow_size = 12
	style.content_margin_left = 14
	style.content_margin_right = 14
	style.content_margin_top = 12
	style.content_margin_bottom = 12
	add_theme_stylebox_override("panel", style)

	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 8)
	add_child(vbox)

	var hdr := HBoxContainer.new()
	vbox.add_child(hdr)

	_lbl_title = Label.new()
	_lbl_title.text = "Save Game"
	_lbl_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_title.add_theme_color_override("font_color", Color("#F0E6D2"))
	_lbl_title.add_theme_font_size_override("font_size", 15)
	hdr.add_child(_lbl_title)

	var btn_close := Button.new()
	btn_close.text = "Close"
	btn_close.custom_minimum_size = Vector2(54, 24)
	btn_close.pressed.connect(func() -> void: visible = false)
	hdr.add_child(btn_close)

	var sep := HSeparator.new()
	var sep_style := StyleBoxLine.new()
	sep_style.color = Color(0.36, 0.44, 0.34, 0.55)
	sep.add_theme_stylebox_override("separator", sep_style)
	vbox.add_child(sep)

	_rows_box = VBoxContainer.new()
	_rows_box.add_theme_constant_override("separation", 6)
	vbox.add_child(_rows_box)

	for i in range(1, NUM_SLOTS + 1):
		var row := HBoxContainer.new()
		row.add_theme_constant_override("separation", 8)
		_rows_box.add_child(row)

		var lbl_info := Label.new()
		lbl_info.text = "Slot %d — Empty" % i
		lbl_info.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		lbl_info.clip_text = true
		lbl_info.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
		lbl_info.add_theme_color_override("font_color", Color("#C9C4B6"))
		lbl_info.add_theme_font_size_override("font_size", 12)
		row.add_child(lbl_info)

		var btn := Button.new()
		btn.text = "Save"
		btn.custom_minimum_size = Vector2(72, 26)
		var slot_idx := i
		btn.pressed.connect(func() -> void: _on_slot_action(slot_idx))
		row.add_child(btn)

		_slot_rows.append({"slot": i, "filepath": "saves/slot_%d.json" % i, "exists": false, "label": lbl_info, "button": btn})

	_lbl_status = Label.new()
	_lbl_status.text = ""
	_lbl_status.visible = false
	_lbl_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_status.add_theme_color_override("font_color", Color("#BFD6CE"))
	_lbl_status.add_theme_font_size_override("font_size", 11)
	vbox.add_child(_lbl_status)


func open_for_mode(mode: String) -> void:
	_mode = "load" if mode == "load" else "save"
	_lbl_title.text = "Load Game" if _mode == "load" else "Save Game"
	_lbl_status.visible = false
	_lbl_status.text = ""
	_apply_mode_to_rows()
	visible = true
	refresh_requested.emit()


func update_slots(slots: Array) -> void:
	var by_num: Dictionary = {}
	for s in slots:
		if s is Dictionary:
			by_num[int(s.get("slot", 0))] = s
	for row in _slot_rows:
		var num: int = int(row["slot"])
		var info: Dictionary = by_num.get(num, {})
		var exists := bool(info.get("exists", false))
		row["exists"] = exists
		if info.has("filepath"):
			row["filepath"] = str(info["filepath"])
		var lbl: Label = row["label"]
		if exists:
			var names_raw = info.get("names", [])
			var names_str := ""
			if names_raw is Array and not names_raw.is_empty():
				var parts: Array = []
				for nm in names_raw:
					parts.append(str(nm))
				names_str = ", ".join(parts)
			else:
				names_str = "%d Mochling(s)" % int(info.get("count", 1))
			var sim_t := float(info.get("sim_time", 0.0))
			lbl.text = "Slot %d: %s (%.0fs)" % [num, names_str, sim_t]
			lbl.add_theme_color_override("font_color", Color("#EAE3D2"))
		else:
			lbl.text = "Slot %d — Empty" % num
			lbl.add_theme_color_override("font_color", Color("#8F988E"))
	_apply_mode_to_rows()


func show_feedback(msg: String, is_error: bool = false) -> void:
	_lbl_status.text = msg
	_lbl_status.visible = not msg.is_empty()
	_lbl_status.add_theme_color_override("font_color", Color("#E87A64") if is_error else Color("#9BD68B"))


func _apply_mode_to_rows() -> void:
	for row in _slot_rows:
		var btn: Button = row["button"]
		if _mode == "load":
			btn.text = "Load"
			btn.disabled = not bool(row["exists"])
		else:
			btn.text = "Overwrite" if bool(row["exists"]) else "Save"
			btn.disabled = false


func _on_slot_action(slot_num: int) -> void:
	var fp := "saves/slot_%d.json" % slot_num
	for row in _slot_rows:
		if int(row["slot"]) == slot_num:
			fp = str(row["filepath"])
			break
	if _mode == "load":
		load_slot_requested.emit(fp, slot_num)
	else:
		save_slot_requested.emit(fp, slot_num)
