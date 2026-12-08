extends HBoxContainer

# CreatureSelector: Compact accessible creature selector for Project Mochi.
# Implements the agreed contract from DEMO-ACTOR-CONTRACT.md / DEMO-IMPLEMENTATION-20261028.md:
#   - update_creatures(records: Array, selected_id: String)
#   - creature_selected(mochling_id: String)
#
# Rules & Invariants:
#   - Stable id/name envelopes: {id, name, ...}
#   - Plain text names
#   - Show selected state clearly (visual distinction via button theme/pressed state)
#   - Choosing a portrait/button changes only local selection
#   - Unknown ID falls back to the first available actor
#   - Empty list clears selection
#   - Signal creature_selected emitted ONLY when effective selection changes
#   - Avoid emitting misleading repeat events on incoming frame updates
#   - Avoid stale clicks after actors are removed

signal creature_selected(mochling_id: String)

const MAX_INLINE_BUTTONS: int = 3

var _current_records: Array = []
var _selected_id: String = ""
var _buttons_by_id: Dictionary = {}
var _dropdown: OptionButton = null
var _btn_prev: Button = null
var _btn_next: Button = null
var _is_compact_mode: bool = false

func _ready() -> void:
	alignment = BoxContainer.ALIGNMENT_BEGIN
	add_theme_constant_override("separation", 4)


func get_selected_id() -> String:
	return _selected_id


func get_creature_count() -> int:
	return _current_records.size()


func get_button_for_id(id: String) -> Button:
	return _buttons_by_id.get(id, null)


func get_dropdown() -> OptionButton:
	return _dropdown


func is_compact_dropdown_mode() -> bool:
	return _is_compact_mode


func select_prev() -> void:
	if _current_records.size() <= 1:
		return
	var idx := _index_of_id(_selected_id)
	if idx < 0:
		idx = 0
	var next_idx := (idx - 1 + _current_records.size()) % _current_records.size()
	select_creature(_current_records[next_idx]["id"])


func select_next() -> void:
	if _current_records.size() <= 1:
		return
	var idx := _index_of_id(_selected_id)
	if idx < 0:
		idx = 0
	var next_idx := (idx + 1) % _current_records.size()
	select_creature(_current_records[next_idx]["id"])


func _index_of_id(id: String) -> int:
	for i in range(_current_records.size()):
		if _current_records[i]["id"] == id:
			return i
	return -1


func update_creatures(records: Array, requested_selected_id: String = "") -> void:
	# 1. Parse and extract valid records
	var new_records: Array = []
	var available_ids: Array[String] = []

	for item in records:
		if item is Dictionary:
			var cid: String = str(item.get("id", "")).strip_edges()
			if not cid.is_empty() and cid not in available_ids:
				var cname: String = str(item.get("name", cid)).strip_edges()
				if cname.is_empty():
					cname = cid
				new_records.append({
					"id": cid,
					"name": cname,
					"raw": item
				})
				available_ids.append(cid)

	# 2. Determine effective selection
	var prev_selected_id: String = _selected_id
	var effective_id: String = ""

	if new_records.is_empty():
		effective_id = ""
	else:
		# If a valid selection was requested and exists
		if not requested_selected_id.is_empty() and requested_selected_id in available_ids:
			effective_id = requested_selected_id
		elif requested_selected_id.is_empty() and prev_selected_id in available_ids:
			# Preserve existing selection if still available
			effective_id = prev_selected_id
		else:
			# Unknown or missing ID falls back to the first available actor
			effective_id = available_ids[0]

	# 3. Check if records layout has changed
	var layout_changed: bool = _has_layout_changed(new_records)

	_current_records = new_records
	var selection_changed: bool = (effective_id != prev_selected_id)
	_selected_id = effective_id

	if layout_changed:
		_rebuild_buttons()
	else:
		_update_button_states()

	# Emit signal only if effective selection actually changed
	if selection_changed:
		creature_selected.emit(_selected_id)


func select_creature(mochling_id: String) -> void:
	# User-initiated interaction (e.g., clicking a button or external portrait click)
	var target_id := mochling_id.strip_edges()
	if target_id == _selected_id:
		_update_button_states()
		return

	# Verify that the target ID is among currently active records
	var exists := false
	for rec in _current_records:
		if rec["id"] == target_id:
			exists = true
			break

	if not exists:
		# Stale click or removed actor; do not select
		return

	_selected_id = target_id
	_update_button_states()
	creature_selected.emit(_selected_id)


func _has_layout_changed(new_records: Array) -> bool:
	if new_records.size() != _current_records.size():
		return true
	for i in range(new_records.size()):
		if new_records[i]["id"] != _current_records[i]["id"]:
			return true
		if new_records[i]["name"] != _current_records[i]["name"]:
			return true
	return false


func _rebuild_buttons() -> void:
	# Clear existing controls
	for child in get_children():
		child.queue_free()
		remove_child(child)
	_buttons_by_id.clear()
	_dropdown = null
	_btn_prev = null
	_btn_next = null
	_is_compact_mode = _current_records.size() > MAX_INLINE_BUTTONS

	if _is_compact_mode:
		# Scalable selector for 4..12+ Mochlings: [<] [Dropdown: Name (i/N)] [>]
		_btn_prev = Button.new()
		_btn_prev.name = "BtnPrevCreature"
		_btn_prev.text = "<"
		_btn_prev.tooltip_text = "Previous Mochling"
		_btn_prev.custom_minimum_size = Vector2(24, 0)
		_btn_prev.focus_mode = Control.FOCUS_ALL
		_btn_prev.pressed.connect(select_prev)
		_style_creature_button(_btn_prev, true)
		add_child(_btn_prev)

		_dropdown = OptionButton.new()
		_dropdown.name = "DropdownCreatures"
		_dropdown.custom_minimum_size = Vector2(142, 0)
		_dropdown.clip_text = true
		_dropdown.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
		_dropdown.tooltip_text = "Select a Mochling (%d in habitat)" % _current_records.size()
		_dropdown.focus_mode = Control.FOCUS_ALL
		for i in range(_current_records.size()):
			var rec: Dictionary = _current_records[i]
			var label := "%s (%d/%d)" % [str(rec["name"]), i + 1, _current_records.size()]
			_dropdown.add_item(label, i)
			_dropdown.set_item_metadata(i, str(rec["id"]))
		_dropdown.item_selected.connect(_on_dropdown_selected)
		_style_creature_button(_dropdown, false)
		_apply_button_selection_style(_dropdown, true)
		add_child(_dropdown)

		_btn_next = Button.new()
		_btn_next.name = "BtnNextCreature"
		_btn_next.text = ">"
		_btn_next.tooltip_text = "Next Mochling"
		_btn_next.custom_minimum_size = Vector2(24, 0)
		_btn_next.focus_mode = Control.FOCUS_ALL
		_btn_next.pressed.connect(select_next)
		_style_creature_button(_btn_next, true)
		add_child(_btn_next)
	else:
		for rec in _current_records:
			var cid: String = rec["id"]
			var cname: String = rec["name"]

			var btn := Button.new()
			btn.name = "Btn_" + cid
			btn.text = cname
			btn.clip_text = true
			btn.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
			btn.custom_minimum_size.x = 76
			btn.tooltip_text = "Select " + cname + " (" + cid + ")"
			btn.toggle_mode = true
			btn.focus_mode = Control.FOCUS_ALL

			# Connect press event to select_creature with bound ID
			btn.pressed.connect(func(): _on_button_pressed(cid))

			_style_creature_button(btn, false)
			add_child(btn)
			_buttons_by_id[cid] = btn

	_update_button_states()


func _on_button_pressed(cid: String) -> void:
	select_creature(cid)


func _on_dropdown_selected(index: int) -> void:
	if _dropdown == null or index < 0 or index >= _current_records.size():
		return
	var meta = _dropdown.get_item_metadata(index)
	if meta is String and not meta.is_empty():
		select_creature(meta)


func _update_button_states() -> void:
	if _is_compact_mode:
		if _dropdown != null and is_instance_valid(_dropdown):
			var idx := _index_of_id(_selected_id)
			if idx >= 0 and _dropdown.selected != idx:
				_dropdown.select(idx)
		return
	for cid in _buttons_by_id.keys():
		var btn: Button = _buttons_by_id[cid]
		if not is_instance_valid(btn):
			continue
		var is_sel: bool = (cid == _selected_id)
		btn.set_pressed_no_signal(is_sel)
		_apply_button_selection_style(btn, is_sel)


func _style_creature_button(btn: Button, compact_pad: bool = false) -> void:
	btn.add_theme_font_size_override("font_size", 12)
	btn.add_theme_color_override("font_color", Color("#C3CDC7"))
	btn.add_theme_color_override("font_hover_color", Color("#EDF2EF"))
	btn.add_theme_color_override("font_pressed_color", Color("#E9C46A"))
	btn.add_theme_color_override("font_disabled_color", Color("#5C6862"))

	var pad_h := 5 if compact_pad else 8
	var box_normal := _make_box(Color("#141A18"), Color("#2E3A33"), 1, pad_h)
	var box_hover := _make_box(Color("#2A3330"), Color("#414E43"), 1, pad_h)
	var box_pressed := _make_box(Color("#1B2620"), Color("#E9C46A"), 2, pad_h)

	btn.add_theme_stylebox_override("normal", box_normal)
	btn.add_theme_stylebox_override("hover", box_hover)
	btn.add_theme_stylebox_override("pressed", box_pressed)
	btn.add_theme_stylebox_override("focus", _make_box(Color(0, 0, 0, 0), Color("#EDF2EF"), 2, pad_h))


func _apply_button_selection_style(btn: Button, is_selected: bool) -> void:
	if is_selected:
		btn.add_theme_color_override("font_color", Color("#E9C46A"))
		var box_active := _make_box(Color("#1B2620"), Color("#E9C46A"), 2, 8)
		btn.add_theme_stylebox_override("normal", box_active)
	else:
		btn.add_theme_color_override("font_color", Color("#C3CDC7"))
		var box_normal := _make_box(Color("#141A18"), Color("#2E3A33"), 1, 8)
		btn.add_theme_stylebox_override("normal", box_normal)


func _make_box(bg: Color, border: Color, border_width: int = 1, pad_h: int = 8) -> StyleBoxFlat:
	var box := StyleBoxFlat.new()
	box.bg_color = bg
	box.border_color = border
	box.set_border_width_all(border_width)
	box.set_corner_radius_all(4)
	box.content_margin_left = pad_h
	box.content_margin_right = pad_h
	box.content_margin_top = 3
	box.content_margin_bottom = 3
	return box
