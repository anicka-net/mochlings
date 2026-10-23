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

var _current_records: Array = []
var _selected_id: String = ""
var _buttons_by_id: Dictionary = {}

func _ready() -> void:
	alignment = BoxContainer.ALIGNMENT_BEGIN
	add_theme_constant_override("separation", 6)


func get_selected_id() -> String:
	return _selected_id


func get_creature_count() -> int:
	return _current_records.size()


func get_button_for_id(id: String) -> Button:
	return _buttons_by_id.get(id, null)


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
	# Clear existing buttons
	for child in get_children():
		child.queue_free()
		remove_child(child)
	_buttons_by_id.clear()

	for rec in _current_records:
		var cid: String = rec["id"]
		var cname: String = rec["name"]

		var btn := Button.new()
		btn.name = "Btn_" + cid
		btn.text = cname
		btn.clip_text = true
		btn.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
		btn.custom_minimum_size.x = 90
		btn.tooltip_text = "Select " + cname + " (" + cid + ")"
		btn.toggle_mode = true
		btn.focus_mode = Control.FOCUS_ALL

		# Connect press event to select_creature with bound ID
		btn.pressed.connect(func(): _on_button_pressed(cid))

		_style_creature_button(btn)
		add_child(btn)
		_buttons_by_id[cid] = btn

	_update_button_states()


func _on_button_pressed(cid: String) -> void:
	select_creature(cid)


func _update_button_states() -> void:
	for cid in _buttons_by_id.keys():
		var btn: Button = _buttons_by_id[cid]
		if not is_instance_valid(btn):
			continue
		var is_sel: bool = (cid == _selected_id)
		btn.set_pressed_no_signal(is_sel)
		_apply_button_selection_style(btn, is_sel)


func _style_creature_button(btn: Button) -> void:
	btn.add_theme_font_size_override("font_size", 12)
	btn.add_theme_color_override("font_color", Color("#C3CDC7"))
	btn.add_theme_color_override("font_hover_color", Color("#EDF2EF"))
	btn.add_theme_color_override("font_pressed_color", Color("#E9C46A"))
	btn.add_theme_color_override("font_disabled_color", Color("#5C6862"))

	var box_normal := _make_box(Color("#141A18"), Color("#2E3A33"))
	var box_hover := _make_box(Color("#2A3330"), Color("#414E43"))
	var box_pressed := _make_box(Color("#1B2620"), Color("#E9C46A"), 2)

	btn.add_theme_stylebox_override("normal", box_normal)
	btn.add_theme_stylebox_override("hover", box_hover)
	btn.add_theme_stylebox_override("pressed", box_pressed)
	btn.add_theme_stylebox_override("focus", _make_box(Color(0, 0, 0, 0), Color("#EDF2EF"), 2))


func _apply_button_selection_style(btn: Button, is_selected: bool) -> void:
	if is_selected:
		btn.add_theme_color_override("font_color", Color("#E9C46A"))
		var box_active := _make_box(Color("#1B2620"), Color("#E9C46A"), 2)
		btn.add_theme_stylebox_override("normal", box_active)
	else:
		btn.add_theme_color_override("font_color", Color("#C3CDC7"))
		var box_normal := _make_box(Color("#141A18"), Color("#2E3A33"), 1)
		btn.add_theme_stylebox_override("normal", box_normal)


func _make_box(bg: Color, border: Color, border_width: int = 1) -> StyleBoxFlat:
	var box := StyleBoxFlat.new()
	box.bg_color = bg
	box.border_color = border
	box.set_border_width_all(border_width)
	box.set_corner_radius_all(4)
	box.content_margin_left = 10
	box.content_margin_right = 10
	box.content_margin_top = 3
	box.content_margin_bottom = 3
	return box
