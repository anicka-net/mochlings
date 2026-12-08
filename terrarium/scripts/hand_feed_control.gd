extends PanelContainer

# HandFeedControl: Compact hand-feeding caretaker affordance.
# Architectural Invariants:
# - Presentation-only: authoritative backend decides can_feed, reason, and offered entity.
# - Explicit player assistance, never a neural decision or model learning.
# - No privileged simulator-semantic leakage.
# - Avoid mutating care_card.gd contract.
# - Hides safely when snapshot 'care' is missing (legacy 1.4/1.5 without care).
# - Hides whenever F1/F2/F3 inspector panels are open.
# - Emits command: {command: "hand_feed", mochling_id: selected_id, entity_id: row.entity_id}
#   (main.gd attaches player_seq via _send_command).

signal hand_feed_requested(mochling_id: String, entity_id: String)

var _lbl_header: Label = null
var _btn_feed: Button = null
var _lbl_reason: Label = null
var _lbl_last_feed: Label = null
var _lbl_ack_error: Label = null

var _selected_mochling_id: String = ""
var _current_entity_id: String = ""
var _has_care_data: bool = false
var _command_in_flight: bool = false
var _moss_accent_tex: Texture2D = null


func _load_moss_accent() -> Texture2D:
	var p := "res://art/ui/panel_corner_moss.svg"
	if not FileAccess.file_exists(p):
		return null
	var svg_text := FileAccess.get_file_as_string(p)
	if svg_text.is_empty():
		return null
	var img := Image.new()
	if img.load_svg_from_string(svg_text, 1.0) != OK:
		return null
	return ImageTexture.create_from_image(img)


func _draw() -> void:
	if _moss_accent_tex != null:
		draw_texture_rect(_moss_accent_tex, Rect2(Vector2(size.x - 46.0, 1.0), Vector2(40.0, 20.0)), false, Color(1.0, 1.0, 1.0, 0.78))

func _init() -> void:
	name = "HandFeedControl"
	visible = false
	position = Vector2(16, 440)
	size = Vector2(280, 110)
	custom_minimum_size = Vector2(280, 110)

	var style = StyleBoxFlat.new()
	style.bg_color = Color(0.11, 0.14, 0.115, 0.90)
	style.border_color = Color(0.36, 0.44, 0.34, 0.92)
	style.set_border_width_all(1)
	style.border_width_top = 2
	style.set_corner_radius_all(8)
	style.shadow_color = Color(0.0, 0.0, 0.0, 0.32)
	style.shadow_size = 6
	style.content_margin_left = 11
	style.content_margin_top = 9
	style.content_margin_right = 11
	style.content_margin_bottom = 9
	add_theme_stylebox_override("panel", style)
	_moss_accent_tex = _load_moss_accent()

	var vbox = VBoxContainer.new()
	vbox.name = "VBox"
	vbox.add_theme_constant_override("separation", 3)
	add_child(vbox)

	_lbl_header = Label.new()
	_lbl_header.name = "LblHeader"
	_lbl_header.text = "Caretaker Feeding"
	_lbl_header.add_theme_color_override("font_color", Color(0.95, 0.95, 0.98))
	_lbl_header.add_theme_font_size_override("font_size", 12)
	vbox.add_child(_lbl_header)

	var hs = HSeparator.new()
	var hs_style = StyleBoxLine.new()
	hs_style.color = Color(0.36, 0.44, 0.34, 0.55)
	hs.add_theme_stylebox_override("separator", hs_style)
	vbox.add_child(hs)

	var hbox = HBoxContainer.new()
	hbox.name = "HBoxFeed"
	hbox.add_theme_constant_override("separation", 6)
	vbox.add_child(hbox)

	_btn_feed = Button.new()
	_btn_feed.name = "BtnFeed"
	_btn_feed.text = "Hand-feed (F6)"
	_btn_feed.tooltip_text = "Move the hand beside this Mochling and nearby food, then press F6. Uses one real food item."
	_btn_feed.disabled = true
	_btn_feed.custom_minimum_size = Vector2(90, 24)
	_btn_feed.pressed.connect(_on_btn_feed_pressed)
	hbox.add_child(_btn_feed)

	_lbl_reason = Label.new()
	_lbl_reason.name = "LblReason"
	_lbl_reason.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_reason.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_reason.add_theme_color_override("font_color", Color(0.85, 0.88, 0.9))
	_lbl_reason.add_theme_font_size_override("font_size", 11)
	hbox.add_child(_lbl_reason)

	_lbl_last_feed = Label.new()
	_lbl_last_feed.name = "LblLastFeed"
	_lbl_last_feed.add_theme_color_override("font_color", Color(0.72, 0.86, 0.78))
	_lbl_last_feed.add_theme_font_size_override("font_size", 10)
	_lbl_last_feed.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	vbox.add_child(_lbl_last_feed)

	_lbl_ack_error = Label.new()
	_lbl_ack_error.name = "LblAckError"
	_lbl_ack_error.add_theme_color_override("font_color", Color(0.95, 0.45, 0.45))
	_lbl_ack_error.add_theme_font_size_override("font_size", 10)
	_lbl_ack_error.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_ack_error.visible = false
	vbox.add_child(_lbl_ack_error)


func clear_all() -> void:
	_has_care_data = false
	_current_entity_id = ""
	_btn_feed.disabled = true
	_lbl_reason.text = ""
	_lbl_last_feed.text = ""
	_lbl_ack_error.visible = false
	_lbl_ack_error.text = ""
	_command_in_flight = false


func has_care_data() -> bool:
	return _has_care_data


func show_ack_error(msg: String) -> void:
	_command_in_flight = false
	if msg.is_empty():
		_lbl_ack_error.visible = false
		_lbl_ack_error.text = ""
	else:
		_lbl_ack_error.visible = true
		_lbl_ack_error.text = "Feed rejected: %s" % msg


func update_care(projected_state: Dictionary, selected_id: String) -> void:
	# A new snapshot has arrived: clear in-flight disable lock
	_command_in_flight = false
	_has_care_data = false

	# Track selection changes
	if _selected_mochling_id != selected_id:
		_selected_mochling_id = selected_id
		show_ack_error("")

	if projected_state.is_empty():
		clear_all()
		return

	# Snapshot-level care contract: care = { actors: [...], events: [...] }
	var raw_care = projected_state.get("care", null)
	if not (raw_care is Dictionary) or raw_care.is_empty():
		# Care is missing or empty -> safely hide
		clear_all()
		return

	_has_care_data = true

	# 1. Ingest events to update last caretaker feeds per actor
	# Rebuild from each authoritative snapshot, including reset/load with no events.
	var last_feed_by_actor: Dictionary = {}
	var raw_events = raw_care.get("events", [])
	if raw_events is Array:
		for ev in raw_events:
			if ev is Dictionary and str(ev.get("source", "")) == "caretaker" and str(ev.get("kind", "")) == "hand_feed":
				var m_id = str(ev.get("mochling_id", ""))
				if not m_id.is_empty():
					last_feed_by_actor[m_id] = ev

	# 2. Find actor entry matching selected_id (or first if selected_id empty)
	var raw_actors = raw_care.get("actors", [])
	var matched_row: Dictionary = {}
	if raw_actors is Array and not raw_actors.is_empty():
		for act in raw_actors:
			if act is Dictionary:
				var a_id = str(act.get("mochling_id", ""))
				if not _selected_mochling_id.is_empty() and a_id == _selected_mochling_id:
					matched_row = act
					break
		# If none matched by id but list not empty, take the first entry if selected is empty
		if matched_row.is_empty() and _selected_mochling_id.is_empty() and raw_actors[0] is Dictionary:
			matched_row = raw_actors[0]

	if matched_row.is_empty():
		# No entry for selected actor
		_current_entity_id = ""
		_btn_feed.disabled = true
		_lbl_reason.text = "No care data for selected Mochling"
	else:
		if _selected_mochling_id.is_empty():
			_selected_mochling_id = str(matched_row.get("mochling_id", ""))
		var can_feed = bool(matched_row.get("can_feed", false))
		var reason = str(matched_row.get("reason", "")).strip_edges()
		var cue = str(matched_row.get("cue", "")).strip_edges()
		_current_entity_id = str(matched_row.get("entity_id", "")).strip_edges()

		if can_feed:
			_btn_feed.disabled = false
			var hint = str(matched_row.get("hint", "")).strip_edges()
			if not cue.is_empty() and not hint.is_empty():
				_lbl_reason.text = "Nearby: %s \u00b7 %s" % [cue, hint]
			elif not cue.is_empty():
				_lbl_reason.text = "Nearby: %s" % cue
			elif not hint.is_empty():
				_lbl_reason.text = hint
			else:
				_lbl_reason.text = "Ready to feed"
		else:
			_btn_feed.disabled = true
			if not reason.is_empty():
				_lbl_reason.text = reason
			elif not cue.is_empty():
				_lbl_reason.text = "Nearby: %s" % cue
			else:
				_lbl_reason.text = "Cannot feed"

	# 3. Update last feed display scoped to selected_mochling_id
	var effective_id = _selected_mochling_id
	if effective_id.is_empty() and not matched_row.is_empty():
		effective_id = str(matched_row.get("mochling_id", ""))

	if not effective_id.is_empty() and last_feed_by_actor.has(effective_id):
		var last_ev: Dictionary = last_feed_by_actor[effective_id]
		var t_val = last_ev.get("sim_time", null)
		if t_val is float or t_val is int:
			_lbl_last_feed.text = "Hand-fed at %.1fs" % float(t_val)
		else:
			_lbl_last_feed.text = "Hand-fed"
	else:
		_lbl_last_feed.text = ""


func _on_btn_feed_pressed() -> void:
	if _btn_feed.disabled or _command_in_flight:
		return
	if _current_entity_id.is_empty():
		return

	# Disable button immediately upon click until new snapshot arrives
	_btn_feed.disabled = true
	show_ack_error("")
	_command_in_flight = true

	# Emit signal with exact payload arguments
	hand_feed_requested.emit(_selected_mochling_id, _current_entity_id)


func _unhandled_key_input(event: InputEvent) -> void:
	# Keep the physical hand beside the creature while activating the UI.
	if visible and event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_F6:
		_on_btn_feed_pressed()
		get_viewport().set_input_as_handled()


# Helper getters for test inspection
func get_button() -> Button:
	return _btn_feed


func is_feed_button_disabled() -> bool:
	return _btn_feed.disabled if _btn_feed else true


func get_reason_text() -> String:
	return _lbl_reason.text if _lbl_reason else ""


func get_last_feed_text() -> String:
	return _lbl_last_feed.text if _lbl_last_feed else ""


func get_ack_error_text() -> String:
	return _lbl_ack_error.text if _lbl_ack_error else ""


func get_current_entity_id() -> String:
	return _current_entity_id
