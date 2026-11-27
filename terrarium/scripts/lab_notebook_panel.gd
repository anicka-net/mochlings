extends PanelContainer

# LabNotebookPanel: dark-translucent Living Lab hypothesis notebook.
# Epistemic rules preserved verbatim:
# - The notebook never claims what the creature "wanted". A prediction is the
#   player's hypothesis; Step & Check compares it against BOTH what the brain
#   proposed and what the world executed.
# - Backend commands (memory toggle, garden mode) are requested honestly and
#   wait for player_ack / world-state verification instead of faking success.

signal command_requested(cmd: Dictionary)
signal inspect_why_requested()
signal close_requested()

const InspectorStyle = preload("res://scripts/inspector_panel_style.gd")

const ACCENT := InspectorStyle.ACCENT
const ACTIVE := InspectorStyle.ACTIVE
const TEXT_MAIN := InspectorStyle.TEXT_MAIN
const TEXT_DIM := InspectorStyle.TEXT_DIM
const WARN := InspectorStyle.WARN

const PANEL_MAX_WIDTH := 312.0
const PANEL_MIN_WIDTH := 220.0
const PANEL_MAX_HEIGHT := 428.0
const PANEL_MIN_HEIGHT := 140.0
const VIEWPORT_MARGIN := 8.0
const TOP_BAR_CLEARANCE := 36.0
const DOCK_RIGHT_MARGIN := 16.0
const OBSTACLE_GAP := 10.0
const SCROLL_WHEEL_STEP := 28.0

const HYPOTHESIS_VERBS := ["WAIT", "APPROACH", "EAT", "PUSH", "RETREAT", "LOOK"]
const TALK_NOTE := "Pick a verb, then Step & Check."
const MAX_RECENT_FRAMES := 16
const MAX_SEEN_RESOLVED_KEYS := 64
const FIELD_NOTES_NOTE := "field notes"

var _selected_actor_id: String = ""
var _hypothesis_verb: String = ""
var _pending_prediction: Dictionary = {}
var _last_check_attribution: Dictionary = {}
var _last_check_text: String = ""
var _last_world_id: String = ""
var _last_timeline_epoch: int = -1
var _last_actor_action_event_seq: Dictionary = {}
var _last_actor_decision_tick: Dictionary = {}
var _recent_frames: Array[Dictionary] = []
var _seen_resolved_keys: Array[String] = []

var _memory_enabled: bool = true
var _memory_pending: bool = false
var _memory_requested: bool = true

var _garden_mode: String = ""
var _garden_mode_requested: String = ""
var _garden_pending: bool = false
var _garden_present: int = -1 # -1 unknown, 0 absent, 1 active

# WS-5 Field Notes: purely observational milestones projected by the backend
# care view. The notebook only renders what the state carries; it never infers
# an achievement itself.
var _field_notes_box: VBoxContainer
var _field_notes_toggle: Button
var _field_notes_list: VBoxContainer
var _field_notes_expanded: bool = true
var _field_notes_labels: Array[Label] = []

var _cached_avoid_rects: Array = []

var _lbl_actor: Label
var _lbl_check: Label
var _check_card: PanelContainer
var _lbl_command_status: Label
var _scroll_box: ScrollContainer
var _root_vbox: VBoxContainer
var _header_box: VBoxContainer
var _vbox: VBoxContainer
var _verb_buttons: Dictionary = {}
var _btn_close: Button
var _btn_step_check: Button
var _btn_inspect_why: Button
var _btn_memory: Button
var _btn_garden: Button


func _init() -> void:
	name = "LabNotebookPanel"
	visible = false
	z_index = 2
	mouse_filter = Control.MOUSE_FILTER_STOP
	set_anchors_preset(Control.PRESET_TOP_LEFT)
	custom_minimum_size = Vector2.ZERO
	_build_ui()


func _ready() -> void:
	_apply_viewport_layout()
	var vp := get_viewport()
	if vp and not vp.size_changed.is_connected(_on_viewport_size_changed):
		vp.size_changed.connect(_on_viewport_size_changed)
	if not visibility_changed.is_connected(_on_visibility_changed):
		visibility_changed.connect(_on_visibility_changed)


func _on_viewport_size_changed() -> void:
	_apply_viewport_layout()


func _on_visibility_changed() -> void:
	if visible:
		call_deferred("_apply_viewport_layout")
	else:
		release_notebook_focus()


func release_notebook_focus() -> void:
	var vp := get_viewport()
	if vp == null:
		return
	var fo := vp.gui_get_focus_owner()
	if fo != null and (fo == self or is_ancestor_of(fo)):
		fo.release_focus()


func has_focus_within() -> bool:
	if not visible:
		return false
	var vp := get_viewport()
	if vp == null:
		return false
	var fo := vp.gui_get_focus_owner()
	return fo != null and (fo == self or is_ancestor_of(fo))


func set_avoid_rects(rects: Array) -> void:
	_cached_avoid_rects = rects.duplicate()
	_apply_viewport_layout()


func _build_ui() -> void:
	add_theme_stylebox_override("panel", InspectorStyle.make_panel_stylebox())

	_root_vbox = VBoxContainer.new()
	_root_vbox.name = "RootVBox"
	_root_vbox.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_root_vbox.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_root_vbox.add_theme_constant_override("separation", 6)
	_root_vbox.mouse_filter = Control.MOUSE_FILTER_PASS
	add_child(_root_vbox)

	# Pinned header stays visible even while the experiment controls scroll.
	_header_box = VBoxContainer.new()
	_header_box.name = "HeaderBox"
	_header_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_header_box.add_theme_constant_override("separation", 3)
	_header_box.mouse_filter = Control.MOUSE_FILTER_PASS
	_root_vbox.add_child(_header_box)

	var header_row := HBoxContainer.new()
	header_row.name = "HeaderRow"
	header_row.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	header_row.mouse_filter = Control.MOUSE_FILTER_PASS
	_header_box.add_child(header_row)

	var lbl_header := Label.new()
	lbl_header.name = "HeaderLabel"
	lbl_header.text = "Lab Notebook"
	lbl_header.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	lbl_header.add_theme_color_override("font_color", TEXT_MAIN)
	lbl_header.add_theme_font_size_override("font_size", 14)
	header_row.add_child(lbl_header)

	_btn_close = Button.new()
	_btn_close.name = "BtnClose"
	_btn_close.text = "×"
	_btn_close.tooltip_text = "Close Lab Notebook (N)"
	_btn_close.focus_mode = Control.FOCUS_ALL
	_btn_close.mouse_filter = Control.MOUSE_FILTER_PASS
	_btn_close.custom_minimum_size = Vector2(24, 22)
	InspectorStyle.style_button(_btn_close, true, false)
	_btn_close.pressed.connect(_on_close_pressed)
	_wire_child_input(_btn_close)
	header_row.add_child(_btn_close)

	_lbl_actor = Label.new()
	_lbl_actor.name = "ActorLabel"
	_lbl_actor.text = "Actor: —"
	_lbl_actor.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_actor.add_theme_color_override("font_color", TEXT_DIM)
	_lbl_actor.add_theme_font_size_override("font_size", 11)
	_header_box.add_child(_lbl_actor)

	_header_box.add_child(InspectorStyle.make_divider())

	# Scrollable body keeps controls accessible at every supported window size.
	_scroll_box = ScrollContainer.new()
	_scroll_box.name = "Scroll"
	_scroll_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_scroll_box.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_scroll_box.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_scroll_box.vertical_scroll_mode = ScrollContainer.SCROLL_MODE_AUTO
	_scroll_box.follow_focus = true
	_scroll_box.mouse_filter = Control.MOUSE_FILTER_PASS
	InspectorStyle.style_scrollbar(_scroll_box)
	_scroll_box.gui_input.connect(_on_scroll_gui_input)
	_root_vbox.add_child(_scroll_box)

	_vbox = VBoxContainer.new()
	_vbox.name = "VBox"
	_vbox.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_vbox.add_theme_constant_override("separation", 6)
	_vbox.mouse_filter = Control.MOUSE_FILTER_PASS
	_scroll_box.add_child(_vbox)

	var lbl_predict := Label.new()
	lbl_predict.name = "PredictLabel"
	lbl_predict.text = "Predict next action"
	lbl_predict.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	lbl_predict.add_theme_color_override("font_color", TEXT_MAIN)
	lbl_predict.add_theme_font_size_override("font_size", 12)
	_vbox.add_child(lbl_predict)

	var chips := HFlowContainer.new()
	chips.name = "VerbChips"
	chips.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	chips.add_theme_constant_override("h_separation", 5)
	chips.add_theme_constant_override("v_separation", 5)
	chips.mouse_filter = Control.MOUSE_FILTER_PASS
	_vbox.add_child(chips)
	for verb in HYPOTHESIS_VERBS:
		var btn := Button.new()
		btn.name = verb
		btn.text = verb
		btn.toggle_mode = true
		btn.tooltip_text = "Record your hypothesis: the next decision will be %s." % verb
		btn.focus_mode = Control.FOCUS_ALL
		btn.mouse_filter = Control.MOUSE_FILTER_PASS
		_style_chip(btn, false)
		btn.toggled.connect(func(pressed: bool) -> void: _on_verb_toggled(verb, pressed))
		_wire_child_input(btn)
		chips.add_child(btn)
		_verb_buttons[verb] = btn

	_btn_step_check = _make_button("Step & Check")
	_btn_step_check.name = "StepCheckButton"
	_btn_step_check.tooltip_text = "Advance one tick, then compare your hypothesis to the proposed AND executed action."
	_btn_step_check.pressed.connect(_on_step_check_pressed)
	_vbox.add_child(_btn_step_check)

	_check_card = PanelContainer.new()
	_check_card.name = "CheckReadoutCard"
	_check_card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_check_card.mouse_filter = Control.MOUSE_FILTER_PASS
	_check_card.add_theme_stylebox_override("panel", InspectorStyle.make_card_stylebox(Color(ACCENT, 0.45)))
	_vbox.add_child(_check_card)

	_lbl_check = Label.new()
	_lbl_check.name = "CheckLabel"
	_lbl_check.text = TALK_NOTE
	_lbl_check.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_check.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_check.add_theme_color_override("font_color", TEXT_DIM)
	_lbl_check.add_theme_font_size_override("font_size", 11)
	_check_card.add_child(_lbl_check)

	_vbox.add_child(InspectorStyle.make_divider())

	_btn_inspect_why = _make_button("Inspect Why")
	_btn_inspect_why.name = "InspectWhyButton"
	_btn_inspect_why.tooltip_text = "Open the assembled explanation card for the latest decision (E)."
	_btn_inspect_why.pressed.connect(func() -> void: inspect_why_requested.emit())
	_vbox.add_child(_btn_inspect_why)

	_btn_memory = _make_button("Memory: ON (H2)")
	_btn_memory.name = "MemoryButton"
	_btn_memory.toggle_mode = true
	_btn_memory.button_pressed = true
	_btn_memory.tooltip_text = "H2 ablation: enable or disable the selected actor's memory writes."
	InspectorStyle.style_button(_btn_memory, false, true)
	_btn_memory.toggled.connect(_on_memory_toggled)
	_vbox.add_child(_btn_memory)

	_btn_garden = _make_button("Garden: Visible (g1)")
	_btn_garden.name = "GardenButton"
	_btn_garden.tooltip_text = "g1_visible: ripeness is perceptible. g2_hidden: the creature cannot perceive ripeness."
	_btn_garden.pressed.connect(_on_garden_pressed)
	_vbox.add_child(_btn_garden)

	_lbl_command_status = Label.new()
	_lbl_command_status.name = "CommandStatusLabel"
	_lbl_command_status.visible = false
	_lbl_command_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_command_status.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_command_status.add_theme_color_override("font_color", TEXT_DIM)
	_lbl_command_status.add_theme_font_size_override("font_size", 11)
	_vbox.add_child(_lbl_command_status)

	# WS-5 Field Notes: a compact collapsible checklist of observational
	# milestones. Hidden until the backend projects milestone data, so legacy
	# snapshots render exactly as before.
	_field_notes_box = VBoxContainer.new()
	_field_notes_box.name = "FieldNotesBox"
	_field_notes_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_field_notes_box.add_theme_constant_override("separation", 3)
	_field_notes_box.mouse_filter = Control.MOUSE_FILTER_PASS
	_field_notes_box.visible = false
	_vbox.add_child(_field_notes_box)

	_field_notes_box.add_child(InspectorStyle.make_divider())

	_field_notes_toggle = Button.new()
	_field_notes_toggle.name = "FieldNotesToggle"
	_field_notes_toggle.text = "Field Notes ▾"
	_field_notes_toggle.toggle_mode = true
	_field_notes_toggle.button_pressed = true
	_field_notes_toggle.tooltip_text = "Show or hide the observational Field Notes checklist."
	_field_notes_toggle.focus_mode = Control.FOCUS_ALL
	_field_notes_toggle.mouse_filter = Control.MOUSE_FILTER_PASS
	_field_notes_toggle.clip_text = true
	_field_notes_toggle.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	InspectorStyle.style_button(_field_notes_toggle, false, _field_notes_expanded)
	_field_notes_toggle.toggled.connect(_on_field_notes_toggled)
	_wire_child_input(_field_notes_toggle)
	_field_notes_box.add_child(_field_notes_toggle)

	_field_notes_list = VBoxContainer.new()
	_field_notes_list.name = "FieldNotesList"
	_field_notes_list.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_field_notes_list.add_theme_constant_override("separation", 1)
	_field_notes_list.mouse_filter = Control.MOUSE_FILTER_PASS
	_field_notes_box.add_child(_field_notes_list)


func _make_button(p_text: String) -> Button:
	var btn := Button.new()
	btn.text = p_text
	btn.focus_mode = Control.FOCUS_ALL
	btn.mouse_filter = Control.MOUSE_FILTER_PASS
	btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn.clip_text = true
	InspectorStyle.style_button(btn, false, false)
	_wire_child_input(btn)
	return btn


func _style_chip(btn: Button, selected: bool) -> void:
	InspectorStyle.style_button(btn, true, selected)


func _wire_child_input(ctrl: Control) -> void:
	ctrl.gui_input.connect(_on_child_gui_input)


func _on_child_gui_input(event: InputEvent) -> void:
	_route_gui_event(event, true)


func _on_scroll_gui_input(event: InputEvent) -> void:
	_route_gui_event(event, false)


func _gui_input(event: InputEvent) -> void:
	_route_gui_event(event, false)


func _route_gui_event(event: InputEvent, allow_left_click: bool) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP or mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_handle_wheel_event(mb)
			return
		if not allow_left_click or mb.button_index != MOUSE_BUTTON_LEFT:
			_consume_event()
			return
	elif event is InputEventMouseMotion:
		# Prevent pointer hover/motion inside the notebook from moving the world hand behind it.
		_consume_event()
		return
	elif event is InputEventKey and event.pressed:
		_handle_focused_key_event(event as InputEventKey)


func _handle_wheel_event(mb: InputEventMouseButton) -> void:
	if mb.pressed and _scroll_box != null:
		var delta := SCROLL_WHEEL_STEP * maxf(1.0, mb.factor)
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP:
			_scroll_box.scroll_vertical = maxi(0, _scroll_box.scroll_vertical - int(round(delta)))
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			var vbar := _scroll_box.get_v_scroll_bar()
			var max_scroll := int(maxf(0.0, vbar.max_value - vbar.page)) if vbar else 0
			_scroll_box.scroll_vertical = mini(max_scroll, _scroll_box.scroll_vertical + int(round(delta)))
	_consume_event()


func _handle_focused_key_event(ke: InputEventKey) -> void:
	if not visible:
		return
	if ke.keycode == KEY_ESCAPE:
		release_notebook_focus()
		_consume_event()
		return
	if ke.keycode in [KEY_UP, KEY_DOWN, KEY_PAGEUP, KEY_PAGEDOWN, KEY_HOME, KEY_END]:
		if _scroll_box != null:
			var vbar := _scroll_box.get_v_scroll_bar()
			var max_scroll := int(maxf(0.0, vbar.max_value - vbar.page)) if vbar else 0
			var page_step := int(maxf(SCROLL_WHEEL_STEP, (vbar.page * 0.8) if vbar else 120.0))
			if ke.keycode == KEY_UP:
				_scroll_box.scroll_vertical = maxi(0, _scroll_box.scroll_vertical - int(SCROLL_WHEEL_STEP))
			elif ke.keycode == KEY_DOWN:
				_scroll_box.scroll_vertical = mini(max_scroll, _scroll_box.scroll_vertical + int(SCROLL_WHEEL_STEP))
			elif ke.keycode == KEY_PAGEUP:
				_scroll_box.scroll_vertical = maxi(0, _scroll_box.scroll_vertical - page_step)
			elif ke.keycode == KEY_PAGEDOWN:
				_scroll_box.scroll_vertical = mini(max_scroll, _scroll_box.scroll_vertical + page_step)
			elif ke.keycode == KEY_HOME:
				_scroll_box.scroll_vertical = 0
			elif ke.keycode == KEY_END:
				_scroll_box.scroll_vertical = max_scroll
		_consume_event()
		return
	if ke.keycode in [KEY_LEFT, KEY_RIGHT]:
		_step_focus_horizontal(1 if ke.keycode == KEY_RIGHT else -1)
		_consume_event()
		return
	if ke.keycode == KEY_SPACE or ke.keycode == KEY_ENTER or ke.keycode == KEY_KP_ENTER:
		var vp := get_viewport()
		var fo := vp.gui_get_focus_owner() if vp else null
		if fo is BaseButton:
			var btn := fo as BaseButton
			if not btn.disabled and not ke.echo:
				if btn.toggle_mode:
					btn.button_pressed = not btn.button_pressed
				else:
					btn.pressed.emit()
		_consume_event()


func _step_focus_horizontal(dir: int) -> void:
	var chips := _vbox.get_node_or_null("VerbChips") if _vbox else null
	if chips == null:
		return
	var vp := get_viewport()
	var fo := vp.gui_get_focus_owner() if vp else null
	if fo == null or not chips.is_ancestor_of(fo):
		return
	var children := chips.get_children()
	var idx := children.find(fo)
	if idx == -1 or children.is_empty():
		return
	var next_idx := wrapi(idx + dir, 0, children.size())
	var next_ctrl := children[next_idx] as Control
	if next_ctrl:
		next_ctrl.grab_focus()


func _consume_event() -> void:
	accept_event()
	var vp := get_viewport()
	if vp:
		vp.set_input_as_handled()


func _on_close_pressed() -> void:
	if close_requested.get_connections().size() > 0:
		close_requested.emit()
	else:
		visible = false


# Responsive placement + viewport clamping. Can be called with explicit
# `viewport_size` and `avoid_rects` in headless tests or automatically via resize.
func _apply_viewport_layout(viewport_size: Vector2 = Vector2.ZERO, avoid_rects: Variant = null) -> void:
	if avoid_rects is Array:
		_cached_avoid_rects = (avoid_rects as Array).duplicate()
	var vp: Vector2 = viewport_size if viewport_size != Vector2.ZERO else get_viewport_rect().size
	if vp.x <= 0.0 or vp.y <= 0.0:
		return

	var safe_left := VIEWPORT_MARGIN
	var safe_right := maxf(safe_left + 40.0, vp.x - VIEWPORT_MARGIN)
	var max_w := maxf(40.0, safe_right - safe_left)
	var min_w := minf(PANEL_MIN_WIDTH, max_w)
	var target_w := minf(PANEL_MAX_WIDTH, vp.x * 0.46) if vp.x < 720.0 else PANEL_MAX_WIDTH
	var width := clampf(target_w, min_w, max_w)

	var content_h := 396.0
	if _header_box and _vbox:
		content_h = _header_box.get_combined_minimum_size().y + _vbox.get_combined_minimum_size().y + 38.0
	var ideal_h := clampf(content_h, 240.0, PANEL_MAX_HEIGHT)

	var safe_top := minf(TOP_BAR_CLEARANCE, maxf(VIEWPORT_MARGIN, vp.y - PANEL_MIN_HEIGHT - VIEWPORT_MARGIN))
	var safe_bottom := maxf(safe_top + 40.0, vp.y - VIEWPORT_MARGIN)

	# Build candidate (x, width) slots: right dock first, then directly left
	# or right of existing obstacles (with adaptive narrower width down to
	# PANEL_MIN_WIDTH when fitting between a left HUD column and the shelf).
	var x_right := clampf(vp.x - DOCK_RIGHT_MARGIN - width, safe_left, maxf(safe_left, safe_right - width))
	var cand_slots: Array[Vector2] = [Vector2(x_right, width)]
	for raw_r in _cached_avoid_rects:
		if raw_r is Rect2:
			var r := raw_r as Rect2
			if r.position.x <= vp.x and r.end.x >= x_right - OBSTACLE_GAP:
				var x_left_of := r.position.x - OBSTACLE_GAP - width
				if x_left_of >= safe_left - 0.5:
					_append_slot_if_new(cand_slots, clampf(x_left_of, safe_left, maxf(safe_left, safe_right - width)), width)
			var x_right_of := r.end.x + OBSTACLE_GAP
			if x_right_of + min_w <= safe_right + 0.5:
				var fit_w := clampf(safe_right - x_right_of, min_w, width)
				_append_slot_if_new(cand_slots, x_right_of, fit_w)
				# Also fit cleanly between this left obstacle and any right-side obstacle.
				for raw_other in _cached_avoid_rects:
					if raw_other is Rect2:
						var ro := raw_other as Rect2
						if ro.position.x > x_right_of + min_w + OBSTACLE_GAP:
							var btw_w := clampf(ro.position.x - OBSTACLE_GAP - x_right_of, min_w, width)
							_append_slot_if_new(cand_slots, x_right_of, btw_w)
	var x_left_dock := clampf(16.0, safe_left, maxf(safe_left, safe_right - width))
	_append_slot_if_new(cand_slots, x_left_dock, width)

	var best_rect := Rect2(x_right, safe_top, width, minf(ideal_h, safe_bottom - safe_top))
	var best_score := -1.0e18

	for col_idx in range(cand_slots.size()):
		var cx: float = cand_slots[col_idx].x
		var cw: float = cand_slots[col_idx].y
		var x_pref_bonus := 40.0 if col_idx == 0 else (25.0 if absf(cw - width) < 2.0 else 10.0)
		var bands := _free_y_bands(cx, cw, safe_top, safe_bottom)
		for band in bands:
			var band_top := float(band.x)
			var band_bottom := float(band.y)
			var band_h := band_bottom - band_top
			if band_h < 40.0:
				continue
			var h := minf(ideal_h, band_h)
			var candidate := Rect2(cx, band_top, cw, h)
			var overlap_area := _total_overlap_area(candidate)
			var usable_bonus := 5000.0 if h >= PANEL_MIN_HEIGHT else 0.0
			var height_score := minf(h, ideal_h) * 2.0
			var score := usable_bonus + height_score + x_pref_bonus - overlap_area * 100.0
			if score > best_score:
				best_score = score
				best_rect = candidate

		# Also evaluate clamped full-span fallback in this column if every band was tight.
		var fallback_h := minf(ideal_h, safe_bottom - safe_top)
		for fy in [safe_top, maxf(safe_top, safe_bottom - fallback_h)]:
			var fb := Rect2(cx, fy, cw, fallback_h)
			var fb_overlap := _total_overlap_area(fb)
			var fb_score := minf(fallback_h, ideal_h) + x_pref_bonus - fb_overlap * 100.0
			if fb_overlap < 1.0:
				fb_score += 5000.0 if fallback_h >= PANEL_MIN_HEIGHT else 0.0
			if fb_score > best_score:
				best_score = fb_score
				best_rect = fb

	# Final unconditional clamp inside viewport.
	best_rect.size.x = minf(best_rect.size.x, maxf(40.0, vp.x - 2.0 * VIEWPORT_MARGIN))
	best_rect.size.y = minf(best_rect.size.y, maxf(40.0, vp.y - VIEWPORT_MARGIN - minf(safe_top, VIEWPORT_MARGIN)))
	best_rect.position.x = clampf(best_rect.position.x, safe_left, maxf(safe_left, safe_right - best_rect.size.x))
	best_rect.position.y = clampf(best_rect.position.y, safe_top if safe_top + best_rect.size.y <= vp.y - VIEWPORT_MARGIN else VIEWPORT_MARGIN, maxf(VIEWPORT_MARGIN, vp.y - VIEWPORT_MARGIN - best_rect.size.y))

	offset_left = best_rect.position.x
	offset_top = best_rect.position.y
	offset_right = best_rect.position.x + best_rect.size.x
	offset_bottom = best_rect.position.y + best_rect.size.y
	position = best_rect.position
	size = best_rect.size


func _append_slot_if_new(arr: Array[Vector2], cx: float, cw: float) -> void:
	for item in arr:
		if absf(item.x - cx) < 2.0 and absf(item.y - cw) < 2.0:
			return
	arr.append(Vector2(cx, cw))


func _free_y_bands(x: float, width: float, safe_top: float, safe_bottom: float) -> Array[Vector2]:
	var blocked: Array[Vector2] = []
	for raw_r in _cached_avoid_rects:
		if not (raw_r is Rect2):
			continue
		var r := raw_r as Rect2
		if not r.has_area():
			continue
		# Horizontal overlap check with small padding.
		if x < r.end.x + OBSTACLE_GAP * 0.5 and x + width > r.position.x - OBSTACLE_GAP * 0.5:
			var b_top := maxf(safe_top, r.position.y - OBSTACLE_GAP)
			var b_bot := minf(safe_bottom, r.end.y + OBSTACLE_GAP)
			if b_bot > b_top:
				blocked.append(Vector2(b_top, b_bot))
	if blocked.is_empty():
		return [Vector2(safe_top, safe_bottom)]
	blocked.sort_custom(func(a: Vector2, b: Vector2) -> bool: return a.x < b.x)
	var free: Array[Vector2] = []
	var cursor := safe_top
	for seg in blocked:
		if seg.x > cursor + 1.0:
			free.append(Vector2(cursor, seg.x))
		cursor = maxf(cursor, seg.y)
	if safe_bottom > cursor + 1.0:
		free.append(Vector2(cursor, safe_bottom))
	return free


func _total_overlap_area(cand: Rect2) -> float:
	var total := 0.0
	for raw_r in _cached_avoid_rects:
		if raw_r is Rect2:
			var r := (raw_r as Rect2).grow(OBSTACLE_GAP * 0.5)
			var inter := cand.intersection(r)
			if inter.has_area():
				total += inter.get_area()
	return total


func _on_verb_toggled(verb: String, pressed: bool) -> void:
	if pressed:
		_hypothesis_verb = verb
		for other in _verb_buttons.keys():
			var other_btn: Button = _verb_buttons[other]
			if other != verb and other_btn.button_pressed:
				other_btn.set_pressed_no_signal(false)
			_style_chip(other_btn, other == verb)
	else:
		if _hypothesis_verb == verb:
			_hypothesis_verb = ""
		_style_chip(_verb_buttons[verb], false)


func _on_step_check_pressed() -> void:
	var target_actor := _selected_actor_id if _selected_actor_id != "" else "mochi-1"
	var cmd: Dictionary = {"command": "step"}
	if not _selected_actor_id.is_empty():
		cmd["mochling_id"] = _selected_actor_id
	command_requested.emit(cmd)
	var req_seq := int(cmd.get("player_seq", 0))
	if _hypothesis_verb == "":
		_pending_prediction.clear()
		return
	_pending_prediction = {
		"hypothesis_verb": _hypothesis_verb,
		"request_seq": req_seq,
		"actor_id": target_actor,
		"world_id": _last_world_id,
		"timeline_epoch": _last_timeline_epoch,
		"baseline_action_event_seq": int(_last_actor_action_event_seq.get(target_actor, 0)),
		"baseline_decision_tick": int(_last_actor_decision_tick.get(target_actor, 0)),
		"ack_received": false,
		"ack_decision_occurred": false,
		"ack_world_id": "",
		"ack_timeline_epoch": -1,
		"ack_actor_id": "",
		"ack_action_event_seq": 0,
		"ack_decision_tick": 0,
		"ack_proposed": {},
		"ack_executed": {},
		"ack_status": "",
		"ack_execution_source": "",
	}
	var seq_tag := " [req #%d]" % req_seq if req_seq > 0 else ""
	_lbl_check.text = "Hypothesis: %s (%s%s) — stepping..." % [_hypothesis_verb, target_actor, seq_tag]
	_lbl_check.add_theme_color_override("font_color", TEXT_MAIN)
	_check_card.add_theme_stylebox_override("panel", InspectorStyle.make_card_stylebox(Color(ACTIVE, 0.70)))


func _on_memory_toggled(enabled: bool) -> void:
	_memory_pending = true
	_memory_requested = enabled
	_btn_memory.text = "Memory: requesting %s..." % ("ON" if enabled else "OFF")
	_set_command_status("Waiting for backend ACK (H2)...", false)
	var cmd: Dictionary = {"command": "set_memory_enabled", "enabled": enabled}
	if not _selected_actor_id.is_empty():
		cmd["actor_id"] = _selected_actor_id
	command_requested.emit(cmd)


func _on_field_notes_toggled(expanded: bool) -> void:
	_field_notes_expanded = expanded
	if _field_notes_toggle:
		_field_notes_toggle.text = "Field Notes %s" % ("▾" if expanded else "▸")
		InspectorStyle.style_button(_field_notes_toggle, false, expanded)
	if _field_notes_list:
		_field_notes_list.visible = expanded


# Field Notes checklist: checked [x] vs unchecked [ ] lines rendered straight
# from the backend's observational milestone projection. The panel never
# decides an achievement; it only displays the honest achieved flags.
func _update_field_notes(state: Dictionary) -> void:
	if _field_notes_box == null or _field_notes_list == null:
		return
	var milestones: Array = []
	var care_val = state.get("care", null)
	if care_val is Dictionary:
		var raw = (care_val as Dictionary).get("milestones", null)
		if raw is Array:
			milestones = raw
	if milestones.is_empty():
		_field_notes_box.visible = false
		return
	_field_notes_box.visible = true
	# Rebuild the compact label list when the projected milestone count changes.
	while _field_notes_labels.size() > milestones.size():
		var extra: Label = _field_notes_labels.pop_back()
		extra.get_parent().remove_child(extra)
		extra.queue_free()
	for i in range(_field_notes_labels.size(), milestones.size()):
		var lbl := Label.new()
		lbl.name = "FieldNote%d" % i
		lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		lbl.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
		lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		lbl.add_theme_font_size_override("font_size", 11)
		lbl.mouse_filter = Control.MOUSE_FILTER_IGNORE
		_field_notes_list.add_child(lbl)
		_field_notes_labels.append(lbl)
	_field_notes_list.visible = _field_notes_expanded
	for i in range(milestones.size()):
		var entry = milestones[i]
		if not (entry is Dictionary):
			entry = {}
		var ed := entry as Dictionary
		var achieved := bool(ed.get("achieved", false))
		var label_text := str(ed.get("label", ed.get("id", "")))
		var mark := "[x]" if achieved else "[ ]"
		_field_notes_labels[i].text = "%s %s" % [mark, label_text]
		_field_notes_labels[i].add_theme_color_override(
			"font_color", TEXT_MAIN if achieved else TEXT_DIM)


func _on_garden_pressed() -> void:
	# Cycle g1_visible -> g2_hidden -> g1_visible. Only state verified by ACK
	# or frame observation becomes the confirmed mode.
	var base_mode := _garden_mode if _garden_mode != "" else _garden_mode_requested
	var next_mode := "g2_hidden" if base_mode != "g2_hidden" else "g1_visible"
	_garden_pending = true
	_garden_mode_requested = next_mode
	_btn_garden.text = "Garden: requesting %s..." % ("Hidden (g2)" if next_mode == "g2_hidden" else "Visible (g1)")
	_set_command_status("Waiting for backend ACK (garden)...", false)
	command_requested.emit({"command": "set_garden_mode", "mode": next_mode})


func receive_player_ack(ack: Dictionary) -> void:
	var cmd := str(ack.get("command", ""))
	var status := str(ack.get("status", ""))
	if cmd == "set_memory_enabled":
		_memory_pending = false
		if status == "ok":
			if ack.has("memory_enabled") and ack.get("memory_enabled") != null:
				_memory_enabled = bool(ack.get("memory_enabled"))
			else:
				_memory_enabled = _memory_requested
			_sync_memory_button()
			_set_command_status("", false)
		else:
			# Revert unconfirmed toggle back to the real backend state.
			_memory_requested = _memory_enabled
			_sync_memory_button()
			_set_command_status(str(ack.get("message", "Memory toggle rejected.")), true)
	elif cmd == "set_garden_mode":
		_garden_pending = false
		if status == "ok":
			var verified := str(ack.get("mode", _garden_mode_requested))
			if verified != "":
				_garden_mode = verified
				_garden_mode_requested = verified
			_sync_garden_button()
			_set_command_status("", false)
		else:
			_garden_mode_requested = _garden_mode
			_sync_garden_button()
			_set_command_status(str(ack.get("message", "Garden mode update rejected.")), true)
	elif cmd == "reset_world" or cmd == "load_world":
		if status == "ok" and is_check_armed():
			_cancel_pending_prediction("Prediction cancelled: %s before step completed." % cmd, TEXT_DIM)
	elif cmd == "step":
		if not is_check_armed():
			return
		var ack_seq := int(ack.get("player_seq", ack.get("last_applied_player_seq", 0)))
		var req_seq := int(_pending_prediction.get("request_seq", 0))
		if req_seq > 0 and ack_seq > 0 and ack_seq != req_seq:
			return
		if status == "error":
			_cancel_pending_prediction("Step rejected: %s" % str(ack.get("message", "unknown error")), WARN)
			return
		if status != "ok":
			return
		var ack_world := str(ack.get("world_id", ""))
		var ack_epoch := int(ack.get("timeline_epoch", -1)) if ack.has("timeline_epoch") and ack.get("timeline_epoch") != null else -1
		if _world_identity_shifted(ack_world, ack_epoch):
			_cancel_pending_prediction("Prediction cancelled: world/timeline changed before step completed.", TEXT_DIM)
			return
		if ack.has("decision_occurred") and not bool(ack.get("decision_occurred", true)):
			_cancel_pending_prediction("No new decision on this step (speed < 1.0 or sub-step); prediction unresolved.", TEXT_DIM)
			return
		var pending_actor := str(_pending_prediction.get("actor_id", "mochi-1"))
		var decision_summary: Dictionary = {}
		var all_decisions = ack.get("actor_decisions", null)
		if all_decisions is Dictionary and not (all_decisions as Dictionary).is_empty():
			var d_dict := all_decisions as Dictionary
			if d_dict.has(pending_actor) and d_dict[pending_actor] is Dictionary:
				decision_summary = d_dict[pending_actor] as Dictionary
			else:
				_cancel_pending_prediction("No decision produced for %s on this step." % pending_actor, TEXT_DIM)
				return
		else:
			var top_actor := str(ack.get("actor_id", pending_actor))
			if top_actor != "" and top_actor != pending_actor:
				_cancel_pending_prediction("Step ACK targeted %s instead of %s." % [top_actor, pending_actor], TEXT_DIM)
				return
			decision_summary = ack

		var ack_prop = decision_summary.get("proposed_action", {})
		var ack_exec = decision_summary.get("executed_action", {})
		_pending_prediction["ack_received"] = true
		_pending_prediction["ack_decision_occurred"] = true
		_pending_prediction["ack_world_id"] = ack_world
		_pending_prediction["ack_timeline_epoch"] = ack_epoch
		_pending_prediction["ack_actor_id"] = str(decision_summary.get("actor_id", pending_actor))
		_pending_prediction["ack_action_event_seq"] = int(decision_summary.get("action_event_seq", ack.get("action_event_seq", 0)))
		_pending_prediction["ack_decision_tick"] = int(decision_summary.get("decision_tick", ack.get("decision_tick", 0)))
		_pending_prediction["ack_proposed"] = ack_prop if ack_prop is Dictionary else {}
		_pending_prediction["ack_executed"] = ack_exec if ack_exec is Dictionary else {}
		_pending_prediction["ack_status"] = str(decision_summary.get("action_status", ack.get("action_status", "")))
		_pending_prediction["ack_execution_source"] = str(decision_summary.get("execution_source", ack.get("execution_source", "")))

		var matched := _find_matching_recent_frame(_pending_prediction)
		if not matched.is_empty():
			_resolve_pending_from_snapshot(matched)


func _sync_memory_button() -> void:
	if _btn_memory == null:
		return
	_btn_memory.set_pressed_no_signal(_memory_enabled)
	_btn_memory.text = "Memory: %s (H2)" % ("ON" if _memory_enabled else "OFF")
	InspectorStyle.style_button(_btn_memory, false, _memory_enabled)


func _sync_garden_button() -> void:
	if _btn_garden == null:
		return
	if _garden_mode == "g2_hidden":
		_btn_garden.text = "Garden: Hidden (g2)"
		InspectorStyle.style_button(_btn_garden, false, false)
	elif _garden_mode == "g1_visible":
		_btn_garden.text = "Garden: Visible (g1)"
		InspectorStyle.style_button(_btn_garden, false, true)
	elif _garden_present == 0:
		_btn_garden.text = "Garden: Not active"
		InspectorStyle.style_button(_btn_garden, false, false)
	else:
		_btn_garden.text = "Garden: Visible (g1)"
		InspectorStyle.style_button(_btn_garden, false, false)


func _set_command_status(msg: String, is_error: bool) -> void:
	if _lbl_command_status == null:
		return
	_lbl_command_status.text = msg
	_lbl_command_status.visible = msg != ""
	_lbl_command_status.add_theme_color_override("font_color", WARN if is_error else TEXT_DIM)


func _cancel_pending_prediction(reason: String, border_col: Color) -> void:
	_pending_prediction.clear()
	if _lbl_check:
		_lbl_check.text = reason
		_lbl_check.add_theme_color_override("font_color", TEXT_MAIN if border_col != WARN else WARN)
	if _check_card:
		_check_card.add_theme_stylebox_override("panel", InspectorStyle.make_card_stylebox(border_col))


func _world_identity_shifted(obs_world: String, obs_epoch: int) -> bool:
	var p_world := str(_pending_prediction.get("world_id", ""))
	if p_world != "" and obs_world != "" and p_world != obs_world:
		return true
	var p_epoch := int(_pending_prediction.get("timeline_epoch", -1))
	if p_epoch >= 0 and obs_epoch >= 0 and p_epoch != obs_epoch:
		return true
	return false


func _is_tracked_identity(world_id: String, action_seq: int) -> bool:
	return world_id != "" or action_seq > 0


func _decision_identity_key(world_id: String, epoch: int, actor_id: String, action_seq: int, decision_tick: int) -> String:
	return "%s|%d|%s|%d|%d" % [world_id, epoch, actor_id, action_seq, decision_tick]


func _format_verb_target(verb: String, target_id: String) -> String:
	if verb.is_empty():
		return "—"
	return "%s(%s)" % [verb.to_upper(), target_id] if target_id != "" else verb.to_upper()


func _extract_decision_snapshot(state: Dictionary, selected_actor_id: String) -> Dictionary:
	var world_id := str(state.get("world_id", ""))
	var epoch := int(state.get("timeline_epoch", -1)) if state.has("timeline_epoch") and state.get("timeline_epoch") != null else -1
	var moch: Dictionary = state.get("mochling", {}) if state.get("mochling", null) is Dictionary else {}
	var actor_raw = state.get("inspected_actor", null)
	var actor_id := selected_actor_id
	if actor_raw is Dictionary and not (actor_raw as Dictionary).is_empty():
		actor_id = str((actor_raw as Dictionary).get("id", selected_actor_id))
	if actor_id.is_empty():
		actor_id = "mochi-1"
	var action_seq := int(moch.get("action_event_seq", 0))
	var decision_tick := int(moch.get("decision_tick", 0))
	var act: Dictionary = moch.get("action", {}) if moch.get("action", null) is Dictionary else {}
	var proposed_verb := str(act.get("verb", ""))
	var proposed_target := str(act.get("target_id", "")) if act.get("target_id", null) != null else ""
	var executed_verb := ""
	var executed_target := ""
	var status := str(moch.get("action_status", ""))
	var exec_raw = moch.get("executed_action", null)
	if exec_raw is Dictionary:
		var ed := exec_raw as Dictionary
		executed_verb = str(ed.get("verb", ""))
		if ed.get("target_id", null) != null:
			executed_target = str(ed.get("target_id", ""))
		status = str(ed.get("status", status))
	if executed_verb.is_empty():
		executed_verb = proposed_verb
		if executed_target.is_empty():
			executed_target = proposed_target
	return {
		"world_id": world_id,
		"timeline_epoch": epoch,
		"actor_id": actor_id,
		"action_event_seq": action_seq,
		"decision_tick": decision_tick,
		"proposed_verb": proposed_verb,
		"proposed_target": proposed_target,
		"executed_verb": executed_verb,
		"executed_target": executed_target,
		"action_status": status,
		"execution_source": str(moch.get("execution_source", "")),
	}


func _record_frame(snap: Dictionary) -> void:
	_recent_frames.append(snap)
	if _recent_frames.size() > MAX_RECENT_FRAMES:
		_recent_frames.remove_at(0)


func _find_matching_recent_frame(pending: Dictionary) -> Dictionary:
	var p_actor := str(pending.get("actor_id", "mochi-1"))
	var ack_world := str(pending.get("ack_world_id", ""))
	var ack_epoch := int(pending.get("ack_timeline_epoch", -1))
	var ack_seq := int(pending.get("ack_action_event_seq", 0))
	var ack_tick := int(pending.get("ack_decision_tick", 0))
	var base_seq := int(pending.get("baseline_action_event_seq", 0))
	for i in range(_recent_frames.size() - 1, -1, -1):
		var snap := _recent_frames[i]
		if str(snap.get("actor_id", "")) != p_actor:
			continue
		var s_world := str(snap.get("world_id", ""))
		if ack_world != "" and s_world != "" and s_world != ack_world:
			continue
		var s_epoch := int(snap.get("timeline_epoch", -1))
		if ack_epoch >= 0 and s_epoch >= 0 and s_epoch != ack_epoch:
			continue
		var s_seq := int(snap.get("action_event_seq", 0))
		if ack_seq > 0:
			if s_seq != ack_seq:
				continue
		elif s_seq <= base_seq:
			continue
		var s_tick := int(snap.get("decision_tick", 0))
		if ack_tick > 0 and s_tick > 0 and s_tick != ack_tick:
			continue
		if str(snap.get("proposed_verb", "")).is_empty():
			continue
		return snap
	return {}


# Honest comparison against BOTH the brain proposal and the world execution,
# attributed strictly to one pending prediction and one decision event.
func _resolve_pending_from_snapshot(snap: Dictionary) -> void:
	if not is_check_armed():
		return
	var pending := _pending_prediction.duplicate(true)
	var world_id := str(snap.get("world_id", ""))
	if world_id.is_empty():
		world_id = str(pending.get("ack_world_id", ""))
	var epoch := int(snap.get("timeline_epoch", -1))
	if epoch < 0:
		epoch = int(pending.get("ack_timeline_epoch", -1))
	var actor_id := str(snap.get("actor_id", pending.get("actor_id", "mochi-1")))
	var action_seq := int(snap.get("action_event_seq", 0))
	if action_seq <= 0:
		action_seq = int(pending.get("ack_action_event_seq", 0))
	var decision_tick := int(snap.get("decision_tick", 0))
	if decision_tick <= 0:
		decision_tick = int(pending.get("ack_decision_tick", 0))

	var tracked := _is_tracked_identity(world_id, action_seq)
	var key := _decision_identity_key(world_id, epoch, actor_id, action_seq, decision_tick)
	if tracked:
		if _seen_resolved_keys.has(key):
			return
		_seen_resolved_keys.append(key)
		if _seen_resolved_keys.size() > MAX_SEEN_RESOLVED_KEYS:
			_seen_resolved_keys.remove_at(0)

	var ack_prop: Dictionary = pending.get("ack_proposed", {}) if pending.get("ack_proposed", null) is Dictionary else {}
	var ack_exec: Dictionary = pending.get("ack_executed", {}) if pending.get("ack_executed", null) is Dictionary else {}
	var proposed_verb := str(snap.get("proposed_verb", ""))
	var proposed_target := str(snap.get("proposed_target", ""))
	if not ack_prop.is_empty() and str(ack_prop.get("verb", "")) != "":
		proposed_verb = str(ack_prop.get("verb", proposed_verb))
		proposed_target = str(ack_prop.get("target_id", "")) if ack_prop.get("target_id", null) != null else ""
	var executed_verb := str(snap.get("executed_verb", proposed_verb))
	var executed_target := str(snap.get("executed_target", ""))
	var status := str(snap.get("action_status", ""))
	if not ack_exec.is_empty() and str(ack_exec.get("verb", "")) != "":
		executed_verb = str(ack_exec.get("verb", executed_verb))
		executed_target = str(ack_exec.get("target_id", "")) if ack_exec.get("target_id", null) != null else ""
		status = str(ack_exec.get("status", status))
	if str(pending.get("ack_status", "")) != "":
		status = str(pending.get("ack_status", status))

	var hyp := str(pending.get("hypothesis_verb", ""))
	_pending_prediction.clear()

	var prop_match := prop_verb_matches(proposed_verb, hyp)
	var exec_match := prop_verb_matches(executed_verb, hyp)
	var prop_target_note := " [target: %s]" % proposed_target if proposed_target != "" else ""
	var exec_target_note := " [target: %s]" % executed_target if executed_target != "" else ""
	var lines: Array[String] = []
	lines.append("You predicted: %s" % hyp)
	lines.append("Brain proposed: %s — %s%s" % [proposed_verb.to_upper(), "match" if prop_match else "no match", prop_target_note])
	lines.append("World executed: %s — %s%s" % [executed_verb.to_upper(), "match" if exec_match else "no match", exec_target_note])
	if tracked:
		lines.append("Attribution: %s t=%d seq=%d w=%s e=%d" % [
			actor_id, decision_tick, action_seq, world_id if world_id != "" else "-", epoch
		])
	var border_col := ACCENT
	if not prop_match and not exec_match:
		lines.append("Hypothesis not supported this tick.")
		border_col = WARN
	elif prop_match and not exec_match:
		lines.append("Proposal matched, but the world clamped it (%s)." % (status if status != "" else "clamped"))
		border_col = ACTIVE
	elif exec_match and not prop_match:
		lines.append("Executed action matched even though the proposal differed.")
		border_col = ACTIVE
	else:
		lines.append("Hypothesis supported by both proposal and execution.")
		border_col = ACCENT

	_last_check_attribution = {
		"request_seq": int(pending.get("request_seq", 0)),
		"world_id": world_id,
		"timeline_epoch": epoch,
		"actor_id": actor_id,
		"action_event_seq": action_seq,
		"decision_tick": decision_tick,
		"hypothesis_verb": hyp,
		"proposed_verb": proposed_verb,
		"proposed_target": proposed_target,
		"executed_verb": executed_verb,
		"executed_target": executed_target,
		"action_status": status,
		"prop_match": prop_match,
		"exec_match": exec_match,
		"identity_key": key,
	}
	_last_check_text = "\n".join(lines)
	_lbl_check.text = _last_check_text
	_lbl_check.add_theme_color_override("font_color", TEXT_MAIN)
	_check_card.add_theme_stylebox_override("panel", InspectorStyle.make_card_stylebox(border_col))


static func prop_verb_matches(frame_verb: String, hypothesis: String) -> bool:
	if frame_verb.is_empty() or hypothesis.is_empty():
		return false
	# WAIT is presented by the backend as "wait"; compare case-insensitively.
	return frame_verb.to_upper() == hypothesis.to_upper()


# Frame projection: `mochling.action.verb` is the ACTUAL brain proposal and
# `mochling.executed_action.verb` is what the world really executed.
func update_from_state(state: Dictionary, selected_actor_id: String) -> void:
	var actor_changed := selected_actor_id != _selected_actor_id
	_selected_actor_id = selected_actor_id
	if actor_changed:
		_memory_pending = false
		_set_command_status("", false)
		if is_check_armed():
			var pending_actor := str(_pending_prediction.get("actor_id", ""))
			if not selected_actor_id.is_empty() and not pending_actor.is_empty() and selected_actor_id != pending_actor:
				_cancel_pending_prediction("Prediction cancelled: switched actor before decision completed.", TEXT_DIM)

	var actor_raw = state.get("inspected_actor", null)
	if actor_raw is Dictionary and not (actor_raw as Dictionary).is_empty():
		var aname := str((actor_raw as Dictionary).get("name", ""))
		var aid := str((actor_raw as Dictionary).get("id", selected_actor_id))
		_lbl_actor.text = "Actor: %s [%s]" % [aname, aid] if aname != "" else "Actor: %s" % (aid if aid != "" else "—")
	else:
		_lbl_actor.text = "Actor: %s" % (selected_actor_id if selected_actor_id != "" else "—")

	var moch: Dictionary = state.get("mochling", {}) if state.get("mochling", null) is Dictionary else {}
	if moch.has("memory_enabled") and moch.get("memory_enabled") != null:
		var obs_mem := bool(moch.get("memory_enabled"))
		if not _memory_pending or obs_mem == _memory_requested:
			_memory_pending = false
			_memory_enabled = obs_mem
			_sync_memory_button()

	var snap := _extract_decision_snapshot(state, selected_actor_id)
	var obs_world := str(snap.get("world_id", ""))
	var obs_epoch := int(snap.get("timeline_epoch", -1))
	var obs_actor := str(snap.get("actor_id", ""))
	var obs_seq := int(snap.get("action_event_seq", 0))
	var obs_tick := int(snap.get("decision_tick", 0))

	if is_check_armed() and _world_identity_shifted(obs_world, obs_epoch):
		_cancel_pending_prediction("Prediction cancelled: world/timeline changed before decision completed.", TEXT_DIM)

	if obs_world != "":
		_last_world_id = obs_world
	if obs_epoch >= 0:
		_last_timeline_epoch = obs_epoch
	if obs_actor != "" and obs_seq > 0:
		var prev_seq := int(_last_actor_action_event_seq.get(obs_actor, 0))
		if obs_seq >= prev_seq:
			_last_actor_action_event_seq[obs_actor] = obs_seq
	if obs_actor != "" and obs_tick > 0:
		var prev_tick := int(_last_actor_decision_tick.get(obs_actor, 0))
		if obs_tick >= prev_tick:
			_last_actor_decision_tick[obs_actor] = obs_tick

	_record_frame(snap)

	if is_check_armed() and not str(snap.get("proposed_verb", "")).is_empty():
		var p_actor := str(_pending_prediction.get("actor_id", "mochi-1"))
		if obs_actor == p_actor:
			var tracked := _is_tracked_identity(obs_world, obs_seq)
			var ack_done := bool(_pending_prediction.get("ack_received", false))
			var req_seq := int(_pending_prediction.get("request_seq", 0))
			if ack_done:
				var ack_seq := int(_pending_prediction.get("ack_action_event_seq", 0))
				var ack_tick := int(_pending_prediction.get("ack_decision_tick", 0))
				var seq_ok := (obs_seq == ack_seq) if ack_seq > 0 else (obs_seq > int(_pending_prediction.get("baseline_action_event_seq", 0)))
				var tick_ok := (ack_tick <= 0 or obs_tick <= 0 or obs_tick == ack_tick)
				if seq_ok and tick_ok:
					_resolve_pending_from_snapshot(snap)
			elif req_seq == 0:
				# Legacy unit fixture without player_seq stamps (Test 2) resolves once;
				# tracked frames without ACK still must advance past baseline seq and not duplicate.
				if not tracked:
					_resolve_pending_from_snapshot(snap)
				else:
					var base_seq := int(_pending_prediction.get("baseline_action_event_seq", 0))
					if obs_seq > base_seq:
						_resolve_pending_from_snapshot(snap)

	# Observed garden mode (never invented): g1/g2 map onto the panel label.
	var garden_raw = state.get("garden", null)
	if garden_raw is Dictionary and not (garden_raw as Dictionary).is_empty():
		_garden_present = 1
		var obs_mode := str((garden_raw as Dictionary).get("observation_mode", ""))
		if obs_mode != "" and (not _garden_pending or obs_mode == _garden_mode_requested):
			_garden_pending = false
			_garden_mode = obs_mode
			_garden_mode_requested = obs_mode
			_sync_garden_button()
	elif state.has("garden") and garden_raw == null:
		_garden_present = 0
		if not _garden_pending:
			_sync_garden_button()

	# WS-5 observational Field Notes checklist (hidden without projection).
	_update_field_notes(state)


func get_hypothesis_verb() -> String:
	return _hypothesis_verb


func is_check_armed() -> bool:
	return not _pending_prediction.is_empty()


func get_pending_prediction() -> Dictionary:
	return _pending_prediction.duplicate(true)


func get_last_check_attribution() -> Dictionary:
	return _last_check_attribution.duplicate(true)


func get_last_check_text() -> String:
	return _last_check_text


func get_memory_enabled() -> bool:
	return _memory_enabled


func is_memory_pending() -> bool:
	return _memory_pending


func get_garden_mode() -> String:
	return _garden_mode


func is_garden_pending() -> bool:
	return _garden_pending


func get_command_status_text() -> String:
	return _lbl_command_status.text if _lbl_command_status else ""


func is_field_notes_visible() -> bool:
	return _field_notes_box.visible if _field_notes_box else false


func is_field_notes_expanded() -> bool:
	return _field_notes_expanded


func get_field_notes_lines() -> Array[String]:
	var lines: Array[String] = []
	for lbl in _field_notes_labels:
		lines.append(lbl.text if lbl else "")
	return lines
