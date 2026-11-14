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

var _selected_actor_id: String = ""
var _hypothesis_verb: String = ""
var _check_armed: bool = false
var _last_check_text: String = ""

var _memory_enabled: bool = true
var _memory_pending: bool = false
var _memory_requested: bool = true

var _garden_mode: String = ""
var _garden_mode_requested: String = ""
var _garden_pending: bool = false
var _garden_present: int = -1 # -1 unknown, 0 absent, 1 active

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
	_check_armed = _hypothesis_verb != ""
	if _check_armed:
		_lbl_check.text = "Hypothesis: %s — stepping one tick..." % _hypothesis_verb
		_lbl_check.add_theme_color_override("font_color", TEXT_MAIN)
		_check_card.add_theme_stylebox_override("panel", InspectorStyle.make_card_stylebox(Color(ACTIVE, 0.70)))
	command_requested.emit({"command": "step"})


func _on_memory_toggled(enabled: bool) -> void:
	_memory_pending = true
	_memory_requested = enabled
	_btn_memory.text = "Memory: requesting %s..." % ("ON" if enabled else "OFF")
	_set_command_status("Waiting for backend ACK (H2)...", false)
	var cmd: Dictionary = {"command": "set_memory_enabled", "enabled": enabled}
	if not _selected_actor_id.is_empty():
		cmd["actor_id"] = _selected_actor_id
	command_requested.emit(cmd)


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
	elif cmd == "step" and status == "error":
		_check_armed = false
		_lbl_check.text = "Step rejected: %s" % str(ack.get("message", "unknown error"))
		_lbl_check.add_theme_color_override("font_color", WARN)
		_check_card.add_theme_stylebox_override("panel", InspectorStyle.make_card_stylebox(WARN))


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


# Honest comparison against BOTH the brain proposal and the world execution.
func _resolve_check(proposed_verb: String, executed_verb: String, status: String) -> void:
	if not _check_armed:
		return
	_check_armed = false
	var hyp := _hypothesis_verb
	var prop_match := prop_verb_matches(proposed_verb, hyp)
	var exec_match := prop_verb_matches(executed_verb, hyp)
	var lines: Array[String] = []
	lines.append("You predicted: %s" % hyp)
	lines.append("Brain proposed: %s — %s" % [proposed_verb.to_upper(), "match" if prop_match else "no match"])
	lines.append("World executed: %s — %s" % [executed_verb.to_upper(), "match" if exec_match else "no match"])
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

	var act: Dictionary = moch.get("action", {}) if moch.get("action", null) is Dictionary else {}
	var proposed_verb := str(act.get("verb", ""))
	var executed_verb := ""
	var status := str(moch.get("action_status", ""))
	var exec_raw = moch.get("executed_action", null)
	if exec_raw is Dictionary:
		executed_verb = str((exec_raw as Dictionary).get("verb", ""))
		status = str((exec_raw as Dictionary).get("status", status))
	if executed_verb.is_empty():
		executed_verb = proposed_verb

	if _check_armed and not proposed_verb.is_empty():
		_resolve_check(proposed_verb, executed_verb, status)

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


func get_hypothesis_verb() -> String:
	return _hypothesis_verb


func is_check_armed() -> bool:
	return _check_armed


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
