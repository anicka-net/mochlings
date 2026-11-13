extends PanelContainer

# LabNotebookPanel: pressed-paper hypothesis notebook for the Living Lab.
#
# Epistemic rules (binding):
# - The notebook never claims what the creature "wanted". A prediction is the
#   PLAYER's hypothesis, recorded as such, and the check compares it against
#   BOTH the brain's `proposed_action` and the world's `executed_action` —
#   including the honest case where they differ (clamped/rejected/no-op).
# - Memory and Garden toggles send exact backend command schemas; the panel
#   never fakes a state change it has not observed in a frame.
# - "Inspect Why" only opens the assembled ExplanationEvent card; it never
#   authors causal text here.

signal command_requested(cmd: Dictionary)
signal inspect_why_requested()

const COLOR_PAPER := Color("#F2EAD9")
const COLOR_PAPER_DARK := Color("#E6DEC8")
const COLOR_WOOD := Color("#5C4033")
const COLOR_INK := Color("#1E1B16")
const COLOR_INK_META := Color("#4A4339")
const COLOR_ACCENT := Color("#2A9D8F")

const HYPOTHESIS_VERBS := ["WAIT", "APPROACH", "EAT", "PUSH", "RETREAT", "LOOK"]
const TALK_NOTE := "Predict, then Step & Check. The check compares your guess to both the brain's proposal and what the world actually executed."

var _selected_actor_id: String = ""
var _hypothesis_verb: String = ""
var _check_armed: bool = false
var _last_check_text: String = ""
var _memory_enabled: bool = true
var _garden_mode: String = ""
var _garden_mode_requested: String = ""

var _lbl_actor: Label
var _verb_buttons: Dictionary = {}  # verb -> Button
var _btn_step_check: Button
var _btn_inspect_why: Button
var _btn_memory: Button
var _btn_garden: Button
var _lbl_check: Label


func _init() -> void:
	name = "LabNotebookPanel"
	visible = false
	custom_minimum_size = Vector2(280, 0)
	_build_ui()


func _build_ui() -> void:
	var style := StyleBoxFlat.new()
	style.bg_color = Color(COLOR_PAPER.r, COLOR_PAPER.g, COLOR_PAPER.b, 0.97)
	style.border_color = COLOR_WOOD
	style.set_border_width_all(2)
	style.set_corner_radius_all(6)
	style.content_margin_left = 10
	style.content_margin_right = 10
	style.content_margin_top = 8
	style.content_margin_bottom = 8
	add_theme_stylebox_override("panel", style)

	var vbox := VBoxContainer.new()
	vbox.name = "VBox"
	vbox.add_theme_constant_override("separation", 5)
	add_child(vbox)

	var lbl_header := Label.new()
	lbl_header.text = "Lab Notebook"
	lbl_header.add_theme_color_override("font_color", COLOR_INK)
	lbl_header.add_theme_font_size_override("font_size", 14)
	vbox.add_child(lbl_header)

	_lbl_actor = Label.new()
	_lbl_actor.text = "Actor: —"
	_lbl_actor.add_theme_color_override("font_color", COLOR_INK_META)
	_lbl_actor.add_theme_font_size_override("font_size", 11)
	vbox.add_child(_lbl_actor)

	vbox.add_child(_make_rule())

	var lbl_predict := Label.new()
	lbl_predict.text = "Predict next action"
	lbl_predict.add_theme_color_override("font_color", COLOR_INK)
	lbl_predict.add_theme_font_size_override("font_size", 12)
	vbox.add_child(lbl_predict)

	var chips := HFlowContainer.new()
	chips.name = "VerbChips"
	chips.add_theme_constant_override("h_separation", 4)
	chips.add_theme_constant_override("v_separation", 4)
	vbox.add_child(chips)
	for verb in HYPOTHESIS_VERBS:
		var btn := Button.new()
		btn.name = verb
		btn.text = verb
		btn.toggle_mode = true
		btn.tooltip_text = "Record your hypothesis: the next decision will be %s." % verb
		btn.focus_mode = Control.FOCUS_ALL
		_style_chip(btn, false)
		btn.toggled.connect(func(pressed: bool) -> void: _on_verb_toggled(verb, pressed))
		chips.add_child(btn)
		_verb_buttons[verb] = btn

	_btn_step_check = _make_button("Step & Check")
	_btn_step_check.name = "StepCheckButton"
	_btn_step_check.tooltip_text = "Advance one tick, then compare your hypothesis to the proposed AND executed action."
	_btn_step_check.pressed.connect(_on_step_check_pressed)
	vbox.add_child(_btn_step_check)

	_lbl_check = Label.new()
	_lbl_check.text = TALK_NOTE
	_lbl_check.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_check.add_theme_color_override("font_color", COLOR_INK_META)
	_lbl_check.add_theme_font_size_override("font_size", 11)
	vbox.add_child(_lbl_check)

	vbox.add_child(_make_rule())

	_btn_inspect_why = _make_button("Inspect Why")
	_btn_inspect_why.name = "InspectWhyButton"
	_btn_inspect_why.tooltip_text = "Open the assembled explanation card for the latest decision (E)."
	_btn_inspect_why.pressed.connect(func() -> void: inspect_why_requested.emit())
	vbox.add_child(_btn_inspect_why)

	_btn_memory = _make_button("Memory: ON (H2)")
	_btn_memory.name = "MemoryButton"
	_btn_memory.toggle_mode = true
	_btn_memory.button_pressed = true
	_btn_memory.tooltip_text = "H2 ablation: enable or disable the selected actor's memory writes."
	_btn_memory.toggled.connect(_on_memory_toggled)
	vbox.add_child(_btn_memory)

	_btn_garden = _make_button("Garden: Visible (g1)")
	_btn_garden.name = "GardenButton"
	_btn_garden.tooltip_text = "g1_visible: ripeness is perceptible. g2_hidden: the creature cannot perceive ripeness."
	_btn_garden.pressed.connect(_on_garden_pressed)
	vbox.add_child(_btn_garden)


func _make_rule() -> HSeparator:
	var hs := HSeparator.new()
	var line := StyleBoxLine.new()
	line.color = Color("#B8AA92")
	line.thickness = 1
	hs.add_theme_stylebox_override("separator", line)
	return hs


func _make_button(p_text: String) -> Button:
	var btn := Button.new()
	btn.text = p_text
	btn.focus_mode = Control.FOCUS_ALL
	btn.add_theme_font_size_override("font_size", 12)
	btn.add_theme_color_override("font_color", COLOR_INK)
	btn.add_theme_color_override("font_hover_color", COLOR_INK)
	btn.add_theme_color_override("font_pressed_color", COLOR_WOOD)
	btn.add_theme_color_override("font_focus_color", COLOR_INK)

	var normal := StyleBoxFlat.new()
	normal.bg_color = COLOR_PAPER_DARK
	normal.border_color = Color("#B8AA92")
	normal.set_border_width_all(1)
	normal.set_corner_radius_all(4)
	normal.content_margin_left = 8
	normal.content_margin_right = 8
	normal.content_margin_top = 3
	normal.content_margin_bottom = 3

	var hover := normal.duplicate() as StyleBoxFlat
	hover.border_color = COLOR_WOOD

	var focus := normal.duplicate() as StyleBoxFlat
	focus.border_color = COLOR_ACCENT
	focus.set_border_width_all(2)

	btn.add_theme_stylebox_override("normal", normal)
	btn.add_theme_stylebox_override("hover", hover)
	btn.add_theme_stylebox_override("pressed", hover)
	btn.add_theme_stylebox_override("focus", focus)
	return btn


func _style_chip(btn: Button, selected: bool) -> void:
	var normal := StyleBoxFlat.new()
	normal.bg_color = COLOR_ACCENT if selected else COLOR_PAPER_DARK
	normal.border_color = COLOR_ACCENT if selected else Color("#B8AA92")
	normal.set_border_width_all(1 if not selected else 2)
	normal.set_corner_radius_all(4)
	normal.content_margin_left = 6
	normal.content_margin_right = 6
	normal.content_margin_top = 1
	normal.content_margin_bottom = 1
	btn.add_theme_stylebox_override("normal", normal)
	var hover := normal.duplicate() as StyleBoxFlat
	hover.border_color = COLOR_WOOD
	btn.add_theme_stylebox_override("hover", hover)
	btn.add_theme_stylebox_override("pressed", hover)
	var focus := normal.duplicate() as StyleBoxFlat
	focus.border_color = COLOR_ACCENT
	btn.add_theme_stylebox_override("focus", focus)
	btn.add_theme_color_override("font_color", Color("#153B35") if selected else COLOR_INK)
	btn.add_theme_color_override("font_hover_color", COLOR_INK if selected else COLOR_INK)
	btn.add_theme_color_override("font_pressed_color", COLOR_WOOD)
	btn.add_theme_font_size_override("font_size", 11)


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
	command_requested.emit({"command": "step"})


func _on_memory_toggled(enabled: bool) -> void:
	_memory_enabled = enabled
	_btn_memory.text = "Memory: %s (H2)" % ("ON" if enabled else "OFF")
	var cmd: Dictionary = {"command": "set_memory_enabled", "enabled": enabled}
	if not _selected_actor_id.is_empty():
		cmd["actor_id"] = _selected_actor_id
	command_requested.emit(cmd)


func _on_garden_pressed() -> void:
	# Cycle g1_visible -> g2_hidden -> g1_visible. The label only claims what
	# the mode requests; the observed mode is re-read from frames.
	var next_mode := "g2_hidden" if _garden_mode_requested != "g2_hidden" else "g1_visible"
	_garden_mode_requested = next_mode
	_btn_garden.text = "Garden: %s" % ("Hidden (g2)" if next_mode == "g2_hidden" else "Visible (g1)")
	command_requested.emit({"command": "set_garden_mode", "mode": next_mode})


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
	if not prop_match and not exec_match:
		lines.append("Hypothesis not supported this tick.")
	elif prop_match and not exec_match:
		lines.append("Proposal matched, but the world clamped it (%s)." % (status if status != "" else "clamped"))
	elif exec_match and not prop_match:
		lines.append("Executed action matched even though the proposal differed.")
	else:
		lines.append("Hypothesis supported by both proposal and execution.")
	_last_check_text = "\n".join(lines)
	_lbl_check.text = _last_check_text


static func prop_verb_matches(frame_verb: String, hypothesis: String) -> bool:
	if frame_verb.is_empty() or hypothesis.is_empty():
		return false
	# WAIT is presented by the backend as "wait"; compare case-insensitively.
	return frame_verb.to_upper() == hypothesis.to_upper()


# Frame projection: `mochling.action.verb` is the ACTUAL brain proposal and
# `mochling.executed_action.verb` is what the world really executed.
func update_from_state(state: Dictionary, selected_actor_id: String) -> void:
	_selected_actor_id = selected_actor_id
	_lbl_actor.text = "Actor: %s" % (selected_actor_id if selected_actor_id != "" else "—")

	var moch: Dictionary = state.get("mochling", {}) if state.get("mochling", null) is Dictionary else {}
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
	if garden_raw is Dictionary:
		var obs_mode := str((garden_raw as Dictionary).get("observation_mode", ""))
		if obs_mode != _garden_mode:
			_garden_mode = obs_mode
			_garden_mode_requested = obs_mode
			_btn_garden.text = "Garden: %s" % ("Hidden (g2)" if _garden_mode == "g2_hidden" else "Visible (g1)")


func get_hypothesis_verb() -> String:
	return _hypothesis_verb


func is_check_armed() -> bool:
	return _check_armed


func get_last_check_text() -> String:
	return _last_check_text


func get_memory_enabled() -> bool:
	return _memory_enabled


func get_garden_mode() -> String:
	return _garden_mode
