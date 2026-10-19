extends Control

signal command_requested(cmd: Dictionary)
signal toggle_debug_requested()
signal toggle_memory_requested()

var is_paused: bool = false
var speed_multiplier: float = 1.0
var is_science_mode: bool = false

@onready var btn_play_pause: Button = $TopBar/HBox/BtnPlayPause
@onready var btn_step: Button = $TopBar/HBox/BtnStep
@onready var btn_speed_1x: Button = $TopBar/HBox/BtnSpeed1
@onready var btn_speed_2x: Button = $TopBar/HBox/BtnSpeed2
@onready var btn_speed_4x: Button = $TopBar/HBox/BtnSpeed4
@onready var btn_save: Button = $TopBar/HBox/BtnSave
@onready var btn_load: Button = $TopBar/HBox/BtnLoad
@onready var btn_reset: Button = $TopBar/HBox/BtnReset
@onready var btn_debug: Button = $TopBar/HBox/BtnDebug
@onready var btn_memory: Button = $TopBar/HBox/BtnMemory
@onready var btn_help: Button = $TopBar/HBox/BtnHelp

@onready var lbl_status: Label = $TopBar/HBox/StatusLabel
@onready var panel_help: PanelContainer = $HelpPanel

@onready var bar_conversation: PanelContainer = $ConversationBar if has_node("ConversationBar") else null
@onready var btn_talk_toggle: Button = $BtnTalkToggle if has_node("BtnTalkToggle") else null
@onready var line_dialogue: LineEdit = $ConversationBar/HBox/DialogueInput if has_node("ConversationBar/HBox/DialogueInput") else null
@onready var btn_say: Button = $ConversationBar/HBox/BtnSay if has_node("ConversationBar/HBox/BtnSay") else null
@onready var lbl_dialogue_history: Label = $ConversationBar/HBox/DialogueHistory if has_node("ConversationBar/HBox/DialogueHistory") else null


func _ready() -> void:
	lbl_status.visible = false
	btn_play_pause.pressed.connect(_on_play_pause_pressed)
	btn_step.pressed.connect(_on_step_pressed)
	btn_speed_1x.pressed.connect(func(): _set_speed(1.0))
	btn_speed_2x.pressed.connect(func(): _set_speed(2.0))
	btn_speed_4x.pressed.connect(func(): _set_speed(4.0))
	btn_save.pressed.connect(_on_save_pressed)
	btn_load.pressed.connect(_on_load_pressed)
	btn_reset.pressed.connect(_on_reset_pressed)
	btn_debug.pressed.connect(func(): toggle_debug_requested.emit())
	btn_memory.pressed.connect(func(): toggle_memory_requested.emit())
	btn_help.pressed.connect(_toggle_help)

	_style_toolbar()
	_style_help_panel()
	_style_talk_bar()
	if btn_talk_toggle:
		_style_talk_toggle()
		btn_talk_toggle.pressed.connect(_toggle_talk)
	if btn_say:
		btn_say.pressed.connect(_on_say_pressed)
	if line_dialogue:
		line_dialogue.text_submitted.connect(_on_say_submitted)
		line_dialogue.gui_input.connect(_on_dialogue_gui_input)


# Player-facing help shares the strip's material language; it is the only place affordance claims
# (e.g. what a toy or a fruit looks like) are allowed to be spelled out.
func _style_help_panel() -> void:
	if not panel_help:
		return
	var box := StyleBoxFlat.new()
	box.bg_color = Color(0.055, 0.078, 0.090, 0.97)
	box.border_color = Color("#414E43")
	box.set_border_width_all(1)
	box.set_corner_radius_all(8)
	box.shadow_color = Color(0, 0, 0, 0.45)
	box.shadow_size = 14
	box.content_margin_left = 18
	box.content_margin_right = 18
	box.content_margin_top = 14
	box.content_margin_bottom = 14
	panel_help.add_theme_stylebox_override("panel", box)

	var title := panel_help.get_node_or_null("VBox/HelpTitle") as Label
	if title:
		title.add_theme_font_size_override("font_size", 15)
		title.add_theme_color_override("font_color", Color("#E6ECE8"))
	var body := panel_help.get_node_or_null("VBox/HelpText") as RichTextLabel
	if body:
		body.add_theme_font_size_override("normal_font_size", 12)
		body.add_theme_color_override("default_color", Color("#C3CDC7"))


# One material language for the player chrome: a matte instrument strip with flat controls.
# Nothing here carries meaning beyond affordance; active Lab-scanner modes are shown only when the
# panel is genuinely open (see set_mode_states).
func _style_toolbar() -> void:
	var bar := $TopBar as PanelContainer
	if bar:
		var strip := StyleBoxFlat.new()
		strip.bg_color = Color(0.055, 0.070, 0.075, 0.97)
		strip.border_color = Color("#2E3A33")
		strip.border_width_bottom = 1
		strip.content_margin_left = 8
		strip.content_margin_right = 8
		strip.content_margin_top = 3
		strip.content_margin_bottom = 3
		bar.add_theme_stylebox_override("panel", strip)

	for btn in [btn_play_pause, btn_step, btn_speed_1x, btn_speed_2x, btn_speed_4x,
			btn_save, btn_load, btn_reset, btn_debug, btn_memory, btn_help]:
		if btn:
			_style_strip_button(btn)

	if lbl_status:
		lbl_status.add_theme_color_override("font_color", Color("#8A968E"))
		lbl_status.add_theme_font_size_override("font_size", 12)

	var box := bar.get_node_or_null("HBox") as HBoxContainer if bar else null
	if box:
		for child in box.get_children():
			if child is VSeparator:
				child.modulate = Color(1, 1, 1, 0.18)


func _style_strip_button(btn: Button) -> void:
	btn.add_theme_font_size_override("font_size", 12)
	btn.add_theme_color_override("font_color", Color("#C3CDC7"))
	btn.add_theme_color_override("font_hover_color", Color("#EDF2EF"))
	btn.add_theme_color_override("font_pressed_color", Color("#E9C46A"))
	btn.add_theme_color_override("font_disabled_color", Color("#5C6862"))
	btn.add_theme_stylebox_override("normal", _strip_box(Color(0, 0, 0, 0), Color(0, 0, 0, 0)))
	btn.add_theme_stylebox_override("hover", _strip_box(Color("#2A3330"), Color("#414E43")))
	btn.add_theme_stylebox_override("pressed", _strip_box(Color("#1B211E"), Color("#E9C46A")))
	btn.add_theme_stylebox_override("disabled", _strip_box(Color(0, 0, 0, 0), Color(0, 0, 0, 0)))
	btn.add_theme_stylebox_override("focus", StyleBoxEmpty.new())


func _strip_box(bg: Color, border: Color) -> StyleBoxFlat:
	var box := StyleBoxFlat.new()
	box.bg_color = bg
	box.border_color = border
	box.set_border_width_all(1)
	box.set_corner_radius_all(3)
	box.content_margin_left = 7
	box.content_margin_right = 7
	box.content_margin_top = 1
	box.content_margin_bottom = 1
	return box


# Toggled buttons must reflect the real panel state, including when a mode is switched by key.
func set_mode_states(science_active: bool, memory_active: bool) -> void:
	if btn_debug:
		btn_debug.set_pressed_no_signal(science_active)
	if btn_memory:
		btn_memory.set_pressed_no_signal(memory_active)


# The talk bar is collapsed to a single control in player mode. It must read as a control, not as
# inert chrome in the HUD band, and it stays marked experimental in its tooltip.
func _style_talk_toggle() -> void:
	if not btn_talk_toggle:
		return
	btn_talk_toggle.text = "Talk (T)"
	btn_talk_toggle.tooltip_text = "Experimental prefix dialogue. Show or hide the Talk bar (T)."
	btn_talk_toggle.add_theme_font_size_override("font_size", 12)
	btn_talk_toggle.add_theme_color_override("font_color", Color("#CED4DA"))
	btn_talk_toggle.add_theme_color_override("font_hover_color", Color("#E6ECE8"))
	btn_talk_toggle.add_theme_color_override("font_pressed_color", Color("#E9C46A"))
	btn_talk_toggle.add_theme_stylebox_override("normal", _talk_box(Color("#262D27"), Color("#414E43")))
	btn_talk_toggle.add_theme_stylebox_override("hover", _talk_box(Color("#353F36"), Color("#EE9B00")))
	btn_talk_toggle.add_theme_stylebox_override("pressed", _talk_box(Color("#1E2320"), Color("#E9C46A")))
	btn_talk_toggle.add_theme_stylebox_override("focus", StyleBoxEmpty.new())


func _talk_box(bg: Color, border: Color) -> StyleBoxFlat:
	var box := StyleBoxFlat.new()
	box.bg_color = bg
	box.border_color = border
	box.set_border_width_all(1)
	box.set_corner_radius_all(4)
	box.content_margin_left = 8
	box.content_margin_right = 8
	box.content_margin_top = 4
	box.content_margin_bottom = 4
	return box


# The talk bar docks as a solid instrument strip. Without a panel style it drew nothing, so the
# dialogue text bled straight over the world (and the creature) and was unreadable.
func _style_talk_bar() -> void:
	if not bar_conversation:
		return
	var box := StyleBoxFlat.new()
	box.bg_color = Color(0.06, 0.09, 0.11, 0.94)
	box.border_color = Color("#414E43")
	box.set_border_width_all(1)
	box.set_corner_radius_all(6)
	box.content_margin_left = 10
	box.content_margin_right = 10
	box.content_margin_top = 6
	box.content_margin_bottom = 6
	bar_conversation.add_theme_stylebox_override("panel", box)

	# Inner fields share the strip's material language and must stay opaque over the world.
	if line_dialogue:
		var field := StyleBoxFlat.new()
		field.bg_color = Color("#1E2320")
		field.border_color = Color("#414E43")
		field.set_border_width_all(1)
		field.set_corner_radius_all(4)
		field.content_margin_left = 8
		field.content_margin_right = 8
		line_dialogue.add_theme_stylebox_override("normal", field)
		var focus := field.duplicate() as StyleBoxFlat
		focus.border_color = Color("#2A9D8F")
		line_dialogue.add_theme_stylebox_override("focus", focus)
		line_dialogue.add_theme_color_override("font_color", Color("#E6ECE8"))
		line_dialogue.add_theme_color_override("font_placeholder_color", Color("#6C7A72"))
	if btn_say:
		btn_say.add_theme_font_size_override("font_size", 12)
		btn_say.add_theme_color_override("font_color", Color("#CED4DA"))
		btn_say.add_theme_color_override("font_hover_color", Color("#E6ECE8"))
		btn_say.add_theme_stylebox_override("normal", _talk_box(Color("#262D27"), Color("#414E43")))
		btn_say.add_theme_stylebox_override("hover", _talk_box(Color("#353F36"), Color("#EE9B00")))
		btn_say.add_theme_stylebox_override("pressed", _talk_box(Color("#1E2320"), Color("#E9C46A")))
		btn_say.add_theme_stylebox_override("focus", StyleBoxEmpty.new())


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_SPACE:
			_on_play_pause_pressed()
		elif event.keycode == KEY_R and event.ctrl_pressed:
			_on_reset_pressed()
		elif event.keycode == KEY_S and event.ctrl_pressed:
			_on_save_pressed()
		elif event.keycode == KEY_L and event.ctrl_pressed:
			_on_load_pressed()
		elif event.keycode == KEY_H:
			_toggle_help()
		elif event.keycode == KEY_T and not event.ctrl_pressed and not event.alt_pressed:
			var focus_owner = get_viewport().gui_get_focus_owner()
			if not (focus_owner is LineEdit):
				_toggle_talk()
		elif event.keycode == KEY_ESCAPE:
			if line_dialogue and line_dialogue.has_focus():
				_close_talk()


func update_from_state(state: Dictionary) -> void:
	is_paused = bool(state.get("is_paused", false))
	btn_play_pause.text = "Resume" if is_paused else "Pause"
	btn_step.disabled = not is_paused

	speed_multiplier = float(state.get("speed_multiplier", 1.0))

	var tick := int(state.get("tick", 0))
	var sim_t := float(state.get("sim_time", 0.0))
	var moch: Dictionary = state.get("mochling", {})
	var act: Dictionary = moch.get("action", {})
	var verb := str(act.get("verb", "wait")).to_upper()
	var tid := str(act.get("target_id", ""))

	lbl_status.text = "Tick: %d (%.1fs) | Action: %s %s" % [
		tick, sim_t, verb, ("-> " + tid if tid != "" and tid != "None" else "")
	]

	var p: Dictionary = state.get("player", {})
	var last_caretaker_msg: String = str(p.get("last_utterance", ""))
	var last_mochi_msg: String = str(moch.get("last_utterance", ""))
	if lbl_dialogue_history:
		if last_mochi_msg != "" and last_mochi_msg != "<null>":
			lbl_dialogue_history.text = "Mochi: \"%s\"" % last_mochi_msg
		elif last_caretaker_msg != "" and last_caretaker_msg != "<null>":
			lbl_dialogue_history.text = "You: \"%s\"" % last_caretaker_msg


func _toggle_talk() -> void:
	if not bar_conversation:
		return
	bar_conversation.visible = not bar_conversation.visible
	if bar_conversation.visible:
		if line_dialogue:
			line_dialogue.grab_focus()
	else:
		if line_dialogue and line_dialogue.has_focus():
			line_dialogue.release_focus()


func _close_talk() -> void:
	if bar_conversation:
		bar_conversation.visible = false
	if line_dialogue and line_dialogue.has_focus():
		line_dialogue.release_focus()


func _on_dialogue_gui_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_ESCAPE:
			_close_talk()
			get_viewport().set_input_as_handled()


func _on_say_pressed() -> void:
	if line_dialogue and line_dialogue.text.strip_edges() != "":
		_on_say_submitted(line_dialogue.text)


func _on_say_submitted(text: String) -> void:
	var clean := text.strip_edges()
	if clean.length() == 0:
		return
	command_requested.emit({"command": "say", "text": clean})
	if line_dialogue:
		line_dialogue.text = ""
	if lbl_dialogue_history:
		lbl_dialogue_history.text = "You: \"%s\"" % clean


func set_science_mode(active: bool) -> void:
	is_science_mode = active
	lbl_status.visible = active


func set_connection_status(is_online: bool) -> void:
	if not is_online:
		lbl_status.visible = true
		lbl_status.text = "[!] Disconnected from server (reconnecting...)"
	else:
		lbl_status.visible = is_science_mode


func _on_play_pause_pressed() -> void:
	if is_paused:
		command_requested.emit({"command": "resume"})
	else:
		command_requested.emit({"command": "pause"})


func _on_step_pressed() -> void:
	command_requested.emit({"command": "step"})


func _set_speed(speed: float) -> void:
	command_requested.emit({"command": "set_speed", "speed": speed})


func _on_save_pressed() -> void:
	command_requested.emit({"command": "save_world"})


func _on_load_pressed() -> void:
	command_requested.emit({"command": "load_world"})


func _on_reset_pressed() -> void:
	command_requested.emit({"command": "reset_world"})


func _toggle_help() -> void:
	if panel_help:
		panel_help.visible = not panel_help.visible
