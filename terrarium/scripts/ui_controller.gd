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

	if btn_talk_toggle:
		btn_talk_toggle.pressed.connect(_toggle_talk)
	if btn_say:
		btn_say.pressed.connect(_on_say_pressed)
	if line_dialogue:
		line_dialogue.text_submitted.connect(_on_say_submitted)
		line_dialogue.gui_input.connect(_on_dialogue_gui_input)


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
