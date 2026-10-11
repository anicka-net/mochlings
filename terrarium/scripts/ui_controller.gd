extends Control

signal command_requested(cmd: Dictionary)
signal toggle_debug_requested()
signal toggle_memory_requested()

const SPEECH_TIMEOUT_SEC: float = 10.0

var is_paused: bool = false
var speed_multiplier: float = 1.0
var _is_speech_pending: bool = false
var _pending_seq: int = 0
var _pending_text: String = ""
var _speech_timeout_timer: float = 0.0
var _is_connected: bool = false
var _has_active_feedback: bool = false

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

@onready var line_dialogue: LineEdit = $ConversationBar/HBox/DialogueInput if has_node("ConversationBar/HBox/DialogueInput") else null
@onready var btn_say: Button = $ConversationBar/HBox/BtnSay if has_node("ConversationBar/HBox/BtnSay") else null
@onready var lbl_dialogue_history: Label = $ConversationBar/HBox/DialogueHistory if has_node("ConversationBar/HBox/DialogueHistory") else null


func _ready() -> void:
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

	if line_dialogue:
		line_dialogue.max_length = 128
		line_dialogue.editable = _is_connected and not _is_speech_pending
		line_dialogue.text_submitted.connect(_on_say_submitted)
	if btn_say:
		btn_say.disabled = not _is_connected or _is_speech_pending
		btn_say.pressed.connect(_on_say_pressed)


func _process(delta: float) -> void:
	if _is_speech_pending:
		_speech_timeout_timer += delta
		if _speech_timeout_timer >= SPEECH_TIMEOUT_SEC:
			handle_speech_timeout()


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


func _safe_str(val: Variant) -> String:
	if val == null:
		return ""
	var s := str(val)
	if s == "<null>":
		return ""
	return s


func update_from_state(state: Dictionary) -> void:
	is_paused = bool(state.get("is_paused", false))
	btn_play_pause.text = "▶ Resume" if is_paused else "⏸ Pause"
	btn_step.disabled = not is_paused

	speed_multiplier = float(state.get("speed_multiplier", 1.0))

	var tick := int(state.get("tick", 0))
	var sim_t := float(state.get("sim_time", 0.0))
	var moch: Dictionary = state.get("mochling", {})
	var act: Dictionary = moch.get("action", {})
	var verb := _safe_str(act.get("verb", "wait")).to_upper()
	var tid := _safe_str(act.get("target_id", ""))

	var ckpt_text := "unknown"
	var ckpt_val = state.get("checkpoint_identity", null)
	if ckpt_val is Dictionary and not ckpt_val.is_empty():
		var cid := _safe_str(ckpt_val.get("checkpoint_id", ""))
		var csha := _safe_str(ckpt_val.get("sha256", ""))
		var sha8 := csha.substr(0, 8) if csha.length() >= 8 else csha
		if cid != "" and sha8 != "":
			ckpt_text = "%s (%s)" % [cid, sha8]
		elif cid != "":
			ckpt_text = cid
		elif sha8 != "":
			ckpt_text = sha8

	lbl_status.text = "Tick: %d (%.1fs) | Model: %s | Action: %s %s" % [
		tick, sim_t, ckpt_text, verb, ("-> " + tid if tid != "" and tid != "None" else "")
	]

	var p: Dictionary = state.get("player", {})
	var last_caretaker_msg := _safe_str(p.get("last_utterance", ""))
	var last_mochi_msg := _safe_str(moch.get("last_utterance", ""))
	if lbl_dialogue_history and not _is_speech_pending and not _has_active_feedback:
		if last_mochi_msg != "":
			lbl_dialogue_history.text = "Mochi: \"%s\"" % last_mochi_msg
		elif last_caretaker_msg != "":
			lbl_dialogue_history.text = "You: \"%s\"" % last_caretaker_msg


func _on_say_pressed() -> void:
	if _is_speech_pending or not _is_connected:
		return
	if line_dialogue and line_dialogue.text.strip_edges() != "":
		_on_say_submitted(line_dialogue.text)


func _on_say_submitted(text: String) -> void:
	if _is_speech_pending or not _is_connected:
		return
	var clean := _safe_str(text).strip_edges()
	if clean.length() == 0:
		return
	if clean.length() > 128:
		clean = clean.substr(0, 128)

	_is_speech_pending = true
	_has_active_feedback = true
	_pending_text = clean
	_speech_timeout_timer = 0.0

	if line_dialogue:
		line_dialogue.text = ""
		line_dialogue.editable = false
	if btn_say:
		btn_say.disabled = true
	if lbl_dialogue_history:
		lbl_dialogue_history.text = "You: \"%s\" (Waiting for reply...)" % clean

	command_requested.emit({"command": "say", "text": clean})


func notify_say_sent(seq: int, text: String) -> void:
	_pending_seq = seq
	if not _is_speech_pending:
		_is_speech_pending = true
		_has_active_feedback = true
		_pending_text = _safe_str(text).strip_edges()
		if _pending_text.length() > 128:
			_pending_text = _pending_text.substr(0, 128)
		_speech_timeout_timer = 0.0
		if line_dialogue:
			line_dialogue.text = ""
			line_dialogue.editable = false
		if btn_say:
			btn_say.disabled = true
		if lbl_dialogue_history:
			lbl_dialogue_history.text = "You: \"%s\" (Waiting for reply...)" % _pending_text


func receive_player_ack(ack: Dictionary) -> void:
	if not _is_speech_pending:
		return

	var cmd := _safe_str(ack.get("command", ""))
	var ack_seq := int(ack.get("player_seq", ack.get("last_applied_player_seq", 0)))

	if cmd != "say" or ack_seq != _pending_seq:
		return

	var status := _safe_str(ack.get("status", "ok"))
	if status == "ok":
		var reply := _safe_str(ack.get("mochi_response", ""))
		if reply != "":
			if lbl_dialogue_history:
				lbl_dialogue_history.text = "Mochi: \"%s\"" % reply
		_clear_speech_pending()
	else:
		var err := _safe_str(ack.get("message", ack.get("error", status)))
		if lbl_dialogue_history:
			lbl_dialogue_history.text = "Error: Speech rejected (%s)" % err
		_fail_speech_pending()


func _clear_speech_pending() -> void:
	_is_speech_pending = false
	_pending_seq = 0
	_pending_text = ""
	_speech_timeout_timer = 0.0
	if line_dialogue:
		line_dialogue.editable = _is_connected
	if btn_say:
		btn_say.disabled = not _is_connected


func _fail_speech_pending() -> void:
	_is_speech_pending = false
	_pending_seq = 0
	_speech_timeout_timer = 0.0
	if line_dialogue:
		if line_dialogue.text.is_empty():
			line_dialogue.text = _pending_text
		line_dialogue.editable = _is_connected
	if btn_say:
		btn_say.disabled = not _is_connected


func handle_speech_timeout() -> void:
	if not _is_speech_pending:
		return
	if lbl_dialogue_history:
		lbl_dialogue_history.text = "Error: Speech timed out (no reply)"
	_fail_speech_pending()


func reset_speech_pending() -> void:
	_has_active_feedback = false
	_clear_speech_pending()
	if line_dialogue:
		line_dialogue.text = ""
	if lbl_dialogue_history:
		lbl_dialogue_history.text = ""


func set_connection_status(is_online: bool) -> void:
	_is_connected = is_online
	if not is_online:
		lbl_status.text = "[!] Disconnected from server (reconnecting...)"
		if _is_speech_pending:
			if lbl_dialogue_history:
				lbl_dialogue_history.text = "Error: Disconnected while waiting for reply"
			_fail_speech_pending()
		if line_dialogue:
			line_dialogue.editable = false
		if btn_say:
			btn_say.disabled = true
	else:
		if line_dialogue:
			line_dialogue.editable = not _is_speech_pending
		if btn_say:
			btn_say.disabled = _is_speech_pending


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
	reset_speech_pending()
	command_requested.emit({"command": "load_world"})


func _on_reset_pressed() -> void:
	reset_speech_pending()
	command_requested.emit({"command": "reset_world"})


func _toggle_help() -> void:
	if panel_help:
		panel_help.visible = not panel_help.visible
