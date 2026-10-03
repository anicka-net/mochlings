extends Control

signal command_requested(cmd: Dictionary)
signal toggle_debug_requested()
signal toggle_memory_requested()

var is_paused: bool = false
var speed_multiplier: float = 1.0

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


func update_from_state(state: Dictionary) -> void:
	is_paused = bool(state.get("is_paused", false))
	btn_play_pause.text = "▶ Resume" if is_paused else "⏸ Pause"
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


func set_connection_status(is_online: bool) -> void:
	if not is_online:
		lbl_status.text = "[!] Disconnected from server (reconnecting...)"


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
