extends Node

# Main orchestrator connecting Godot frontend nodes with the local TCP server

@onready var network_client = $NetworkClient
@onready var terrarium_view = $TerrariumView
@onready var ui_controller = $UIController
@onready var debug_overlay = $DebugOverlay
@onready var memory_viewer = $MemoryViewer
@onready var learning_plane_panel = $LearningPlanePanel

var _next_player_seq: int = 1


func _ready() -> void:
	# Network signals
	network_client.connected.connect(_on_network_connected)
	network_client.disconnected.connect(_on_network_disconnected)
	network_client.world_state_updated.connect(_on_world_state_updated)
	network_client.player_ack_received.connect(_on_player_ack_received)

	# UI signals
	ui_controller.command_requested.connect(_send_command)
	ui_controller.toggle_debug_requested.connect(_on_toggle_debug)
	ui_controller.toggle_memory_requested.connect(_on_toggle_memory)
	ui_controller.toggle_learning_requested.connect(_on_toggle_learning)
	# Panels can also be toggled by their own F1/F2 handling; follow their real visibility.
	if debug_overlay and debug_overlay.has_signal("overlay_toggled"):
		debug_overlay.overlay_toggled.connect(func(_active: bool) -> void: _sync_mode_buttons())
	if memory_viewer and memory_viewer.has_signal("viewer_toggled"):
		memory_viewer.viewer_toggled.connect(func(_active: bool) -> void: _sync_mode_buttons())
	if learning_plane_panel and learning_plane_panel.has_signal("plane_toggled"):
		learning_plane_panel.plane_toggled.connect(func(_active: bool) -> void: _sync_mode_buttons())

	if debug_overlay and debug_overlay.has_signal("overlay_toggled"):
		debug_overlay.overlay_toggled.connect(func(active: bool):
			if terrarium_view and terrarium_view.has_method("set_science_mode"):
				terrarium_view.set_science_mode(active)
			ui_controller.set_science_mode(active)
		)

	# Terrarium interaction signals
	terrarium_view.command_requested.connect(_send_command)


func _send_command(cmd: Dictionary) -> void:
	var raw_seq = cmd.get("player_seq", null)
	var seq: int = 0
	if raw_seq is int and not (raw_seq is bool) and raw_seq > 0:
		seq = raw_seq
		if seq >= _next_player_seq:
			_next_player_seq = seq + 1
	else:
		if terrarium_view and "player_seq" in terrarium_view:
			var view_seq := int(terrarium_view.player_seq)
			if view_seq >= _next_player_seq:
				_next_player_seq = view_seq + 1
		seq = _next_player_seq
		_next_player_seq += 1
		cmd["player_seq"] = seq
		_sync_view_seq()

	if str(cmd.get("command", "")) == "say":
		if ui_controller and ui_controller.has_method("notify_say_sent"):
			ui_controller.notify_say_sent(seq, str(cmd.get("text", "")))
	network_client.send_command(cmd)


func _on_network_connected() -> void:
	ui_controller.set_connection_status(true)


func _on_network_disconnected() -> void:
	ui_controller.set_connection_status(false)
	terrarium_view.clear_local_interactions()
	if terrarium_view.has_method("reset_presentation_sync"):
		terrarium_view.reset_presentation_sync()


func _on_world_state_updated(state: Dictionary) -> void:
	var state_seq := int(state.get("last_applied_player_seq", 0))
	if state_seq >= _next_player_seq:
		_next_player_seq = state_seq + 1
	terrarium_view.update_world_state(state)
	_sync_view_seq()
	ui_controller.update_from_state(state)
	if debug_overlay:
		debug_overlay.update_telemetry(state)
	if memory_viewer:
		memory_viewer.update_memories(state)
	if learning_plane_panel:
		learning_plane_panel.update_learning_plane(state)
	# Panels can also be toggled by F1/F2 inside the panel nodes, so state is re-read each push.
	_sync_mode_buttons()


func _on_player_ack_received(ack: Dictionary) -> void:
	var ack_seq: int = maxi(int(ack.get("player_seq", 0)), int(ack.get("last_applied_player_seq", 0)))
	if ack_seq >= _next_player_seq:
		_next_player_seq = ack_seq + 1
	if terrarium_view and terrarium_view.has_method("receive_player_ack"):
		terrarium_view.receive_player_ack(ack)
	if ui_controller and ui_controller.has_method("receive_player_ack"):
		ui_controller.receive_player_ack(ack)
	_sync_view_seq()


func _sync_view_seq() -> void:
	if terrarium_view and "player_seq" in terrarium_view:
		var target_seq: int = _next_player_seq - 1
		if int(terrarium_view.player_seq) < target_seq:
			terrarium_view.player_seq = target_seq


func _on_toggle_debug() -> void:
	if debug_overlay:
		debug_overlay.toggle_overlay()
	_sync_mode_buttons()


func _on_toggle_memory() -> void:
	if memory_viewer:
		memory_viewer.toggle_viewer()
	_sync_mode_buttons()


func _on_toggle_learning() -> void:
	if learning_plane_panel:
		learning_plane_panel.toggle_plane()
	_sync_mode_buttons()


func _sync_mode_buttons() -> void:
	if ui_controller == null:
		return
	var science: bool = debug_overlay != null and debug_overlay.is_visible_overlay
	var memory: bool = memory_viewer != null and memory_viewer.is_visible_viewer
	var learning: bool = learning_plane_panel != null and learning_plane_panel.is_visible_plane
	ui_controller.set_mode_states(science, memory, learning)
