extends Node

# Main orchestrator connecting Godot frontend nodes with the local TCP server

@onready var network_client = $NetworkClient
@onready var terrarium_view = $TerrariumView
@onready var ui_controller = $UIController
@onready var debug_overlay = $DebugOverlay
@onready var memory_viewer = $MemoryViewer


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

	if debug_overlay and debug_overlay.has_signal("overlay_toggled"):
		debug_overlay.overlay_toggled.connect(func(active: bool):
			if terrarium_view and terrarium_view.has_method("set_science_mode"):
				terrarium_view.set_science_mode(active)
			ui_controller.set_science_mode(active)
		)

	# Terrarium interaction signals
	terrarium_view.command_requested.connect(_send_command)


func _send_command(cmd: Dictionary) -> void:
	network_client.send_command(cmd)


func _on_network_connected() -> void:
	ui_controller.set_connection_status(true)


func _on_network_disconnected() -> void:
	ui_controller.set_connection_status(false)
	terrarium_view.clear_local_interactions()
	if terrarium_view.has_method("reset_presentation_sync"):
		terrarium_view.reset_presentation_sync()


func _on_world_state_updated(state: Dictionary) -> void:
	terrarium_view.update_world_state(state)
	ui_controller.update_from_state(state)
	if debug_overlay:
		debug_overlay.update_telemetry(state)
	if memory_viewer:
		memory_viewer.update_memories(state)


func _on_player_ack_received(ack: Dictionary) -> void:
	if terrarium_view and terrarium_view.has_method("receive_player_ack"):
		terrarium_view.receive_player_ack(ack)


func _on_toggle_debug() -> void:
	if debug_overlay:
		debug_overlay.toggle_overlay()


func _on_toggle_memory() -> void:
	if memory_viewer:
		memory_viewer.toggle_viewer()
