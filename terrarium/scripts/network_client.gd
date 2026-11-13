extends Node

signal connected()
signal disconnected()
signal world_state_updated(state: Dictionary)
signal player_ack_received(ack: Dictionary)

@export var host: String = "127.0.0.1"
@export var port: int = 8765

var _tcp := StreamPeerTCP.new()
var _connected: bool = false
var _reconnect_timer: float = 0.0
var _buffer := PackedByteArray()
const MAX_FRAME_BYTES := 2 * 1024 * 1024


func _init() -> void:
	_apply_env_endpoint()


func _ready() -> void:
	_apply_env_endpoint()
	_connect_to_server()


func _apply_env_endpoint() -> void:
	var env_host := OS.get_environment("MOCHI_HOST").strip_edges()
	if not env_host.is_empty():
		host = env_host
	var env_port := OS.get_environment("MOCHI_PORT").strip_edges()
	if env_port.is_valid_int():
		var parsed_port := env_port.to_int()
		if parsed_port > 0 and parsed_port <= 65535:
			port = parsed_port


func _connect_to_server() -> void:
	_buffer.clear()
	if _tcp.get_status() != StreamPeerTCP.STATUS_NONE:
		_tcp.disconnect_from_host()
	_tcp.connect_to_host(host, port)


func _process(delta: float) -> void:
	_tcp.poll()
	var status := _tcp.get_status()

	if status == StreamPeerTCP.STATUS_CONNECTED:
		if not _connected:
			_connected = true
			connected.emit()

		var avail := _tcp.get_available_bytes()
		if avail > 0:
			var bytes := _tcp.get_data(avail)
			if bytes[0] == OK:
				_consume_bytes(bytes[1] as PackedByteArray)

	elif status == StreamPeerTCP.STATUS_ERROR or status == StreamPeerTCP.STATUS_NONE:
		_buffer.clear()
		if _connected:
			_connected = false
			disconnected.emit()

		_reconnect_timer += delta
		if _reconnect_timer >= 1.5:
			_reconnect_timer = 0.0
			_connect_to_server()


func _consume_bytes(chunk: PackedByteArray) -> void:
	_buffer.append_array(chunk)
	var newline := _buffer.find(10)
	while newline >= 0:
		if newline > MAX_FRAME_BYTES:
			_tcp.disconnect_from_host()
			_buffer.clear()
			return
		var line := _buffer.slice(0, newline).get_string_from_utf8().strip_edges()
		_buffer = _buffer.slice(newline + 1)
		if not line.is_empty():
			_parse_and_emit(line)
		newline = _buffer.find(10)
	if _buffer.size() > MAX_FRAME_BYTES:
		_tcp.disconnect_from_host()
		_buffer.clear()


func _parse_and_emit(line: String) -> void:
	var parsed = JSON.parse_string(line)
	if parsed is Dictionary:
		var type: String = str(parsed.get("type", ""))
		if type == "player_ack":
			player_ack_received.emit(parsed)
		elif type == "world_state" or parsed.has("tick"):
			world_state_updated.emit(parsed)


# Sends one typed command dictionary as a single newline-delimited JSON frame.
# Lab Notebook commands (set_memory_enabled, set_garden_mode, step) ride this
# same generic path; the client never filters or rewrites command payloads.
func send_command(cmd: Dictionary) -> void:
	if _tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED:
		var json_str := JSON.stringify(cmd) + "\n"
		_tcp.put_data(json_str.to_utf8_buffer())
