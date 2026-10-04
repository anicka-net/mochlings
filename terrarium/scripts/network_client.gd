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
var _buffer: String = ""


func _ready() -> void:
	_connect_to_server()


func _connect_to_server() -> void:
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
				var chunk := (bytes[1] as PackedByteArray).get_string_from_utf8()
				_buffer += chunk
				while "\n" in _buffer:
					var parts := _buffer.split("\n", true, 1)
					var line := parts[0].strip_edges()
					_buffer = parts[1] if parts.size() > 1 else ""
					if line.length() > 0:
						_parse_and_emit(line)

	elif status == StreamPeerTCP.STATUS_ERROR or status == StreamPeerTCP.STATUS_NONE:
		if _connected:
			_connected = false
			disconnected.emit()

		_reconnect_timer += delta
		if _reconnect_timer >= 1.5:
			_reconnect_timer = 0.0
			_connect_to_server()


func _parse_and_emit(line: String) -> void:
	var parsed = JSON.parse_string(line)
	if parsed is Dictionary:
		var type: String = str(parsed.get("type", ""))
		if type == "player_ack":
			player_ack_received.emit(parsed)
		elif type == "world_state" or parsed.has("tick"):
			world_state_updated.emit(parsed)


func send_command(cmd: Dictionary) -> void:
	if _tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED:
		var json_str := JSON.stringify(cmd) + "\n"
		_tcp.put_data(json_str.to_utf8_buffer())
