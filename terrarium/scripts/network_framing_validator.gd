extends SceneTree

func _initialize() -> void:
	var net = load("res://scripts/network_client.gd").new()
	var frames: Array = []
	net.world_state_updated.connect(func(frame): frames.append(frame))
	var payload := '{"tick":1,"text":"přátelství"}\n'.to_utf8_buffer()
	var split := payload.find(197) + 1
	net._consume_bytes(payload.slice(0, split))
	assert(frames.is_empty())
	net._consume_bytes(payload.slice(split))
	assert(frames.size() == 1 and frames[0]["text"] == "přátelství")
	net._consume_bytes('{"tick":'.to_utf8_buffer())
	net._connect_to_server() # Reconnect discards the previous stream's partial JSON.
	net._consume_bytes('{"tick":2}\n'.to_utf8_buffer())
	assert(frames.size() == 2 and frames[1]["tick"] == 2)
	var oversized := PackedByteArray()
	oversized.resize(net.MAX_FRAME_BYTES + 1)
	oversized.fill(120)
	net._consume_bytes(oversized)
	assert(net._buffer.is_empty())
	var view = load("res://scripts/terrarium_view.gd").new()
	view.is_dragging = true
	view.held_entity_id = "red_berry"
	view.pending_reconcile_entity_id = "red_berry"
	view.clear_local_interactions()
	assert(not view.is_dragging and view.held_entity_id.is_empty() and view.pending_reconcile_entity_id.is_empty())
	print("PASS: split UTF-8, reconnect framing, frame bound, local drag cleanup")
	net.free()
	view.free()
	quit(0)
