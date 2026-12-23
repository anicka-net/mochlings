extends SceneTree

var sent: Array = []
var failures := 0

func _init() -> void:
	call_deferred("_run")

func check(ok: bool, message: String) -> void:
	if not ok:
		failures += 1
		push_error(message)

func click(view, where: Vector2, down: bool, button := MOUSE_BUTTON_LEFT) -> void:
	var event := InputEventMouseButton.new()
	event.button_index = button
	event.position = where
	event.pressed = down
	view._gui_input(event)

func _run() -> void:
	var main = load("res://scenes/main.tscn").instantiate()
	root.add_child(main)
	await process_frame
	var view = main.get_node("TerrariumView")
	view.command_requested.connect(func(cmd): sent.append(cmd))
	var overlay = main.get_node("TerrariumView/DeviceOverlay")
	var dev_sent: Array = []
	overlay.command_requested.connect(func(cmd): dev_sent.append(cmd))
	overlay.set_build_active(true)
	overlay.set_tool("place_gate")
	overlay._apply_tool_click(Vector2(6.0, 4.0))
	check(dev_sent.size() == 1 and dev_sent[0].command == "place_device" and dev_sent[0].kind == "bramble_gate" and is_equal_approx(dev_sent[0].x, 6.0) and is_equal_approx(dev_sent[0].y, 4.0), "Unified bramble_gate (x, y) placement failed")
	overlay.set_build_active(false)
	view._place_bramble(-1.0)
	view._place_bramble(view.world_bounds.x + 1.0)
	check(sent.size() == 0, "Out-of-world marker sent")
	click(view, view.get_shelf_slot_rect(0).get_center(), true)
	click(view, view.sim_to_screen(Vector2(6,4)), false)
	check(sent.size() == 1 and sent[0].command != "place_bramble", "Ordinary shelf drop broken")
	var marker := {"active":true, "x":6.0, "half_width":0.35, "left":true, "right":false,
		"bloom":false, "contributors":["mochi-1"], "push_seq":1, "push_actor":"mochi-1",
		"push_x":6.0, "push_y":4.0}
	var state := {"bramblebounce":marker, "mochlings":[{"id":"mochi-1","state":{"appearance":{"accent_color":"#ffaa33"}}}]}
	view._update_bramble(state)
	check(view._bramble_coats["mochi-1"] == Color("#ffaa33"), "Missing coat")
	view._push_age = 0.5
	view._update_bramble(state)
	check(view._push_age == 0.5, "Repeated snapshot restarted contact")
	for bloom in [false,true]:
		marker.bloom = bloom
		marker.right = bloom
		view._update_bramble(state)
		view.queue_redraw()
		await process_frame
		await process_frame
	view._update_bramble({})
	check(view._bramble.is_empty() and view._bramble_coats.is_empty(), "Stale arch after reconnect")
	print("Bramblebounce failures: ", failures)
	quit(failures)
