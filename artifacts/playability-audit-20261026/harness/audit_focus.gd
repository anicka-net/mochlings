extends SceneTree

# Focused probe: do arrow keys pan the camera before and after a button click?

var main_node: Node
var net: Node
var terr: Control
var ui: Node
var state: Dictionary = {}

func _init() -> void:
	var scene: PackedScene = load("res://scenes/main.tscn")
	main_node = scene.instantiate()
	root.add_child(main_node)
	net = main_node.get_node("NetworkClient")
	terr = main_node.get_node("TerrariumView")
	ui = main_node.get_node("UIController")
	net.world_state_updated.connect(func(s): state = s)
	_run()

func _wait(seconds: float) -> void:
	var t := 0.0
	while t < seconds:
		await process_frame
		t += 1.0 / 60.0

func _key(code: Key) -> void:
	var ev := InputEventKey.new()
	ev.keycode = code
	ev.pressed = true
	Input.parse_input_event(ev)
	var up := InputEventKey.new()
	up.keycode = code
	up.pressed = false
	Input.parse_input_event(up)

func _click(node: Node) -> void:
	var ctrl := node as Control
	var center: Vector2 = ctrl.get_global_rect().get_center()
	var motion := InputEventMouseMotion.new()
	motion.position = center
	motion.global_position = center
	Input.parse_input_event(motion)
	await process_frame
	var ev := InputEventMouseButton.new()
	ev.position = center
	ev.global_position = center
	ev.button_index = MOUSE_BUTTON_LEFT
	ev.pressed = true
	Input.parse_input_event(ev)
	var up := InputEventMouseButton.new()
	up.position = center
	up.global_position = center
	up.button_index = MOUSE_BUTTON_LEFT
	up.pressed = false
	Input.parse_input_event(up)
	await process_frame

func _cam(label: String) -> void:
	var focus = root.get_viewport().gui_get_focus_owner()
	print("%s: camera_mode=%s scroll=(%d,%d) target=(%d,%d) focus=%s" % [
		label, terr.camera_mode, int(terr.camera_scroll_x), int(terr.camera_scroll_y),
		int(terr.target_camera_scroll_x), int(terr.target_camera_scroll_y),
		(focus.name if focus else "none")])

func _run() -> void:
	var t := 0.0
	while not net._connected and t < 20.0:
		await process_frame
		t += 1.0 / 60.0
	t = 0.0
	while state.is_empty() and t < 20.0:
		await process_frame
		t += 1.0 / 60.0
	await _wait(1.0)

	_cam("before any click")
	_key(KEY_RIGHT)
	await _wait(0.5)
	_cam("after RIGHT (no click yet)")

	await _click(ui.get_node("TopBar/HBox/BtnPlayPause"))
	await _wait(0.5)
	_cam("after clicking Pause")
	_key(KEY_RIGHT)
	await _wait(0.5)
	_cam("after RIGHT (Pause clicked)")

	await _click(ui.get_node("TopBar/HBox/BtnStep"))
	await _wait(0.5)
	_cam("after clicking Step")
	_key(KEY_RIGHT)
	await _wait(0.5)
	_cam("after RIGHT (Step clicked)")

	# Try releasing focus explicitly, like a player would need to.
	root.get_viewport().gui_release_focus()
	await _wait(0.3)
	_key(KEY_RIGHT)
	await _wait(0.5)
	_cam("after RIGHT with focus released")

	# Z (follow/overview) with focus still held by a toolbar button.
	await _click(ui.get_node("TopBar/HBox/BtnSpeed4"))
	await _wait(0.4)
	_cam("after clicking 4x")
	_key(KEY_Z)
	await _wait(0.6)
	_cam("after Z with button focused")
	_key(KEY_Z)
	await _wait(0.6)
	_cam("after second Z")
	root.get_viewport().gui_release_focus()
	_key(KEY_Z)
	await _wait(0.6)
	_cam("after Z with focus released")

	# Middle-mouse drag panning for comparison.
	var ev := InputEventMouseButton.new()
	ev.position = Vector2(640, 400)
	ev.global_position = Vector2(640, 400)
	ev.button_index = MOUSE_BUTTON_MIDDLE
	ev.pressed = true
	Input.parse_input_event(ev)
	await _wait(0.1)
	for i in range(5):
		var mm := InputEventMouseMotion.new()
		mm.position = Vector2(640 + 40 * (i + 1), 400)
		mm.global_position = mm.position
		mm.relative = Vector2(40, 0)
		mm.button_mask = MOUSE_BUTTON_MASK_MIDDLE
		Input.parse_input_event(mm)
		await _wait(0.05)
	var ev2 := InputEventMouseButton.new()
	ev2.position = Vector2(840, 400)
	ev2.global_position = Vector2(840, 400)
	ev2.button_index = MOUSE_BUTTON_MIDDLE
	ev2.pressed = false
	Input.parse_input_event(ev2)
	await _wait(0.5)
	_cam("after middle drag")

	quit(0)
