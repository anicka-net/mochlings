extends SceneTree

# Focused probe: does the focused toolbar button swallow SPACE / arrow keys?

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
	for pressed in [true, false]:
		var ev := InputEventMouseButton.new()
		ev.position = center
		ev.global_position = center
		ev.button_index = MOUSE_BUTTON_LEFT
		ev.pressed = pressed
		Input.parse_input_event(ev)
	await process_frame

func _status(label: String) -> void:
	var focus = root.get_viewport().gui_get_focus_owner()
	print("%s: paused=%s tick=%d focus=%s" % [
		label, str(state.get("is_paused")), int(state.get("tick", -1)),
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

	_status("start (world running)")
	_key(KEY_SPACE)
	await _wait(0.6)
	_status("after SPACE with no focus")

	# Player clicks Step, which leaves focus on BtnStep.
	await _click(ui.get_node("TopBar/HBox/BtnStep"))
	await _wait(0.6)
	_status("after clicking Step")
	var tick_before := int(state.get("tick", -1))
	_key(KEY_SPACE)
	await _wait(0.8)
	_status("after SPACE with BtnStep focused")
	print("  tick before=%d after=%d (expected: same tick, world paused)" % [
		tick_before, int(state.get("tick", -1))])

	# Same probe for the 2x speed button.
	await _click(ui.get_node("TopBar/HBox/BtnSpeed2"))
	await _wait(0.5)
	_status("after clicking 2x")
	_key(KEY_SPACE)
	await _wait(0.8)
	_status("after SPACE with BtnSpeed2 focused")

	quit(0)
