extends SceneTree

# Real caretaker playthrough against the authoritative backend.
# Captures actual frames; prints what the player can see at each point.

var main_node: Node
var net: Node
var terr: Control
var ui: Node
var out_dir: String = ""
var port: int = 8765
var state: Dictionary = {}
# A later quit() must never downgrade a failure that was already recorded.
var _failed := false
var shots: Array = []

func _init() -> void:
	out_dir = OS.get_environment("MOCHI_HARNESS_OUT")
	if out_dir == "":
		out_dir = "/tmp/mochi-audit/shots"
	var scene: PackedScene = load("res://scenes/main.tscn")
	main_node = scene.instantiate()
	root.add_child(main_node)
	net = main_node.get_node("NetworkClient")
	terr = main_node.get_node("TerrariumView")
	ui = main_node.get_node("UIController")
	net.world_state_updated.connect(func(s): state = s)
	_run()

func _fail(reason: String) -> void:
	print("[AUDIT FAIL] " + reason)
	_failed = true
	quit(1)

func _wait_state(seconds: float) -> void:
	var t := 0.0
	while t < seconds:
		await process_frame
		t += 1.0 / 60.0

func _wait_for_state() -> void:
	var t := 0.0
	while state.is_empty() and t < 20.0:
		await process_frame
		t += 1.0 / 60.0
	if state.is_empty():
		_fail("no world state received")

func _click(node: Node) -> void:
	var ctrl := node as Control
	if ctrl == null:
		_fail("cannot click non-Control")
		return
	var center: Vector2 = ctrl.get_global_rect().get_center()
	_mouse(center, MOUSE_BUTTON_LEFT, true)
	_mouse(center, MOUSE_BUTTON_LEFT, false)

func _mouse(pos: Vector2, btn: MouseButton, pressed: bool) -> void:
	var ev := InputEventMouseButton.new()
	ev.position = pos
	ev.global_position = pos
	ev.button_index = btn
	ev.pressed = pressed
	Input.parse_input_event(ev)

func _capture(name: String, note: String) -> void:
	for _i in range(4):
		await process_frame
	var img: Image = root.get_texture().get_image()
	var path := out_dir.path_join(name + ".png")
	var err: Error = img.save_png(path)
	if err != OK:
		_fail("save failed " + path)
	print("[shot] %s  %s" % [name, note])
	shots.append({"name": name, "note": note, "tick": state.get("tick", -1),
		"sim_time": state.get("sim_time", -1)})

func _status_line(label: String) -> void:
	var lines: Array = []
	for m in state.get("mochlings", []):
		var s: Dictionary = m["state"]
		lines.append("%s(%s) %s->%s [%s] E=%.2f H=%.2f F=%.2f pos=(%.1f,%.1f) motor=%s mem=%d" % [
			m.get("name", "?"), m.get("id", "?"),
			s["action"]["verb"], str(s["action"]["target_id"]),
			s["action_status"], s["body"]["energy"], s["body"]["hunger"],
			s["body"]["fatigue"], s["position"]["x"], s["position"]["y"],
			s.get("motor_mode", "?"), int(s.get("memory_bank_count", 0))])
	print("[" + label + "] tick=%d sim=%.1f night=%s" % [
		state.get("tick", -1), state.get("sim_time", -1),
		str(state.get("day_cycle", {}).get("is_night", false))])
	for l in lines:
		print("   " + l)
	var care: Dictionary = state.get("care", {})
	for c in care.get("actors", []):
		print("   care %s: can_feed=%s reason='%s' cue='%s'" % [
			c.get("mochling_id"), str(c.get("can_feed")), c.get("reason"), c.get("cue")])
	print("   statusbar: " + ui.get_node("TopBar/HBox/StatusLabel").text)

func _run() -> void:
	print("[*] connecting")
	var t := 0.0
	while not net._connected and t < 20.0:
		await process_frame
		t += 1.0 / 60.0
	if not net._connected:
		_fail("no connection")
	await _wait_for_state()
	await _wait_state(1.0)

	# --- 1. Paused fresh family: what does the player see first? ---
	_click(ui.get_node("TopBar/HBox/BtnPlayPause"))   # pause
	await _wait_state(0.8)
	_status_line("founders paused")
	await _capture("01_founders_paused", "Two founders paused at launch")

	# --- 2. Play live: watch them feed ---
	_click(ui.get_node("TopBar/HBox/BtnPlayPause"))   # resume
	await _wait_state(6.0)
	_status_line("live 6s")
	await _capture("02_live_feed", "Founders live after 6 wall seconds")
	# --- 3. Pause and step twice as the guide says ---
	_click(ui.get_node("TopBar/HBox/BtnPlayPause"))   # pause
	await _wait_state(0.5)
	for _i in range(2):
		_click(ui.get_node("TopBar/HBox/BtnStep"))
		await _wait_state(0.8)
	_status_line("after 2 steps")
	var fam: Node = main_node.get_node("FamilyUI")
	var pair_btn: Button = fam.find_child("BtnPair", true, false)
	print("[pair] disabled=%s text=%s" % [str(pair_btn.disabled), pair_btn.text])
	await _capture("03_two_steps_paused", "After two player steps")

	# --- 4. Pair, then advance to birth ---
	if pair_btn.disabled:
		print("[pair] button disabled; status label:")
	print("[pair] status label text: " + str(fam.find_child("LblPairStatus", true, false).text))
	_click(pair_btn)
	await _wait_state(1.0)
	print("[pair] after click status: " + str(fam.find_child("LblPairStatus", true, false).text))
	_status_line("after pair click")
	await _capture("04_paired", "Nesting ceremony after clicking Pair")
	for _i in range(22):
		_click(ui.get_node("TopBar/HBox/BtnStep"))
		await _wait_state(0.35)
	_status_line("after 22 steps (birth expected)")
	await _capture("05_newborn", "Newborn after ceremony")

	# --- 5. Select the child and inspect it ---
	var selector: Node = ui.get_node("TopBar/HBox/CreatureSelector")
	var child_btn: Button = selector.get_button_for_id("mochi-3")
	if child_btn:
		_click(child_btn)
		await _wait_state(1.0)
	_status_line("child selected")
	await _capture("06_child_selected", "Child selected, care card + lineage card")

	# --- 6. Live play: does the child progress? ---
	_click(ui.get_node("TopBar/HBox/BtnPlayPause"))   # resume
	for _i in range(6):
		await _wait_state(4.0)
		_status_line("live step %d" % _i)
		await _capture("07_live_%d" % _i, "Live child position sample %d" % _i)

	quit(1 if _failed else 0)
