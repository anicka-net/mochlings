extends SceneTree

# Client integration smoke test (NOT a human playtest).
#
# Drives the real Godot client against the real authoritative CPU backend:
# offline launch, pairing through the family panel's Pair button (a real
# InputEvent click, not a backend command), newborn appearance and selection
# through the creature selector, pause/resume through the top bar, hand-feeding
# with the hand beside the child, save/load and world reset through the top-bar
# buttons. The telemetry continuity check is done by run_client_smoke.py on the
# backend's JSONL file after this scene exits.

var main_node: Node
var net: Node
var terr: Control
var ui: Node
var out_dir: String = ""
var state: Dictionary = {}
# A later quit() must never downgrade a failure that was already recorded.
var _failed := false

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

func _wait(seconds: float) -> void:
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

func _mouse(pos: Vector2, btn: MouseButton, pressed: bool) -> void:
	var ev := InputEventMouseButton.new()
	ev.position = pos
	ev.global_position = pos
	ev.button_index = btn
	ev.pressed = pressed
	Input.parse_input_event(ev)

func _motion(pos: Vector2) -> void:
	var ev := InputEventMouseMotion.new()
	ev.position = pos
	ev.global_position = pos
	Input.parse_input_event(ev)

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
	if node == null:
		print("[click] MISSING NODE")
		return
	var ctrl := node as Control
	var center: Vector2 = ctrl.get_global_rect().get_center()
	_motion(center)
	await process_frame
	_mouse(center, MOUSE_BUTTON_LEFT, true)
	_mouse(center, MOUSE_BUTTON_LEFT, false)
	await process_frame

func _screen_of(x: float, y: float) -> Vector2:
	return Vector2(terr.terrarium_origin.x + x * terr.meter_to_pixels - terr.camera_scroll_x,
		terr.terrarium_origin.y + y * terr.meter_to_pixels - terr.camera_scroll_y)

func _capture(name: String, note: String) -> void:
	for _i in range(4):
		await process_frame
	var img: Image = root.get_texture().get_image()
	var err: Error = img.save_png(out_dir.path_join(name + ".png"))
	if err != OK:
		_fail("save failed " + name)
	print("[shot] %s  %s (tick=%d)" % [name, note, state.get("tick", -1)])

func _actor(id: String) -> Dictionary:
	for m in state.get("mochlings", []):
		if str(m.get("id")) == id:
			return m
	return {}

func _card() -> Node:
	return main_node.get("_care_card")

func _feed() -> Node:
	return main_node.get("_hand_feed_control")

func _report(label: String) -> void:
	print("=== " + label + " (tick=%d sim=%.1f) ===" % [state.get("tick", -1), state.get("sim_time", -1)])
	var card: Node = _card()
	if card:
		print("  card: actor='%s' E=%s H=%s F=%s state='%s' mem=%s" % [
			card.get_actor_text(), card.get_energy_text(), card.get_hunger_text(),
			card.get_fatigue_text(), card.get_motor_text(), card.get_memories_text()])
	var feed: Node = _feed()
	if feed:
		print("  feed: disabled=%s reason='%s' last='%s' err='%s'" % [
			str(feed.is_feed_button_disabled()), feed.get_reason_text(),
			feed.get_last_feed_text(), feed.get_ack_error_text()])
	print("  statusbar: " + ui.get_node("TopBar/HBox/StatusLabel").text)
	print("  pointer: " + terr.get_node("InputTelemetryLabel").text)
	for m in state.get("mochlings", []):
		var s: Dictionary = m["state"]
		print("  %s(%s) %s->%s [%s] src=%s E=%.2f H=%.2f F=%.2f pos=(%.2f,%.2f) motor=%s mem=%d" % [
			m.get("name"), m.get("id"), s["action"]["verb"], str(s["action"]["target_id"]),
			s["action_status"], s.get("execution_source"), s["body"]["energy"], s["body"]["hunger"],
			s["body"]["fatigue"], s["position"]["x"], s["position"]["y"], s.get("motor_mode"),
			int(s.get("memory_bank_count", 0))])

func _run() -> void:
	var t := 0.0
	while not net._connected and t < 20.0:
		await process_frame
		t += 1.0 / 60.0
	await _wait_for_state()
	await _wait(1.0)

	# --- 1. Offline launch, frozen checkpoint, cozy-v2 -------------------------
	print("[launch] connected=%s tick=%d" % [
		str(net._connected), int(state.get("tick", -1))])
	var care: Dictionary = state.get("care", {})
	var profile: Dictionary = care.get("profile", {})
	print("[launch] backend care profile: name='%s' expense_scale=%s" % [
		str(profile.get("name", "")), str(profile.get("expense_scale", ""))])
	var family: Dictionary = state.get("family", {})
	var pairs: Array = family.get("pairs", [])
	var ready := 0
	for pair in pairs:
		if bool(pair.get("ready", false)):
			ready += 1
	print("[launch] family view: %d candidate pairs, %d ready" % [pairs.size(), ready])
	if str(profile.get("name", "")) != "cozy-v2":
		_fail("backend is not running the cozy-v2 care profile: '%s'" % str(profile.get("name", "")))
		return
	await _capture("01_launch", "Client connected to the offline backend")

	# --- 2. Pairing through the UI -------------------------------------------
	var fam: Node = main_node.get_node("FamilyUI")
	var pair_status: Label = fam.find_child("LblPairStatus", true, false)
	var pair_btn: Button = fam.find_child("BtnPair", true, false)
	await _click(ui.get_node("TopBar/HBox/BtnPlayPause"))
	await _wait(0.8)
	var steps := 0
	while pair_btn.disabled and steps < 40:
		await _click(ui.get_node("TopBar/HBox/BtnStep"))
		await _wait(0.45)
		steps += 1
	print("[pair] after %d UI steps: '%s' disabled=%s" % [steps, pair_status.text, str(pair_btn.disabled)])
	if pair_btn.disabled:
		_fail("pair button never became available through the UI")
		return
	await _click(pair_btn)
	await _wait(0.8)
	print("[pair] clicked Pair button in the UI: '%s'" % pair_status.text)
	await _capture("02_paired", "Paired through the family panel button")

	var births := 0
	while _actor("mochi-3").is_empty() and births < 40:
		await _click(ui.get_node("TopBar/HBox/BtnStep"))
		await _wait(0.35)
		births += 1
	if _actor("mochi-3").is_empty():
		_fail("no newborn appeared after pairing through the UI")
		return
	var child: Dictionary = _actor("mochi-3")
	print("[birth] newborn '%s' (%s) appeared after %d further UI steps at tick %d" % [
		str(child.get("name")), str(child.get("id")), births, int(state.get("tick", -1))])
	print("[birth] newborn body: E=%.3f H=%.3f F=%.3f mem=%s" % [
		float(child["state"]["body"]["energy"]), float(child["state"]["body"]["hunger"]),
		float(child["state"]["body"]["fatigue"]), str(child["state"].get("memory_bank_count"))])
	await _capture("03_birth", "Newborn in the nest")

	# --- 3. Selection through the creature selector --------------------------
	var selector: Node = ui.get_node("TopBar/HBox/CreatureSelector")
	var child_btn: Button = selector.get_button_for_id("mochi-3")
	if child_btn == null:
		_fail("creature selector has no button for the newborn")
		return
	await _click(child_btn)
	await _wait(0.9)
	var card: Node = _card()
	print("[select] care card shows actor '%s'" % str(card.get_actor_text() if card else ""))
	if card == null or str(card.get_actor_text()).find("mochi-3") < 0:
		_fail("selecting the newborn did not switch the care card")
		return
	await _capture("04_child_selected", "Newborn selected via the creature selector")

	# --- 4. Pause / resume ---------------------------------------------------
	var tick_paused := int(state.get("tick", -1))
	await _click(ui.get_node("TopBar/HBox/BtnPlayPause"))
	await _wait(2.0)
	var tick_running := int(state.get("tick", -1))
	print("[pause] resumed for 2s: tick %d -> %d" % [tick_paused, tick_running])
	if tick_running <= tick_paused:
		_fail("resume did not advance the world")
		return
	await _click(ui.get_node("TopBar/HBox/BtnPlayPause"))
	await _wait(1.0)
	var tick_stopped := int(state.get("tick", -1))
	await _wait(1.0)
	print("[pause] paused: tick %d -> %d (should be unchanged)" % [tick_stopped, int(state.get("tick", -1))])
	if int(state.get("tick", -1)) != tick_stopped:
		_fail("pause did not stop the world")
		return

	# --- 5. Hand-feed --------------------------------------------------------
	# Deterministic: drag a berry to the child with the real hand first, so the
	# caretaker's hand can actually reach something edible, then press F6.
	var cpos: Dictionary = child["state"]["position"]
	var berry: Dictionary = {}
	var best := 1e9
	for e in state.get("entities", []):
		if str(e.get("color")) == "red" and str(e.get("shape")) == "circle":
			var dx := float(e["position"]["x"]) - float(cpos["x"])
			var dy := float(e["position"]["y"]) - float(cpos["y"])
			var d := sqrt(dx * dx + dy * dy)
			if d < best:
				best = d
				berry = e
	if berry.is_empty():
		_fail("no berry available to place beside the newborn")
		return
	print("[drag] nearest red circle %s at %s, %.2fm away" % [
		berry.get("id"), str(berry.get("position")), best])
	var from_px := _screen_of(float(berry["position"]["x"]), float(berry["position"]["y"]))
	var to_px := _screen_of(float(cpos["x"]) + 0.45, float(cpos["y"]))
	_motion(from_px)
	await _wait(0.2)
	_mouse(from_px, MOUSE_BUTTON_LEFT, true)
	await _wait(0.2)
	for i in range(8):
		_motion(from_px.lerp(to_px, float(i + 1) / 8.0))
		await _wait(0.10)
	_mouse(to_px, MOUSE_BUTTON_LEFT, false)
	await _wait(0.8)
	_report("after drag")
	_motion(_screen_of(float(cpos["x"]), float(cpos["y"])))
	await _wait(0.6)
	_report("hand beside child")
	_key(KEY_F6)
	await _wait(1.2)
	_report("after F6")
	var feed: Node = _feed()
	var feed_text := str(feed.get_last_feed_text() if feed else "")
	var feed_error := str(feed.get_ack_error_text() if feed else "")
	print("[feed] last='%s' err='%s'" % [feed_text, feed_error])
	if feed_text.find("Hand-fed") < 0:
		_fail("hand-feed produced no success acknowledgement (last='%s' err='%s')" % [
			feed_text, feed_error])
		return
	await _capture("05_hand_feed", "Hand-feed succeeded on the care panel")

	# --- 6. Save / load / reset through the top bar --------------------------
	var acks: Array = []
	net.player_ack_received.connect(func(a): acks.append(a))
	await _click(ui.get_node("TopBar/HBox/BtnSave"))
	await _wait(1.2)
	var saved_path := ""
	for a in acks:
		if str(a.get("saved_path", "")) != "":
			saved_path = str(a.get("saved_path"))
	print("[save] backend wrote '%s'" % saved_path)
	if saved_path == "":
		_fail("save button produced no ack carrying saved_path")
		return
	for _i in range(3):
		await _click(ui.get_node("TopBar/HBox/BtnStep"))
		await _wait(0.3)
	var tick_before_load := int(state.get("tick", -1))
	acks.clear()
	await _click(ui.get_node("TopBar/HBox/BtnLoad"))
	await _wait(1.2)
	print("[load] tick %d -> %d" % [tick_before_load, int(state.get("tick", -1))])
	if int(state.get("tick", -1)) == tick_before_load:
		_fail("load did not restore the saved world tick")
		return
	for _i in range(2):
		await _click(ui.get_node("TopBar/HBox/BtnStep"))
		await _wait(0.3)
	print("[load] decisions continue after load: tick %d" % int(state.get("tick", -1)))

	var tick_before_reset := int(state.get("tick", -1))
	await _click(ui.get_node("TopBar/HBox/BtnReset"))
	await _wait(1.2)
	print("[reset] tick %d -> %d" % [tick_before_reset, int(state.get("tick", -1))])
	for _i in range(3):
		await _click(ui.get_node("TopBar/HBox/BtnStep"))
		await _wait(0.3)
	print("[reset] decisions continue after reset: tick %d" % int(state.get("tick", -1)))
	await _capture("06_after_reset", "World reset and stepping again")

	print("[done] smoke sequence complete at tick %d" % int(state.get("tick", -1)))
	quit(0)
