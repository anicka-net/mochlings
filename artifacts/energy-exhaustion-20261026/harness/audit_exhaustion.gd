extends SceneTree

# Nonlethal energy exhaustion: real client, real backend, real captures.
# Play sequence: pause -> step until pairing is ready -> pair -> step until the
# child is born -> select the child -> step until its body is exhausted -> read
# the care card and hand-feed panel -> drag a berry, hand-feed, step -> read the
# card again. Every printed line is read from the live scene tree or the
# authoritative world state the client received; PNGs are real viewport captures.

var main_node: Node
var net: Node
var terr: Control
var ui: Node
var out_dir: String = ""
var state: Dictionary = {}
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
		print("  card: actor='%s' E=%s H=%s F=%s state='%s' warning='%s'" % [
			card.get_actor_text(), card.get_energy_text(), card.get_hunger_text(),
			card.get_fatigue_text(), card.get_motor_text(), card.get_warning_text()])
	var feed: Node = _feed()
	if feed:
		print("  feed: disabled=%s reason='%s' last='%s'" % [
			str(feed.is_feed_button_disabled()), feed.get_reason_text(),
			feed.get_last_feed_text()])
	for m in state.get("mochlings", []):
		var s: Dictionary = m["state"]
		print("  %s(%s) proposed=%s->%s executed_status=%s src=%s E=%.3f exhausted=%s ticks=%s" % [
			m.get("name"), m.get("id"), s["action"]["verb"], str(s["action"]["target_id"]),
			s["action_status"], str(s.get("execution_source")), s["body"]["energy"],
			str(s.get("is_exhausted", false)), str(s.get("exhausted_ticks", 0))])

func _step() -> void:
	await _click(ui.get_node("TopBar/HBox/BtnStep"))
	await _wait(0.22)

func _run() -> void:
	var t := 0.0
	while not net._connected and t < 20.0:
		await process_frame
		t += 1.0 / 60.0
	await _wait_for_state()
	await _wait(1.0)

	var fam: Node = main_node.get_node("FamilyUI")
	var pair_btn: Button = fam.find_child("BtnPair", true, false)

	await _click(ui.get_node("TopBar/HBox/BtnPlayPause"))
	await _wait(0.8)
	var steps := 0
	while pair_btn.disabled and steps < 40:
		await _step()
		steps += 1
	if pair_btn.disabled:
		_fail("pair never became available")
	await _click(pair_btn)
	await _wait(0.8)
	steps = 0
	while _actor("mochi-3").is_empty() and steps < 40:
		await _step()
		steps += 1
	if _actor("mochi-3").is_empty():
		_fail("child never born")
	print("[birth] child appeared after %d steps" % steps)

	var selector: Node = ui.get_node("TopBar/HBox/CreatureSelector")
	var child_btn: Button = selector.get_button_for_id("mochi-3")
	await _click(child_btn)
	await _wait(0.6)
	_report("child selected, fed normally")
	await _capture("01_child_selected", "Selected newborn while paused")

	# Step until the child's body actually reaches exhaustion.
	var guard := 0
	while not bool(_actor("mochi-3")["state"].get("is_exhausted", false)) and guard < 400:
		await _step()
		guard += 1
	if guard >= 400:
		_fail("child never became exhausted within 400 decisions")
	print("[exhaustion] entered after %d further decisions (tick=%d)" % [
		guard, state.get("tick", -1)])
	await _wait(0.4)
	_report("exhausted")
	var card: Node = _card()
	if card.get_motor_text().find("exhausted") == -1:
		_fail("care card does not show exhaustion: " + card.get_motor_text())
	if not card.is_warning_visible():
		_fail("care card warning line is hidden while exhausted")
	if str(_actor("mochi-3")["state"].get("execution_source")) != "physiology":
		_fail("exhausted decision is not attributed to physiology")
	await _capture("02_exhausted", "Care card: exhausted, body stopped, recovery warning")

	# Drag a real berry beside the child, bring the hand near, hand-feed.
	var child: Dictionary = _actor("mochi-3")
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
		_fail("no berry visible to offer")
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
	await _wait(0.4)
	var feed: Node = _feed()
	if feed.is_feed_button_disabled():
		_fail("hand-feed stayed disabled with food in reach: " + feed.get_reason_text())
	print("[feed] reason: " + feed.get_reason_text())
	await _click(feed.get_button())
	await _wait(0.6)
	# One decision later the body is released by the player's rescue.
	await _step()
	await _wait(0.4)
	_report("after hand-feed")
	var after: Dictionary = _actor("mochi-3")["state"]
	if bool(after.get("is_exhausted", true)):
		_fail("hand-feed did not release the exhausted body")
	if float(after["body"]["energy"]) < 0.40:
		_fail("hand-feed did not restore energy: %.3f" % float(after["body"]["energy"]))
	await _capture("03_rescued", "Hand-fed: body released, acting again")

	print("[SUMMARY] exhaustion + rescue reproduced in the real client")
	quit(0)
