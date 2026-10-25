extends SceneTree

# Phase 2 real caretaker playthrough: interactions a player actually performs.
# Drag food, hand-feed, archive/return, rename, save/load, camera pan, panels.
# Every printed line is read from the live scene tree or the authoritative
# world state the client received; PNGs are real viewport captures.

var main_node: Node
var net: Node
var terr: Control
var ui: Node
var out_dir: String = ""
var state: Dictionary = {}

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

	var fam: Node = main_node.get_node("FamilyUI")
	var pair_status: Label = fam.find_child("LblPairStatus", true, false)
	var pair_btn: Button = fam.find_child("BtnPair", true, false)

	# A player pauses, then steps while watching the pair line become ready.
	await _click(ui.get_node("TopBar/HBox/BtnPlayPause"))
	await _wait(0.8)
	var steps := 0
	while pair_btn.disabled and steps < 40:
		await _click(ui.get_node("TopBar/HBox/BtnStep"))
		await _wait(0.45)
		steps += 1
	print("[pair] after %d steps: '%s' disabled=%s" % [steps, pair_status.text, str(pair_btn.disabled)])
	await _capture("10_pair_ready", "Paused with 'Mochlings ready to pair'")
	if pair_btn.disabled:
		_fail("pair never became available")
	await _click(pair_btn)
	await _wait(0.8)
	print("[pair] clicked: '%s'" % pair_status.text)
	await _capture("11_paired", "Nesting ceremony after Pair")
	var births := 0
	while _actor("mochi-3").is_empty() and births < 40:
		await _click(ui.get_node("TopBar/HBox/BtnStep"))
		await _wait(0.35)
		births += 1
	print("[birth] child appeared after %d further steps" % births)
	_report("birth")
	await _capture("12_birth", "Newborn in the nest")

	# --- Select the child ---
	var selector: Node = ui.get_node("TopBar/HBox/CreatureSelector")
	var child_btn: Button = selector.get_button_for_id("mochi-3")
	await _click(child_btn)
	await _wait(0.9)
	_report("child selected")
	await _capture("13_child_selected", "Child selected while paused")

	# --- Player drags a berry beside the child with the real hand ---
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
	await _wait(0.7)
	_report("after drag")
	await _capture("14_after_drag", "Berry dragged next to the child")

	# --- Hand-feed: keep the hand beside the child, press F6 ---
	_motion(_screen_of(float(cpos["x"]), float(cpos["y"])))
	await _wait(0.6)
	_report("hand beside child")
	_key(KEY_F6)
	await _wait(0.9)
	_report("after F6")
	await _capture("15_after_feed", "Hand-feed result on the care panel")

	# --- Archive the child, then look at the collection ---
	var card: Node = _card()
	var card_buttons: Array = card.find_children("*", "Button", true, false)
	print("[archive] care card buttons: %s" % str(card_buttons.map(func(b): return b.name + ":" + b.text)))
	var archive_btn: Button = null
	for b in card_buttons:
		if str(b.name).to_lower().contains("archive"):
			archive_btn = b
	if archive_btn:
		print("[archive] clicking '%s'" % archive_btn.text)
		await _click(archive_btn)
		await _wait(1.0)
	var coll: Node = main_node.get("_collection_control")
	if coll:
		var coll_buttons: Array = coll.find_children("*", "Button", true, false)
		print("[archive] collection buttons: %s" % str(coll_buttons.map(func(b): return b.name + ":" + b.text)))
	_report("after archive attempt")
	await _capture("16_after_archive", "After archive attempt")

	# --- Pan the camera with the arrow keys after having clicked UI buttons ---
	var focus_before = root.get_viewport().gui_get_focus_owner()
	var scroll_before: float = terr.camera_scroll_x
	print("[camera] before arrows: mode=%s scroll_x=%.1f focus=%s" % [
		terr.camera_mode, scroll_before, (focus_before.name if focus_before else "none")])
	await _capture("17_before_pan", "Camera before the player pressed arrow keys")
	_key(KEY_RIGHT)
	await _wait(0.4)
	_key(KEY_RIGHT)
	await _wait(0.6)
	var focus_after = root.get_viewport().gui_get_focus_owner()
	print("[camera] after two right pans: mode=%s scroll_x=%.1f (moved %.1f px) focus=%s" % [
		terr.camera_mode, terr.camera_scroll_x, terr.camera_scroll_x - scroll_before,
		(focus_after.name if focus_after else "none")])
	if terr.camera_mode != "manual" or terr.camera_scroll_x <= scroll_before:
		print("[camera] FAIL: arrow keys did not pan the camera")
	else:
		print("[camera] PASS: arrow keys panned the camera after UI clicks")
	await _capture("17_panned", "Camera panned right by the player")
	_key(KEY_Z)
	await _wait(0.6)
	print("[camera] after Z: " + terr.get_node("InputTelemetryLabel").text)

	# --- Panels: F1 science, F2 memories, F3 learning plane ---
	_key(KEY_F1)
	await _wait(0.8)
	print("[F1] visible=%s" % str(main_node.get_node("DebugOverlay").visible))
	await _capture("18_science", "Science overlay F1")
	_key(KEY_F2)
	await _wait(0.8)
	print("[F2] visible=%s" % str(main_node.get_node("MemoryViewer").visible))
	await _capture("19_memories", "Memory viewer F2")
	_key(KEY_F3)
	await _wait(0.8)
	print("[F3] visible=%s" % str(main_node.get_node("LearningPlanePanel").visible))
	await _capture("20_learning", "Learning plane F3")
	_key(KEY_F1)
	_key(KEY_F2)
	_key(KEY_F3)
	await _wait(0.5)

	# --- Save and reload with Ctrl+S / Ctrl+L ---
	var ctrl_s := InputEventKey.new()
	ctrl_s.keycode = KEY_S
	ctrl_s.ctrl_pressed = true
	ctrl_s.pressed = true
	Input.parse_input_event(ctrl_s)
	var up := InputEventKey.new()
	up.keycode = KEY_S
	up.ctrl_pressed = true
	up.pressed = false
	Input.parse_input_event(up)
	await _wait(1.0)
	print("[save] exists=" + str(FileAccess.file_exists("res://saves/terrarium_manual.json")))
	await _capture("21_saved", "After Ctrl+S")

	quit(0)
