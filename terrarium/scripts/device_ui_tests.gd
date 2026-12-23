extends SceneTree

# WS-D headless validator: Build (B) causal contraption UI.
# Run with: godot --headless --path terrarium -s res://scripts/device_ui_tests.gd
#
# Covers:
# - main.tscn instantiates BtnBuild, DeviceOverlay and DeviceToolbar cleanly
# - Build (B) starts hidden; toggles via BtnBuild and the B hotkey
#   (blocked while typing in DialogueInput, ignored with Ctrl held)
# - Every build tool emits the exact typed command payload validated by
#   mochi/terrarium/protocol.py (place / move / remove / connect /
#   disconnect / test / load_device_preset / clear_devices), with player_seq
#   added by main.gd and never a mochling_id injected
# - DeviceOverlay consumes ZERO input while build_mode_active == false, and
#   build clicks over blocking UI panels pass through untouched
# - Escape / right-click cancel an active wire or move selection
# - Device rendering stays anchored to the world via sim_to_screen
# - Recent audit events light up the plate ring and wire pulse
# - Toolbar ACK honesty: backend errors surface, success waits for the ACK
# - Toolbar layout: zero overlap at 1280x800 and 960x640 with the TopBar,
#   biome quick-jump strip, supplies shelf, inspector column, Talk bar

var _pass_count: int = 0
var _fail_count: int = 0
var _captured: Array = []

const PLATE_ID := "plate-1"
const DISPENSER_ID := "dispenser-1"
const LINK_ID := "link-1"
const PLATE_SIM := Vector2(57.0, 11.0)
const DISPENSER_SIM := Vector2(59.0, 11.0)


func _assert(condition: bool, message: String) -> void:
	if condition:
		_pass_count += 1
		print("  [PASS] ", message)
	else:
		_fail_count += 1
		printerr("  [FAIL] ", message)


func _init() -> void:
	print("=== Running Device Build UI Headless Tests ===")
	call_deferred("_run_all")


func _capture(cmd: Dictionary) -> void:
	_captured.append(cmd.duplicate())


func _run_all() -> void:
	# A headless window starts at 64x64 and ignores the first size request.
	root.size = Vector2i(1280, 800)
	for _i in range(2):
		await process_frame
	root.size = Vector2i(1280, 800)
	for _i in range(2):
		await process_frame

	var main_scene: PackedScene = load("res://scenes/main.tscn")
	if main_scene == null:
		_assert(false, "Could not load res://scenes/main.tscn")
		_finish()
		return
	var main: Node = main_scene.instantiate()
	if "_botanical_ui_enabled" in main:
		main._botanical_ui_enabled = false
	root.add_child(main)
	for _i in range(3):
		await process_frame

	var terr = main.get_node_or_null("TerrariumView")
	var overlay = main.get_node_or_null("TerrariumView/DeviceOverlay")
	var toolbar = main.get_node_or_null("DeviceToolbar")
	var btn_build = main.get_node_or_null("UIController/TopBar/HBox/BtnBuild")
	if terr == null or overlay == null or toolbar == null or btn_build == null:
		_assert(terr != null, "TerrariumView instantiated")
		_assert(overlay != null, "DeviceOverlay instantiated as child of TerrariumView")
		_assert(toolbar != null, "DeviceToolbar instantiated on Main")
		_assert(btn_build != null, "BtnBuild present in TopBar/HBox")
		_finish()
		return

	overlay.command_requested.connect(_capture)
	toolbar.command_requested.connect(_capture)

	await _test_instantiation(main, terr, overlay, toolbar, btn_build)

	var state := _make_device_state(true, false)
	main._on_world_state_updated(state)
	for _i in range(3):
		await process_frame

	await _test_toggle(btn_build, main, toolbar, overlay)
	await _test_hotkey(main, toolbar)
	await _test_place_commands(main, terr, overlay)
	await _test_wire_commands(main, terr, overlay)
	await _test_move_test_remove_commands(main, terr, overlay)
	await _test_toolbar_commands(main, toolbar)
	await _test_cancel_and_zero_consumption(main, terr, overlay)
	await _test_events_and_anchoring(main, terr, overlay)
	await _test_ack_honesty(toolbar)
	await _test_layout(main, terr, toolbar)

	main.queue_free()
	await process_frame
	_finish()


func _finish() -> void:
	print("=== Device Build UI Summary: %d passed, %d failed ===" % [_pass_count, _fail_count])
	quit(1 if _fail_count > 0 else 0)


# ------------------------------------------------------------------ fixtures


func _make_device_state(with_link: bool, with_pulse_event: bool) -> Dictionary:
	var fixture_text := FileAccess.get_file_as_string("res://fixtures/population_state.json")
	var state: Dictionary = JSON.parse_string(fixture_text)
	state["habitat_profile"] = "multi_biome"
	state["bounds"] = {"width": 60.0, "height": 14.0}
	state["nest"] = {"x": 2.5, "y": 12.5, "radius": 1.8}
	state["zones"] = [
		{"id": "greenhouse", "name": "Greenhouse", "x_start": 0.0, "x_end": 15.0},
		{"id": "meadow", "name": "Meadow", "x_start": 15.0, "x_end": 30.0},
		{"id": "forest", "name": "Forest", "x_start": 30.0, "x_end": 45.0},
		{"id": "beach", "name": "Beach", "x_start": 45.0, "x_end": 60.0},
	]
	state["topology"] = {"surfaces": [
		{"id": "beach_floor", "zone_id": "garden", "level": 0, "is_ramp": false,
			"x_start": 45.0, "x_end": 60.0, "y_start": 12.2, "y_end": 12.2},
	]}
	var recent: Array = []
	if with_pulse_event:
		recent.append({
			"event": "plate_rising_edge", "kind": "pressure_plate",
			"device_id": PLATE_ID, "source": "autonomous_occupancy",
			"actor_ids": ["mochi-1"], "triggered_by": null, "status": "signal",
			"entity_id": null, "stock": 4, "sim_clock": 10.0, "tick": 100,
		})
	state["devices"] = {
		"devices": [
			{"id": PLATE_ID, "kind": "pressure_plate",
				"x": PLATE_SIM.x, "y": PLATE_SIM.y, "radius": 1.0,
				"debounce_s": 0.8, "active": true, "occupied_by": ["mochi-1"],
				"last_edge_sim": 10.0, "trigger_count": 3},
			{"id": DISPENSER_ID, "kind": "berry_dispenser",
				"x": DISPENSER_SIM.x, "y": DISPENSER_SIM.y, "stock": 4,
				"max_stock": 6, "cooldown_s": 6.0, "next_ready_sim": 12.0,
				"last_triggered_sim": 5.0, "dispensed_count": 2},
		],
		"links": [{"id": LINK_ID, "source_id": PLATE_ID, "target_id": DISPENSER_ID}] if with_link else [],
		"sim_clock": 10.0,
		"recent_events": recent,
	}
	state["presentation_sync"] = true
	var mochlings = state.get("mochlings", [])
	if mochlings is Array and not (mochlings as Array).is_empty():
		var primary: Dictionary = (mochlings as Array)[0]
		if primary.has("state"):
			primary["state"]["position"] = {"x": 57.5, "y": 11.0}
	return state


func _click_at(screen_pos: Vector2) -> InputEventMouseButton:
	var ev := InputEventMouseButton.new()
	ev.button_index = MOUSE_BUTTON_LEFT
	ev.pressed = true
	ev.position = screen_pos
	return ev


func _right_click_at(screen_pos: Vector2) -> InputEventMouseButton:
	var ev := InputEventMouseButton.new()
	ev.button_index = MOUSE_BUTTON_RIGHT
	ev.pressed = true
	ev.position = screen_pos
	return ev


func _key(code: int, ctrl: bool = false) -> InputEventKey:
	var ev := InputEventKey.new()
	ev.keycode = code
	ev.pressed = true
	ev.echo = false
	ev.ctrl_pressed = ctrl
	return ev


func _pop_captured() -> Dictionary:
	if _captured.is_empty():
		return {}
	return _captured.pop_back() as Dictionary


func _assert_payload(cmd: Dictionary, expected_command: String, required_keys: Array, label: String) -> void:
	_assert(str(cmd.get("command", "")) == expected_command,
		"%s emits command %s (got %s)" % [label, expected_command, str(cmd.get("command", ""))])
	var keys := (cmd.keys() as Array).duplicate()
	keys.erase("command")
	keys.erase("player_seq")
	var missing := required_keys.filter(func(k): return not keys.has(k))
	_assert(keys.size() == required_keys.size() and missing.is_empty(),
		"%s payload keys are exactly command + %s + player_seq (got %s)" % [label, str(required_keys), str(cmd.keys())])
	_assert(cmd.has("player_seq") and int(cmd.get("player_seq", 0)) > 0,
		"%s carries a positive player_seq" % label)
	_assert(not cmd.has("mochling_id"),
		"%s never injects a mochling_id (world-level command)" % label)


# ------------------------------------------------------------------- tests


func _test_instantiation(main: Node, terr, overlay, toolbar, btn_build) -> void:
	print("[RUN] Test 1: clean instantiation of BtnBuild / DeviceOverlay / DeviceToolbar")
	_assert(btn_build is Button and btn_build.toggle_mode,
		"BtnBuild is a toggle Button in TopBar/HBox next to BtnControlLab")
	var hbox = main.get_node_or_null("UIController/TopBar/HBox")
	_assert(hbox.get_index_of(btn_build) == hbox.get_index_of(
			main.get_node("UIController/TopBar/HBox/BtnControlLab")) + 1,
		"BtnBuild sits right after BtnControlLab")
	_assert(overlay is Node2D and int(overlay.z_index) == 1,
		"DeviceOverlay is a Node2D child of TerrariumView at z_index 1")
	_assert(int(main.get_node("TerrariumView/ShelfOverlay").z_index) == 2
			and int(main.get_node("UIController").z_index) == 4,
		"DeviceOverlay draws below ShelfOverlay (2) and UIController (4)")
	_assert(overlay.visible, "DeviceOverlay renders devices even while Build mode is closed")
	_assert(toolbar is Control and not toolbar.visible,
		"DeviceToolbar is hidden by default (ordinary play uncluttered)")
	_assert(not overlay.build_mode_active,
		"DeviceOverlay starts with build_mode_active == false")
	_assert(terr.get_viewport() != null, "scene tree alive after instantiation")


func _test_toggle(btn_build, main: Node, toolbar, overlay) -> void:
	print("[RUN] Test 2: Build (B) toggles cleanly via the BtnBuild button")
	_assert(not toolbar.visible and not overlay.build_mode_active,
		"build mode starts closed")
	btn_build.pressed.emit()
	await process_frame
	_assert(toolbar.visible, "BtnBuild press reveals the DeviceToolbar")
	_assert(overlay.build_mode_active, "BtnBuild press activates DeviceOverlay build mode")
	_assert(btn_build.button_pressed, "BtnBuild reflects the active build state")
	btn_build.pressed.emit()
	await process_frame
	_assert(not toolbar.visible, "second BtnBuild press closes build mode")
	_assert(not overlay.build_mode_active, "closing build mode deactivates the overlay")
	_assert(not btn_build.button_pressed, "BtnBuild reflects the closed build state")


func _test_hotkey(main: Node, toolbar) -> void:
	print("[RUN] Test 3: B hotkey toggles, blocked while typing in DialogueInput")
	var ui = main.get_node("UIController")
	var line = ui.get("line_dialogue")
	_assert(line != null, "DialogueInput is reachable through UIController")
	# Blocked while typing in DialogueInput.
	if not ui.get("bar_conversation").visible:
		ui._toggle_talk()
	await process_frame
	line.grab_focus()
	await process_frame
	ui._unhandled_input(_key(KEY_B))
	await process_frame
	_assert(not toolbar.visible, "B hotkey is blocked while typing in DialogueInput")
	line.release_focus()
	await process_frame
	# Works when the text field does not hold focus.
	ui._unhandled_input(_key(KEY_B))
	await process_frame
	_assert(toolbar.visible, "B hotkey opens build mode")
	ui._unhandled_input(_key(KEY_B))
	await process_frame
	_assert(not toolbar.visible, "B hotkey closes build mode")
	# Ctrl+B must never toggle build mode.
	ui._unhandled_input(_key(KEY_B, true))
	await process_frame
	_assert(not toolbar.visible, "Ctrl+B is ignored")
	ui._toggle_talk()


func _test_place_commands(main: Node, terr, overlay) -> void:
	print("[RUN] Test 4: place_plate / place_dispenser emit exact typed payloads")
	main._on_toggle_build()
	overlay.set_tool("place_plate")
	var screen: Vector2 = terr.sim_to_screen(Vector2(55.0, 12.2))
	overlay._unhandled_input(_click_at(screen))
	var cmd := _pop_captured()
	_assert_payload(cmd, "place_device", ["kind", "x", "y"], "place_plate")
	_assert(str(cmd.get("kind", "")) == "pressure_plate", "place_plate places a pressure_plate")
	_assert(absf(float(cmd.get("x", -1.0)) - 55.0) < 0.01
			and absf(float(cmd.get("y", -1.0)) - 12.2) < 0.01,
		"place_plate x/y match the clicked world position via screen_to_sim")

	overlay.set_tool("place_dispenser")
	screen = terr.sim_to_screen(Vector2(53.0, 12.2))
	overlay._unhandled_input(_click_at(screen))
	cmd = _pop_captured()
	_assert_payload(cmd, "place_device", ["kind", "x", "y"], "place_dispenser")
	_assert(str(cmd.get("kind", "")) == "berry_dispenser", "place_dispenser places a berry_dispenser")

	# Out-of-bounds clicks never emit a command.
	overlay.set_tool("place_plate")
	var before := _captured.size()
	var outside_screen: Vector2 = terr.sim_to_screen(Vector2(0.2, 13.9))
	_assert(not overlay._is_point_over_blocking_ui(outside_screen),
		"out-of-bounds probe lands in the free world area, not over UI")
	overlay._unhandled_input(_click_at(outside_screen))
	_assert(_captured.size() == before, "a click outside the habitat places nothing")
	_captured.clear()
	main._on_toggle_build()


func _test_wire_commands(main: Node, terr, overlay) -> void:
	print("[RUN] Test 5: wire tool connects and unwires with exact typed payloads")
	var state := _make_device_state(false, false)
	main._on_world_state_updated(state)
	await process_frame
	_captured.clear()
	main._on_toggle_build()
	overlay.set_tool("wire")
	var plate_screen: Vector2 = terr.sim_to_screen(PLATE_SIM)
	var dispenser_screen: Vector2 = terr.sim_to_screen(DISPENSER_SIM)
	overlay._unhandled_input(_click_at(plate_screen))
	_assert(_captured.is_empty(), "first wire click selects the plate and emits nothing")
	overlay._unhandled_input(_click_at(dispenser_screen))
	var cmd := _pop_captured()
	_assert_payload(cmd, "connect_devices", ["source_id", "target_id"], "wire connect")
	_assert(str(cmd.get("source_id", "")) == PLATE_ID
			and str(cmd.get("target_id", "")) == DISPENSER_ID,
		"connect_devices names the clicked plate and dispenser")

	# With the link present, clicking the same pair unwires it.
	state = _make_device_state(true, false)
	main._on_world_state_updated(state)
	await process_frame
	overlay.set_tool("wire")
	overlay._unhandled_input(_click_at(plate_screen))
	overlay._unhandled_input(_click_at(dispenser_screen))
	cmd = _pop_captured()
	_assert_payload(cmd, "disconnect_devices", ["source_id", "target_id"], "wire disconnect")
	_assert(str(cmd.get("source_id", "")) == PLATE_ID
			and str(cmd.get("target_id", "")) == DISPENSER_ID,
		"disconnect_devices addresses the wired pair by its endpoints")
	main._on_toggle_build()


func _test_move_test_remove_commands(main: Node, terr, overlay) -> void:
	print("[RUN] Test 6: move / test / remove emit exact typed payloads")
	var state := _make_device_state(true, false)
	main._on_world_state_updated(state)
	await process_frame
	_captured.clear()
	main._on_toggle_build()
	var plate_screen: Vector2 = terr.sim_to_screen(PLATE_SIM)
	var dispenser_screen: Vector2 = terr.sim_to_screen(DISPENSER_SIM)

	overlay.set_tool("move")
	overlay._unhandled_input(_click_at(plate_screen))
	_assert(_captured.is_empty(), "first move click picks the device up and emits nothing")
	var dest_screen: Vector2 = terr.sim_to_screen(Vector2(56.0, 11.5))
	overlay._unhandled_input(_click_at(dest_screen))
	var cmd := _pop_captured()
	_assert_payload(cmd, "move_device", ["device_id", "x", "y"], "move")
	_assert(str(cmd.get("device_id", "")) == PLATE_ID, "move_device names the picked device")
	_assert(absf(float(cmd.get("x", -1.0)) - 56.0) < 0.01
			and absf(float(cmd.get("y", -1.0)) - 11.5) < 0.01,
		"move_device x/y match the clicked destination")

	overlay.set_tool("test")
	overlay._unhandled_input(_click_at(dispenser_screen))
	cmd = _pop_captured()
	_assert_payload(cmd, "test_device", ["device_id"], "test")
	_assert(str(cmd.get("device_id", "")) == DISPENSER_ID, "test_device names the clicked device")

	overlay.set_tool("remove")
	overlay._unhandled_input(_click_at(dispenser_screen))
	cmd = _pop_captured()
	_assert_payload(cmd, "remove_device", ["device_id"], "remove")
	_assert(str(cmd.get("device_id", "")) == DISPENSER_ID, "remove_device names the clicked device")

	# Clicking a wire midpoint unlinks by link id.
	var midpoint = overlay._wire_midpoint_sim(state["devices"]["links"][0])
	_assert(midpoint is Vector2, "wire midpoint is computable in world space")
	overlay._unhandled_input(_click_at(terr.sim_to_screen(midpoint)))
	cmd = _pop_captured()
	_assert_payload(cmd, "disconnect_devices", ["link_id"], "remove wire")
	_assert(str(cmd.get("link_id", "")) == LINK_ID, "wire removal addresses the link id")
	main._on_toggle_build()


func _test_toolbar_commands(main: Node, toolbar) -> void:
	print("[RUN] Test 7: Load Example / Clear emit exact typed payloads")
	toolbar.get_node("VBox/HBox/BtnLoadExample").pressed.emit()
	var cmd := _pop_captured()
	_assert_payload(cmd, "load_device_preset", ["preset"], "Load Example")
	_assert(str(cmd.get("preset", "")) == "starter_contraption",
		"load_device_preset names the starter_contraption preset")
	toolbar.get_node("VBox/HBox/BtnClear").pressed.emit()
	cmd = _pop_captured()
	_assert_payload(cmd, "clear_devices", [], "Clear")
	# Tool selection round-trips through main.gd into the overlay.
	toolbar.get_node("VBox/HBox/BtnPlate").pressed.emit()
	var overlay = main.get_node("TerrariumView/DeviceOverlay")
	_assert(overlay.active_tool == "place_plate", "Plate button selects the overlay place tool")
	_assert(toolbar.get_selected_tool() == "place_plate", "toolbar tracks the selected tool")
	toolbar.get_node("VBox/HBox/BtnPlate").pressed.emit()
	_assert(overlay.active_tool == "", "pressing the active tool again deselects it")


func _test_cancel_and_zero_consumption(main: Node, terr, overlay) -> void:
	print("[RUN] Test 8: cancel selection + zero input consumption while closed")
	main._on_toggle_build()
	overlay.set_tool("wire")
	var plate_screen: Vector2 = terr.sim_to_screen(PLATE_SIM)
	overlay._unhandled_input(_click_at(plate_screen))
	# Escape cancels the pending wire selection and consumes the event.
	overlay._unhandled_input(_key(KEY_ESCAPE))
	_assert(overlay.last_input_consumed, "Escape consumes the event while a selection is pending")
	overlay.set_tool("move")
	overlay._unhandled_input(_click_at(plate_screen))
	overlay._unhandled_input(_right_click_at(Vector2(600.0, 400.0)))
	_assert(overlay.last_input_consumed, "right-click cancels a pending move selection")

	# Build mode closed: zero events consumed, ordinary play untouched.
	main._on_toggle_build()
	_assert(not overlay.build_mode_active, "build mode closed again")
	var before := _captured.size()
	overlay._unhandled_input(_click_at(plate_screen))
	_assert(not overlay.last_input_consumed,
		"build-closed overlay consumes ZERO input events")
	overlay._unhandled_input(_key(KEY_ESCAPE))
	_assert(not overlay.last_input_consumed, "build-closed overlay ignores Escape")
	_assert(_captured.size() == before, "build-closed overlay emits no commands")

	# While open, clicks over blocking UI panels pass through untouched.
	main._on_toggle_build()
	overlay.set_tool("place_plate")
	var blocking_positions := [
		Vector2(120.0, 12.0),  # TopBar
		main.get_node("DeviceToolbar").get_global_rect().get_center(),  # the toolbar itself
		terr.shelf_origin + Vector2(8.0, 8.0),  # supplies shelf
	]
	for pos in blocking_positions:
		overlay._unhandled_input(_click_at(pos))
		_assert(not overlay.last_input_consumed and _captured.size() == before,
			"click over blocking UI at %s passes through untouched" % str(pos))
	main._on_toggle_build()


func _test_events_and_anchoring(main: Node, terr, overlay) -> void:
	print("[RUN] Test 9: anchored rendering + recent event pulses")
	var state := _make_device_state(true, true)
	main._on_world_state_updated(state)
	await process_frame
	_assert(overlay.get_device_screen_center(PLATE_ID) == terr.sim_to_screen(PLATE_SIM),
		"plate renders anchored via sim_to_screen")
	_assert(overlay.get_device_screen_center(DISPENSER_ID) == terr.sim_to_screen(DISPENSER_SIM),
		"dispenser renders anchored via sim_to_screen")
	_assert(overlay._plate_pulse_age.has(PLATE_ID),
		"a recent plate_rising_edge lights the plate trigger ring")
	_assert(overlay._link_pulse_age.has(LINK_ID),
		"a recent plate edge pulses the connected wire gold")
	await process_frame
	main._on_toggle_build()
	overlay.set_tool("place_plate")
	# Device placement ghost follows the mouse in world coordinates.
	var motion := InputEventMouseMotion.new()
	motion.position = terr.sim_to_screen(Vector2(50.0, 12.2))
	overlay._unhandled_input(motion)
	_assert(absf(overlay._cursor_sim.x - 50.0) < 0.01
			and absf(overlay._cursor_sim.y - 12.2) < 0.01,
		"mouse motion tracks the world position under the cursor")
	main._on_toggle_build()


func _test_ack_honesty(toolbar) -> void:
	print("[RUN] Test 10: toolbar ACK honesty")
	var status_label: Label = toolbar.get_node("VBox/LblStatus")
	toolbar.receive_player_ack({
		"command": "place_device", "status": "error",
		"message": "The construction sandbox holds at most 32 devices",
	})
	_assert(status_label.text.find("at most 32 devices") >= 0,
		"backend errors surface verbatim in the status line")
	toolbar.receive_player_ack({"command": "place_device", "status": "ok"})
	_assert(status_label.text == "Device placed",
		"success text appears only after the ACK arrives")
	toolbar.receive_player_ack({"command": "say", "status": "ok"})
	_assert(status_label.text == "Device placed",
		"non-device ACKs never touch the build status line")
	toolbar.set_tool("wire")
	_assert(status_label.text == toolbar.TOOL_HINTS["wire"],
		"selecting a tool restores its one-line status hint")


func _test_layout(main: Node, terr, toolbar) -> void:
	print("[RUN] Test 11: toolbar never overlaps panels at 1280x800 and 960x640")
	for size_name in ["1280x800", "960x640"]:
		var parts: PackedStringArray = size_name.split("x")
		root.size = Vector2i(int(parts[0]), int(parts[1]))
		for _i in range(3):
			await process_frame
		main._on_toggle_build()
		await process_frame
		_assert(toolbar.visible, "toolbar visible for layout check at %s" % size_name)
		var toolbar_rect: Rect2 = toolbar.get_global_rect()
		_assert(toolbar_rect.has_area(), "toolbar occupies a real rect at %s" % size_name)
		var avoid: Array = [
			{"name": "TopBar", "rect": main.get_node("UIController/TopBar").get_global_rect()},
			{"name": "biome quick-jump strip", "rect": terr.get_biome_strip_rect()},
			{"name": "supplies shelf", "rect": Rect2(terr.shelf_origin, terr.shelf_size)},
			{"name": "CareCard", "rect": main._care_card.get_global_rect()},
			{"name": "FamilyUI", "rect": main._family_ui.get_global_rect()},
			{"name": "ConversationBar", "rect": main.get_node("UIController/ConversationBar").get_global_rect()},
			{"name": "BtnTalkToggle", "rect": main.get_node("UIController/BtnTalkToggle").get_global_rect()},
		]
		for entry in avoid:
			var rect: Rect2 = entry["rect"]
			if rect.has_area():
				_assert(not toolbar_rect.intersects(rect),
					"toolbar clear of the %s at %s" % [entry["name"], size_name])
		# The toolbar must sit below the TopBar and the biome strip.
		_assert(toolbar_rect.position.y > 28.0,
			"toolbar docks below the TopBar at %s" % size_name)
		main._on_toggle_build()
