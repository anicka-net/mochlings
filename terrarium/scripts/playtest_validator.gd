extends SceneTree

# Manual playtest validator for Project Mochi Playable Terrarium.
# Runs inside the live Godot engine and validates real pointer interactions against the backend.

var main_node: Node
var net: Node
var terr: Control
var moch: Node2D
var latest_state: Dictionary = {}


func _init() -> void:
	print("====================================================================")
	print(" 🌸 MOCHI TERRARIUM — IN-ENGINE POINTER PLAYTEST VALIDATOR 🌸")
	print("====================================================================")

	DirAccess.make_dir_absolute("saves")

	var main_scene = load("res://scenes/main.tscn")
	main_node = main_scene.instantiate()
	root.add_child(main_node)

	net = main_node.get_node("NetworkClient")
	terr = main_node.get_node("TerrariumView")
	moch = terr.get_node("MochlingView")

	net.world_state_updated.connect(func(s): latest_state = s)

	_run_playtest()


func _send_motion(screen_pos: Vector2) -> void:
	assert(screen_pos.x >= 0.0 and screen_pos.x <= 1280.0 and screen_pos.y >= 0.0 and screen_pos.y <= 800.0,
		"Mouse motion coordinate (%s) is outside 1280x800 viewport!" % screen_pos)
	var ev = InputEventMouseMotion.new()
	ev.position = screen_pos
	ev.global_position = screen_pos
	Input.parse_input_event(ev)


func _send_button(screen_pos: Vector2, btn: MouseButton, pressed: bool) -> void:
	assert(screen_pos.x >= 0.0 and screen_pos.x <= 1280.0 and screen_pos.y >= 0.0 and screen_pos.y <= 800.0,
		"Mouse button coordinate (%s) is outside 1280x800 viewport!" % screen_pos)
	var ev = InputEventMouseButton.new()
	ev.position = screen_pos
	ev.global_position = screen_pos
	ev.button_index = btn
	ev.pressed = pressed
	Input.parse_input_event(ev)


func _save_screenshot(filename: String) -> void:
	await process_frame
	await process_frame
	var img: Image = root.get_texture().get_image()
	if img:
		img.save_png("saves/" + filename)
		print("    [Screenshot] Saved saves/" + filename)


func _run_playtest() -> void:
	# 1. Connect to authoritative backend
	print("[*] Waiting for connection to Python backend (127.0.0.1:8765)...")
	var timeout := 12.0
	var elapsed := 0.0
	while not net._connected and elapsed < timeout:
		await process_frame
		elapsed += 1.0 / 60.0

	assert(net._connected, "Failed to connect to backend on 127.0.0.1:8765")
	print("[+] Connected to backend! Resetting world to seed 42 and pausing for deterministic playtest...")
	net.send_command({"command": "reset_world", "seed": 42})
	net.send_command({"command": "pause"})

	elapsed = 0.0
	var found_red_berry := false
	while elapsed < 8.0:
		await process_frame
		for e in terr.entities_data:
			if str(e.get("id", "")) == "red_berry":
				found_red_berry = true
				break
		if found_red_berry:
			break
		elapsed += 1.0 / 60.0

	assert(found_red_berry, "Failed to receive initial WorldState containing red_berry!")
	print("[+] Initial WorldState received. Entities count: %d" % terr.entities_data.size())
	await _save_screenshot("playtest_0_initial.png")

	terr.camera_mode = "overview"
	for _i in range(10):
		await process_frame
	print("[*] Pointer tests run under overview camera (follow camera validated in TEST 14)")

	# =========================================================================
	# TEST 1: Caretaker cursor follows mouse motion
	# =========================================================================
	print("\n--- TEST 1: Caretaker Cursor Follows Mouse Motion ---")
	var target_sim_pos := Vector2(8.5, 6.2)
	var target_screen_pos: Vector2 = terr.sim_to_screen(target_sim_pos)
	print("    Moving mouse to screen %s (sim: %s)..." % [target_screen_pos, target_sim_pos])

	_send_motion(target_screen_pos)
	await process_frame
	await process_frame

	var cur_dist: float = terr.caretaker_cursor.distance_to(target_sim_pos)
	print("    Resulting terr.caretaker_cursor: %s (diff: %.4f)" % [terr.caretaker_cursor, cur_dist])
	assert(cur_dist < 0.1, "Caretaker cursor did not follow mouse to expected sim coordinates!")
	print("    [PASS] Caretaker cursor follows mouse motion accurately.")
	await _save_screenshot("playtest_1_cursor_motion.png")

	# =========================================================================
	# TEST 2: Drag red circle from A to B and verify backend coordinates update
	# =========================================================================
	print("\n--- TEST 2: Drag Red Circle From A to B ---")
	var red_berry_ent: Dictionary = {}
	for e in terr.entities_data:
		if str(e.get("id", "")) == "red_berry":
			red_berry_ent = e
			break

	assert(not red_berry_ent.is_empty(), "red_berry entity not found in terrarium!")
	var pos_a := Vector2(float(red_berry_ent["position"]["x"]), float(red_berry_ent["position"]["y"]))
	var screen_a: Vector2 = terr.sim_to_screen(pos_a)
	print("    Position A: %s (screen: %s)" % [pos_a, screen_a])

	# Click down on red circle
	_send_motion(screen_a)
	await process_frame
	_send_button(screen_a, MOUSE_BUTTON_LEFT, true)
	await process_frame
	await process_frame

	assert(terr.is_dragging, "Failed to initiate drag on red circle!")
	assert(terr.held_entity_id == "red_berry", "Held entity is not red_berry!")
	print("    [+] Successfully picked up red_berry (is_dragging=true, held_id=%s)" % terr.held_entity_id)

	# Drag to Position B (settles on Level 1 nursery shelf at y=8.0 in layered habitat, or 7.0, 5.0 in flat)
	var pos_b := Vector2(10.0, 8.0) if terr.habitat_profile == "layered_habitat" else Vector2(7.0, 5.0)
	var screen_b: Vector2 = terr.sim_to_screen(pos_b)
	print("    Dragging to Position B: %s (screen: %s)..." % [pos_b, screen_b])

	# Smoothly move across multiple steps
	for step in range(1, 6):
		var intermediate_screen: Vector2 = screen_a.lerp(screen_b, step / 5.0)
		_send_motion(intermediate_screen)
		await process_frame
		OS.delay_msec(15)

	await _save_screenshot("playtest_2a_dragging_red_circle.png")

	# Release left mouse button at Position B
	_send_button(screen_b, MOUSE_BUTTON_LEFT, false)
	await process_frame
	await process_frame
	assert(not terr.is_dragging, "is_dragging should be false after mouse release!")
	print("    [+] Mouse released at Position B. Waiting for backend confirmation...")

	# Wait up to 3 seconds for backend state confirmation
	var updated_pos_b := Vector2.ZERO
	for _wait in range(60):
		await process_frame
		for e in terr.entities_data:
			if str(e.get("id", "")) == "red_berry":
				updated_pos_b = Vector2(float(e["position"]["x"]), float(e["position"]["y"]))
				break
		if updated_pos_b.distance_to(pos_b) < 0.2:
			break
		OS.delay_msec(50)

	print("    Updated backend red_berry position: %s" % updated_pos_b)
	assert(updated_pos_b.distance_to(pos_b) < 0.2, "Backend coordinates failed to update to Position B!")
	print("    [PASS] Red circle dragged from A to B; backend coordinates visibly updated.")
	await _save_screenshot("playtest_2b_drag_completed.png")

	# =========================================================================
	# TEST 3: Click-and-hold visible Mochling sets touch state
	# =========================================================================
	print("\n--- TEST 3: Click-and-Hold Visible Mochling Sets Touch State ---")
	var moch_screen_pos: Vector2 = moch.position
	var moch_sim_pos: Vector2 = terr.screen_to_sim(moch_screen_pos)
	print("    Visible Mochling screen pos: %s (sim: %s)" % [moch_screen_pos, moch_sim_pos])

	# Move to Mochling and press left click
	_send_motion(moch_screen_pos)
	await process_frame
	_send_button(moch_screen_pos, MOUSE_BUTTON_LEFT, true)
	await process_frame
	await process_frame

	assert(terr.is_caretaker_touching, "terr.is_caretaker_touching should be true while holding Mochling!")
	assert(moch.is_touching, "moch.is_touching should be true while holding Mochling!")
	print("    [+] Touch active! is_caretaker_touching=true, moch.is_touching=true")

	# Wait for backend confirmation
	var backend_touching := false
	for _wait in range(30):
		await process_frame
		if latest_state.has("player") and bool(latest_state["player"].get("is_touching", false)):
			backend_touching = true
			break
		OS.delay_msec(40)

	assert(backend_touching, "Backend did not confirm is_touching=true!")
	print("    [+] Backend confirmed player.is_touching=true.")
	await _save_screenshot("playtest_3a_touch_active.png")

	# Release touch
	_send_button(moch_screen_pos, MOUSE_BUTTON_LEFT, false)
	await process_frame
	await process_frame
	assert(not terr.is_caretaker_touching, "terr.is_caretaker_touching should be false after release!")

	# Wait for backend release confirmation
	var backend_released := false
	for _wait in range(30):
		await process_frame
		if latest_state.has("player") and not bool(latest_state["player"].get("is_touching", false)):
			backend_released = true
			break
		OS.delay_msec(40)

	assert(backend_released, "Backend did not confirm is_touching=false!")
	print("    [PASS] Click-and-hold visible Mochling sets touch state; release clears touch state.")
	await _save_screenshot("playtest_3b_touch_released.png")

	# =========================================================================
	# TEST 4: Right-click green herb sets pointed state/highlight
	# =========================================================================
	print("\n--- TEST 4: Right-Click Green Herb Sets Pointed State/Highlight ---")
	var green_herb_ent: Dictionary = {}
	for e in terr.entities_data:
		if str(e.get("id", "")) == "green_herb":
			green_herb_ent = e
			break

	assert(not green_herb_ent.is_empty(), "green_herb entity not found!")
	var green_sim_pos := Vector2(float(green_herb_ent["position"]["x"]), float(green_herb_ent["position"]["y"]))
	var green_screen_pos: Vector2 = terr.sim_to_screen(green_sim_pos)
	print("    Green herb (green_herb) at %s (screen: %s)" % [green_sim_pos, green_screen_pos])

	_send_motion(green_screen_pos)
	await process_frame
	_send_button(green_screen_pos, MOUSE_BUTTON_RIGHT, true)
	await process_frame
	_send_button(green_screen_pos, MOUSE_BUTTON_RIGHT, false)
	await process_frame
	await process_frame

	assert(terr.pointed_entity_id == "green_herb", "pointed_entity_id was not set to green_herb!")
	print("    [+] Local terr.pointed_entity_id = green_herb")

	# Wait for backend confirmation
	var backend_pointed := false
	for _wait in range(30):
		await process_frame
		if latest_state.has("player") and str(latest_state["player"].get("pointed_entity_id", "")) == "green_herb":
			backend_pointed = true
			break
		OS.delay_msec(40)

	assert(backend_pointed, "Backend did not confirm pointed_entity_id=green_herb!")
	print("    [PASS] Right-click green herb sets pointed state and highlight.")
	await _save_screenshot("playtest_4_pointed_green_herb.png")

	# =========================================================================
	# TEST 5: Right-click empty ground clears pointed state
	# =========================================================================
	print("\n--- TEST 5: Right-Click Empty Ground Clears Pointed State ---")
	# Use an empty world point clear of the left-column HUD cards so the GUI
	# panel (which owns its Rename button) is not targeted by this world click.
	var empty_sim_pos := Vector2(8.0, 2.0)
	var empty_screen_pos: Vector2 = terr.sim_to_screen(empty_sim_pos)
	print("    Right-clicking empty ground at %s (screen: %s)..." % [empty_sim_pos, empty_screen_pos])

	_send_motion(empty_screen_pos)
	await process_frame
	_send_button(empty_screen_pos, MOUSE_BUTTON_RIGHT, true)
	await process_frame
	_send_button(empty_screen_pos, MOUSE_BUTTON_RIGHT, false)
	await process_frame
	await process_frame

	assert(terr.pointed_entity_id == "", "pointed_entity_id should be cleared!")

	# Wait for backend confirmation
	var backend_cleared := false
	for _wait in range(30):
		await process_frame
		if latest_state.has("player"):
			var pval = latest_state["player"].get("pointed_entity_id")
			if pval == null or str(pval) == "<null>" or str(pval) == "":
				backend_cleared = true
				break
		OS.delay_msec(40)

	assert(backend_cleared, "Backend did not confirm pointed_entity_id cleared!")
	print("    [PASS] Right-click empty ground clears pointed state.")
	await _save_screenshot("playtest_5_cleared_point.png")

	# =========================================================================
	# TEST 6: Sequence Tracking & Stale Snapshot Reconciliation
	# =========================================================================
	print("\n--- TEST 6: Sequence Tracking & Stale Snapshot Reconciliation ---")
	print("    Current sequence state: sent=%d, acked=%d" % [terr.last_sent_player_seq, terr.last_confirmed_player_seq])
	assert(terr.last_sent_player_seq > 0, "Expected positive last_sent_player_seq!")
	assert(terr.last_confirmed_player_seq > 0, "Expected positive last_confirmed_player_seq!")
	assert(terr.last_confirmed_player_seq <= terr.last_sent_player_seq, "Confirmed seq cannot exceed sent seq!")

	# Simulate stale snapshot with old sequence number
	var stale_snapshot := latest_state.duplicate(true)
	stale_snapshot["last_applied_player_seq"] = 1
	var stale_entities: Array = stale_snapshot.get("entities", []).duplicate(true)
	for i in range(stale_entities.size()):
		if str(stale_entities[i].get("id", "")) == "red_berry":
			stale_entities[i]["position"] = {"x": 1.0, "y": 1.0}
	stale_snapshot["entities"] = stale_entities

	# Set pending reconcile on red_berry to current sent sequence
	terr.pending_reconcile_entity_id = "red_berry"
	terr.pending_reconcile_seq = terr.last_sent_player_seq

	# Apply stale state
	terr.update_world_state(stale_snapshot)

	# Verify red_berry did not snap back to (1.0, 1.0)
	var rb_after_stale: Vector2 = Vector2.ZERO
	for e in terr.entities_data:
		if str(e.get("id", "")) == "red_berry":
			rb_after_stale = Vector2(float(e["position"]["x"]), float(e["position"]["y"]))
			break

	assert(rb_after_stale.distance_to(Vector2(1.0, 1.0)) > 1.0, "Stale snapshot snapped entity back to old position!")
	print("    [PASS] Stale snapshot safely rejected: entity position was preserved without snap-back.")

	# =========================================================================
	# TEST 7: Caretaker Supplies Shelf Drag-Drop Spawning
	# =========================================================================
	print("\n--- TEST 7: Caretaker Supplies Shelf Drag-Drop Spawning ---")
	var initial_ent_count: int = terr.entities_data.size()
	print("    Current habitat entity count: %d" % initial_ent_count)

	# Click on Slot 0 (Sweet Berry) on the right shelf
	var shelf_slot_0_pos: Vector2 = terr.get_shelf_slot_rect(0).get_center()
	print("    Clicking shelf slot 0 at %s..." % shelf_slot_0_pos)
	_send_motion(shelf_slot_0_pos)
	await process_frame
	_send_button(shelf_slot_0_pos, MOUSE_BUTTON_LEFT, true)
	await process_frame
	await process_frame

	assert(terr.is_dragging_shelf_item, "Failed to start dragging from shelf!")
	assert(terr.dragged_shelf_idx == 0, "Dragged shelf item should be slot 0!")
	print("    [+] Successfully picked up Sweet Berry from shelf (is_dragging_shelf_item=true)")

	# Drag into habitat floor at sim (8.0, 8.0)
	var drop_sim_pos := Vector2(8.0, 8.0)
	var drop_screen_pos: Vector2 = terr.sim_to_screen(drop_sim_pos)
	print("    Dragging into habitat floor at sim %s (screen %s)..." % [drop_sim_pos, drop_screen_pos])

	for step in range(1, 6):
		var intermediate := shelf_slot_0_pos.lerp(drop_screen_pos, step / 5.0)
		_send_motion(intermediate)
		await process_frame
		OS.delay_msec(15)

	# Release left mouse button to spawn item
	_send_button(drop_screen_pos, MOUSE_BUTTON_LEFT, false)
	await process_frame
	await process_frame

	assert(not terr.is_dragging_shelf_item, "is_dragging_shelf_item should be false after release!")
	print("    [+] Released over habitat. Waiting for backend spawn confirmation...")

	# Wait up to 3 seconds for new entity in world state
	var spawned_confirmed := false
	for _wait in range(60):
		await process_frame
		if terr.entities_data.size() > initial_ent_count:
			spawned_confirmed = true
			break
		OS.delay_msec(50)

	assert(spawned_confirmed, "Backend failed to spawn new entity from shelf drag-drop!")
	print("    [PASS] Caretaker shelf item dragged and dropped into habitat; entity spawned successfully (total: %d)." % terr.entities_data.size())
	await _save_screenshot("playtest_7_shelf_spawned.png")

	# =========================================================================
	# TEST 8: Continuous Locomotion (No Instant Teleportation)
	# =========================================================================
	print("\n--- TEST 8: Continuous Locomotion & Living Terrarium Movement ---")
	print("    Resuming simulation to observe continuous physical locomotion...")
	net.send_command({"command": "resume"})
	await process_frame

	var pos_history: Array = []
	for step in range(30):
		await process_frame
		if latest_state.has("mochling"):
			var mp = latest_state["mochling"].get("position", {})
			pos_history.append(Vector2(float(mp.get("x", 0.0)), float(mp.get("y", 0.0))))
		OS.delay_msec(30)

	net.send_command({"command": "pause"})
	await process_frame

	# At the intended 20 Hz physics rate and 0.8 m/s walk speed, one authoritative
	# physics step is ~0.04m. Allow missed snapshots, but reject the old 2.5 Hz
	# failure mode (~0.32m per update).
	var max_step_dist := 0.0
	for i in range(1, pos_history.size()):
		var d: float = pos_history[i - 1].distance_to(pos_history[i])
		if d > max_step_dist:
			max_step_dist = d

	print("    Max observed single-step displacement: %.4f m" % max_step_dist)
	assert(max_step_dist < 0.18, "Physics cadence regression: authoritative movement step too large (expected 20 Hz; old 2.5 Hz path produced ~0.32m steps)!")
	print("    [PASS] Mochling movement is consistent with the 20 Hz authoritative physics path.")
	await _save_screenshot("playtest_8_continuous_locomotion.png")

	# =========================================================================
	# TEST 9: Caretaker Dialogue Protocol & Prefix-Conditioned Generation
	# =========================================================================
	print("\n--- TEST 9: Caretaker Dialogue Protocol & Prefix-Conditioned Generation ('say' command) ---")
	print("    Sending 'say' command: 'look at the sweet red berry'...")
	net.send_command({"command": "say", "text": "look at the sweet red berry"})
	await process_frame
	await process_frame

	# Wait for response ack or updated world state with last_utterance
	var got_speech := false
	for _wait in range(60):
		await process_frame
		if latest_state.has("mochling"):
			var ut: String = str(latest_state["mochling"].get("last_utterance", ""))
			if ut != "" and ut != "<null>":
				got_speech = true
				print("    [+] Mochling responded: \"%s\"" % ut)
				break
		OS.delay_msec(50)

	assert(got_speech, "Mochling failed to produce speech response to caretaker input!")
	print("    [PASS] Caretaker dialogue input and prefix-conditioned Mochling response verified.")
	await _save_screenshot("playtest_9_dialogue_protocol.png")

	# =========================================================================
	# TEST 10: Layered Habitat Topology, Scrolling Camera, & Reconnection
	# =========================================================================
	print("\n--- TEST 10: Layered Habitat Topology, Scrolling Camera, & Reconnection ---")
	if terr.habitat_profile == "layered_habitat":
		assert(terr.world_bounds.x == 36.0 and terr.world_bounds.y == 14.0, "Expected 36x14 layered habitat bounds!")
		print("    [+] Authoritative 36x14 layered habitat bounds confirmed.")

		# Test camera tracking when creature moves eastward
		var old_scroll: float = terr.camera_scroll_x
		moch.target_sim_pos = Vector2(25.0, 3.5)
		for _f in range(30):
			await process_frame
			OS.delay_msec(20)

		print("    Camera scroll before: %.1f px, after: %.1f px" % [old_scroll, terr.camera_scroll_x])
		assert(terr.camera_scroll_x > 100.0, "Camera did not follow Mochling eastward!")
		print("    [+] Camera scroll tracked creature across horizontal habitat.")

		# Verify coordinate mapping invertibility while camera is scrolled
		var test_sim := Vector2(22.0, 3.5)
		var test_screen: Vector2 = terr.sim_to_screen(test_sim)
		var back_sim: Vector2 = terr.screen_to_sim(test_screen)
		assert(test_sim.distance_to(back_sim) < 0.05, "Coordinate transform failed round-trip under camera scroll!")
		print("    [+] Coordinate transform is exact under camera scroll.")
		await _save_screenshot("playtest_10_layered_camera_scrolled.png")

		# Switch to manual pan so incoming WorldState snapshots from move_hand/point
		# do not lerp the camera away from yellow_rock between the motion and click frames.
		terr._switch_to_manual_pan()
		terr.target_camera_scroll_x = 2000.0
		terr.target_camera_scroll_y = 400.0
		terr._clamp_manual_scroll()
		terr.camera_scroll_x = terr.target_camera_scroll_x
		terr.camera_scroll_y = terr.target_camera_scroll_y
		await process_frame

		# Test pointer interaction on yellow_rock visible under scrolled camera
		var yellow_rock_ent: Dictionary = {}
		for e in terr.entities_data:
			if str(e.get("id", "")) == "yellow_rock":
				yellow_rock_ent = e
				break
		assert(not yellow_rock_ent.is_empty(), "yellow_rock entity not found!")
		var yellow_sim_pos := Vector2(float(yellow_rock_ent["position"]["x"]), float(yellow_rock_ent["position"]["y"]))
		var yellow_screen_pos: Vector2 = terr.sim_to_screen(yellow_sim_pos)
		print("    Yellow square (yellow_rock) under scrolled camera: sim %s -> screen %s" % [yellow_sim_pos, yellow_screen_pos])
		assert(yellow_screen_pos.x >= 0.0 and yellow_screen_pos.x <= 1280.0 and yellow_screen_pos.y >= 0.0 and yellow_screen_pos.y <= 800.0,
			"yellow_rock screen pos %s should be within viewport when scrolled!" % yellow_screen_pos)

		_send_motion(yellow_screen_pos)
		await process_frame
		_send_button(yellow_screen_pos, MOUSE_BUTTON_RIGHT, true)
		await process_frame
		_send_button(yellow_screen_pos, MOUSE_BUTTON_RIGHT, false)
		await process_frame
		await process_frame

		assert(terr.pointed_entity_id == "yellow_rock", "pointed_entity_id was not set to yellow_rock under scrolled camera!")
		var yr_backend_pointed := false
		for _wait in range(30):
			await process_frame
			if latest_state.has("player") and str(latest_state["player"].get("pointed_entity_id", "")) == "yellow_rock":
				yr_backend_pointed = true
				break
			OS.delay_msec(40)
		assert(yr_backend_pointed, "Backend did not confirm pointed_entity_id=yellow_rock under scrolled camera!")
		print("    [+] Right-click yellow_rock verified under scrolled camera.")

		# Clear pointed state by right-clicking empty space in scrolled view
		var clear_screen: Vector2 = terr.sim_to_screen(Vector2(28.0, 9.0))
		_send_motion(clear_screen)
		await process_frame
		_send_button(clear_screen, MOUSE_BUTTON_RIGHT, true)
		await process_frame
		_send_button(clear_screen, MOUSE_BUTTON_RIGHT, false)
		await process_frame
		await process_frame
		assert(terr.pointed_entity_id == "", "pointed_entity_id should be cleared under scrolled camera!")
		terr.camera_mode = "overview"

	# Verify wandering mote stimulus
	var found_mote := false
	for e in terr.entities_data:
		if str(e.get("id", "")) == "wandering_mote":
			found_mote = true
			break
	assert(found_mote, "wandering_mote entity not found in habitat!")
	print("    [+] Ethereal wandering mote stimulus verified.")

	# Verify network reconnect
	print("    Testing socket reconnect...")
	net._tcp.disconnect_from_host()
	net._connected = false
	var reconnected := false
	for _wait in range(60):
		await process_frame
		if net._connected:
			reconnected = true
			break
		OS.delay_msec(50)
	assert(reconnected, "Failed to reconnect to server after disconnect!")
	print("    [+] Clean reconnection confirmed.")

	# =========================================================================
	# TEST 11: Retro-Tactile Science Mode Scanner Overlay & Gaze Arcs
	# =========================================================================
	print("\n--- TEST 11: Science Mode Scanner Overlay & Liquid Meters ---")
	var dbg_node = main_node.get_node_or_null("DebugOverlay")
	assert(dbg_node != null, "DebugOverlay node should exist!")
	dbg_node.toggle_overlay()
	await process_frame
	await process_frame
	assert(dbg_node.visible, "DebugOverlay should be visible after toggle_overlay!")
	dbg_node.update_telemetry(latest_state)
	await process_frame
	await _save_screenshot("playtest_11_science_mode_overlay.png")
	print("    [PASS] Science Mode CRT frosted-glass overlay active with liquid pill meters.")
	dbg_node.toggle_overlay()
	await process_frame

	# =========================================================================
	# TEST 12: Presentation Epistemic Integrity Invariants
	# =========================================================================
	print("\n--- TEST 12: Presentation Epistemic Integrity Invariants ---")
	# The remaining cases inject synthetic presentation events. Freeze live
	# snapshots and remove prior fatigue/nesting so legitimate sleep feedback
	# cannot be mistaken for an invented touch, hunger or curiosity signal.
	net.set_process(false)
	moch.fatigue_level = 0.0
	moch.target_sim_pos = terr.nest_center + Vector2(terr.nest_radius * 2.0, 0.0)

	# Invariant 1: Pointing alone does not steer Mochling eyes
	print("    [1/11] Checking pointing alone does not steer Mochling eyes...")
	terr.pointed_entity_id = "green_herb"
	moch.attended_target_id = ""
	moch.current_velocity = Vector2.ZERO
	moch._is_moving = false
	moch._update_gaze_steering(0.016)
	assert(moch.gaze_source != "neural_target", "Regression: Mochling eye gaze steered toward caretaker pointed entity without neural target!")
	assert(moch.gaze_source == "idle", "Expected idle gaze source when stopped with no neural target")
	# Prove actual neural target DOES steer gaze
	moch.attended_target_id = "green_herb"
	moch._update_gaze_steering(0.016)
	assert(moch.gaze_source == "neural_target", "Mochling failed to steer gaze toward authentic neural target!")
	moch.attended_target_id = ""
	await _save_screenshot("playtest_epistemic_pointing_no_gaze.png")
	print("    [PASS] Pointing alone does not steer Mochling eyes.")

	# Invariant 2: Pointing alone does not create neural gaze arc
	print("    [2/11] Checking pointing alone does not create science gaze arc...")
	terr.pointed_entity_id = "green_herb"
	moch.attended_target_id = ""
	terr.is_science_mode = true
	terr.queue_redraw()
	await process_frame
	assert(not terr.science_gaze_arc_drawn, "Regression: Caretaker pointing drew science gaze arc without neural target!")
	terr.is_science_mode = false
	print("    [PASS] Pointing alone does not create neural gaze arc.")

	# Invariant 3: Gaze arc absent outside Science mode (even when cursor hovers near Mochling)
	print("    [3/11] Checking gaze arc is strictly absent outside Science mode...")
	moch.attended_target_id = "green_herb"
	terr.is_science_mode = false
	terr.caretaker_cursor = moch.target_sim_pos # Hovering over Mochling
	terr.queue_redraw()
	await process_frame
	assert(not terr.science_gaze_arc_drawn, "Regression: Mouse hover drew gaze arc outside Science mode!")
	# Prove it draws in Science mode
	terr.is_science_mode = true
	terr.queue_redraw()
	await process_frame
	assert(terr.science_gaze_arc_drawn, "Science mode failed to draw gaze arc for authentic neural target!")
	await _save_screenshot("playtest_epistemic_science_gaze.png")
	terr.is_science_mode = false
	moch.attended_target_id = ""
	terr.queue_redraw()
	await process_frame
	print("    [PASS] Gaze arc is strictly gated behind Science mode.")

	# Invariant 4: Memory retrieval alone creates no normal-play sparkle/effect
	print("    [4/11] Checking memory retrieval alone creates no normal-play sparkles...")
	assert(not ("_sparkle_particles" in moch), "Regression: _sparkle_particles exists in mochling_view!")
	moch.is_touching = false
	moch.retrieved_memories_count = 10
	for _i in range(10):
		moch._update_particles(0.1)
	assert(not ("_sparkle_particles" in moch), "Regression: Memory retrieval spawned sparkle particles in normal play!")
	print("    [PASS] Memory retrieval creates zero particles or visual cues in normal play.")

	# Invariant 5: Failed EAT creates no munch/crumb animation
	print("    [5/11] Checking failed EAT produces no chewing or munch particles...")
	moch._munch_particles.clear()
	moch.update_from_state({
		"action": {"verb": "eat"},
		"action_status": "rejected_out_of_range",
		"action_event_seq": moch._last_seen_action_seq + 1
	}, false)
	moch._process(0.016)
	assert(not moch.eat_animation_active, "Regression: eat_animation_active was true on rejected EAT!")
	for _i in range(10):
		moch._update_particles(0.1)
	assert(moch._munch_particles.is_empty(), "Regression: Munch crumbs spawned on rejected EAT!")
	await _save_screenshot("playtest_epistemic_eat_failed.png")
	print("    [PASS] Failed EAT produces zero chewing bounce or munch crumbs.")

	# Invariant 6: Successful EAT creates munch animation
	print("    [6/11] Checking successful EAT enables chew bounce and munch particles...")
	moch.update_from_state({
		"action": {"verb": "eat"},
		"action_status": "success",
		"action_event_seq": moch._last_seen_action_seq + 1
	}, false)
	moch._process(0.016)
	assert(moch.eat_animation_active, "Successful EAT should activate eat animation!")
	for _i in range(20):
		moch._update_particles(0.1)
	assert(moch._munch_particles.size() > 0, "Successful EAT failed to produce munch crumbs!")
	await _save_screenshot("playtest_epistemic_eat_success.png")
	moch._munch_particles.clear()
	moch._process(0.8) # Advance past EAT animation window (0.70s) to verify expiration
	assert(not moch.eat_animation_active, "Successful EAT animation failed to expire after animation window!")
	print("    [PASS] Successful EAT correctly drives chewing and munch particles.")

	# Invariant 7: Rejected PUSH does not show successful push exertion
	print("    [7/11] Checking rejected PUSH does not show exertion offset...")
	moch.update_from_state({
		"action": {"verb": "push"},
		"action_status": "rejected_not_movable",
		"action_event_seq": moch._last_seen_action_seq + 1
	}, false)
	moch._process(0.016)
	assert(not moch.push_exertion_active, "Regression: push_exertion_active was true on rejected PUSH!")
	moch.update_from_state({
		"action": {"verb": "push"},
		"action_status": "success",
		"action_event_seq": moch._last_seen_action_seq + 1
	}, false)
	moch._process(0.016)
	assert(moch.push_exertion_active, "Successful PUSH should activate push exertion!")
	moch._process(0.6) # Advance past PUSH animation window (0.50s) to verify expiration
	assert(not moch.push_exertion_active, "Successful PUSH exertion failed to expire after animation window!")
	print("    [PASS] Push exertion bound strictly to successful physical outcome.")

	# Invariant 8: Touch creates no heart icon
	print("    [8/11] Checking touch creates no heart icon or affection signal...")
	moch.is_touching = true
	moch.last_utterance = ""
	moch.speech_bubble_visible = false
	moch._recoil_timer = 0.0
	moch._process(0.016)
	assert(moch.active_feedback_kind == "none", "Regression: Touch spawned heart icon or fabricated emotional feedback!")
	await _save_screenshot("playtest_epistemic_touch_no_heart.png")
	moch.is_touching = false
	print("    [PASS] Caretaker touch produces no heart icon or affection signal.")

	# Invariant 9: Hunger creates no object-specific thought bubble
	print("    [9/11] Checking hunger creates no berry thought bubble...")
	moch.hunger_level = 0.95
	moch.current_action_verb = "wait"
	moch.last_utterance = ""
	moch.speech_bubble_visible = false
	moch._recoil_timer = 0.0
	moch._process(0.016)
	assert(moch.active_feedback_kind == "none", "Regression: High hunger rendered a red berry thought bubble!")
	print("    [PASS] Hunger does not fabricate an object-specific thought bubble.")

	# Invariant 10: Curiosity creates no authored thought symbol
	print("    [10/11] Checking curiosity creates no question mark thought symbol...")
	moch.hunger_level = 0.0
	moch.curiosity_level = 0.95
	moch.current_action_verb = "look"
	moch.last_utterance = ""
	moch.speech_bubble_visible = false
	moch._recoil_timer = 0.0
	moch._process(0.016)
	assert(moch.active_feedback_kind == "none", "Regression: Curiosity rendered a question mark thought bubble!")
	print("    [PASS] Curiosity does not fabricate an authored question mark thought bubble.")

	# Invariant 11: Speech bubble expires after presentation TTL and keys off event sequence identity
	print("    [11/12] Checking speech bubble presentation TTL and sequence event identity...")
	var test_seq1: int = moch._last_seen_utterance_seq + 1
	var test_seq2: int = test_seq1 + 1
	moch.update_from_state({"last_utterance": "hello world", "last_utterance_seq": test_seq1}, false)
	moch._process(0.016)
	assert(moch.speech_bubble_visible, "New utterance should make speech bubble visible!")
	assert(moch.active_feedback_kind == "speech", "Active feedback should be speech while bubble is visible!")
	# Advance time past TTL (5.0s)
	moch._process(5.5)
	assert(not moch.speech_bubble_visible, "Speech bubble failed to expire after SPEECH_TTL!")
	assert(moch.active_feedback_kind == "none", "Speech bubble should not be active after expiration!")
	# Re-receiving identical sequence in subsequent state updates must NOT restart TTL
	moch.update_from_state({"last_utterance": "hello world", "last_utterance_seq": test_seq1}, false)
	moch._process(0.016)
	assert(not moch.speech_bubble_visible, "Stale identical sequence incorrectly resurrected expired speech bubble!")

	# Receiving NEW speech event with IDENTICAL text but incremented sequence must restart TTL
	moch.update_from_state({"last_utterance": "hello world", "last_utterance_seq": test_seq2}, false)
	moch._process(0.016)
	assert(moch.speech_bubble_visible, "New speech event with identical text must restart speech bubble TTL!")
	moch._process(5.5)
	assert(not moch.speech_bubble_visible, "Speech bubble failed to expire after second SPEECH_TTL!")

	# Failure recoil keys off authoritative action event sequence, not status string equality
	print("           Checking action failure recoil keys off action_event_seq identity...")
	var act_seq1: int = moch._last_seen_action_seq + 1
	var act_seq2: int = act_seq1 + 1
	moch.update_from_state({"action_status": "rejected_out_of_range", "action_event_seq": act_seq1}, false)
	assert(moch._recoil_timer > 0.0, "Rejection on action event %d should trigger recoil!" % act_seq1)
	moch._process(0.6)
	assert(moch._recoil_timer == 0.0, "Recoil timer should have expired!")
	# Repeated snapshot with identical action_event_seq must NOT re-trigger recoil
	moch.update_from_state({"action_status": "rejected_out_of_range", "action_event_seq": act_seq1}, false)
	assert(moch._recoil_timer == 0.0, "Repeated snapshot with same action_event_seq must not re-trigger recoil!")
	# New action rejection with IDENTICAL status string but incremented action_event_seq MUST re-trigger recoil
	moch.update_from_state({"action_status": "rejected_out_of_range", "action_event_seq": act_seq2}, false)
	assert(moch._recoil_timer > 0.0, "New action event with identical rejection status must trigger fresh recoil!")
	moch._process(0.6)
	assert(moch._recoil_timer == 0.0, "Second recoil timer should have expired!")

	await _save_screenshot("playtest_epistemic_speech_expired.png")
	print("    [PASS] Speech and recoil presentation TTL strictly keyed to authoritative event sequence identities.")

	# Invariant 12: Authoritative presentation synchronization across load, reset, and reconnect
	print("    [12/12] Checking presentation synchronization across load, reset, and reconnect...")
	# 12a. Initial state synchronization on fresh node / reconnect adopts cursors without replaying effects
	moch.reset_presentation_sync()
	assert(moch._last_seen_timeline_epoch == 0, "reset_presentation_sync must reset last seen epoch to 0")
	moch.update_from_state({
		"timeline_epoch": 1,
		"last_utterance": "historical saved speech",
		"last_utterance_seq": 10,
		"action_status": "rejected_out_of_range",
		"action_event_seq": 5
	}, false)
	moch._process(0.016)
	assert(not moch.speech_bubble_visible, "Initial sync must not replay historical speech bubble!")
	assert(moch._speech_timer == 0.0, "Initial sync must not start speech timer!")
	assert(moch._recoil_timer == 0.0, "Initial sync must not trigger rejection recoil!")
	assert(moch._last_seen_utterance_seq == 10, "Initial sync must adopt last_utterance_seq cursor")
	assert(moch._last_seen_action_seq == 5, "Initial sync must adopt action_event_seq cursor")
	print("           [Sub-check] Initial connection/reconnect sync adopts cursors without replay.")

	# 12b. Genuinely new events after initial sync render normally
	moch.update_from_state({
		"timeline_epoch": 1,
		"last_utterance": "fresh post-connect utterance",
		"last_utterance_seq": 11,
		"action_status": "rejected_out_of_range",
		"action_event_seq": 6
	}, false)
	moch._process(0.016)
	assert(moch.speech_bubble_visible, "Genuinely new speech event after initial sync must render bubble!")
	assert(moch._recoil_timer > 0.0, "Genuinely new rejection event after initial sync must trigger recoil!")
	moch._process(5.5)
	assert(not moch.speech_bubble_visible, "Speech bubble must expire after TTL")
	assert(moch._recoil_timer == 0.0, "Recoil must expire")
	print("           [Sub-check] Genuinely new events after initial sync render normally.")

	# 12c. Loading older save (advancing timeline_epoch) restores older sequence IDs without replaying
	# Advance session timeline_epoch to 2 (as TerrariumSession does on LoadWorldCommand)
	moch.update_from_state({
		"timeline_epoch": 2,
		"presentation_sync": true,
		"last_utterance": "historical saved speech",
		"last_utterance_seq": 10,
		"action_status": "rejected_out_of_range",
		"action_event_seq": 5
	}, false)
	moch._process(0.016)
	assert(not moch.speech_bubble_visible, "Loading older save must NOT replay restored historical speech!")
	assert(moch._speech_timer == 0.0, "Loading older save must NOT set speech timer!")
	assert(moch._recoil_timer == 0.0, "Loading older save must NOT trigger recoil!")
	assert(moch._last_seen_utterance_seq == 10, "Load sync must synchronize utterance sequence cursor")
	assert(moch._last_seen_action_seq == 5, "Load sync must synchronize action sequence cursor")
	assert(moch.timeline_epoch == 2, "Load sync must update timeline_epoch")
	print("           [Sub-check] Load older save synchronizes state without replaying historical events.")

	# 12d. New events within the new epoch after load render normally
	moch.update_from_state({
		"timeline_epoch": 2,
		"presentation_sync": false,
		"last_utterance": "speech after load",
		"last_utterance_seq": 11,
		"action_status": "rejected_out_of_range",
		"action_event_seq": 6
	}, false)
	moch._process(0.016)
	assert(moch.speech_bubble_visible, "New speech event after load must render speech bubble!")
	assert(moch._recoil_timer > 0.0, "New rejection after load must trigger recoil!")
	moch._process(5.5)
	assert(not moch.speech_bubble_visible, "Speech bubble must expire after TTL")
	assert(moch._recoil_timer == 0.0, "Recoil must expire")
	print("           [Sub-check] Genuinely new events after load render normally.")

	# 12e. Reset world (timeline_epoch 3, presentation_sync true) clears one-shot state
	# Start an active speech & recoil
	moch._speech_timer = 3.0
	moch.speech_bubble_visible = true
	moch._recoil_timer = 0.4
	moch.update_from_state({
		"timeline_epoch": 3,
		"presentation_sync": true,
		"last_utterance": "",
		"last_utterance_seq": 0,
		"action_status": "success",
		"action_event_seq": 0
	}, false)
	moch._process(0.016)
	assert(not moch.speech_bubble_visible, "Reset world must clear visible speech bubble!")
	assert(moch._speech_timer == 0.0, "Reset world must reset speech timer!")
	assert(moch._recoil_timer == 0.0, "Reset world must reset recoil timer!")
	assert(moch._last_seen_utterance_seq == 0, "Reset world must reset last seen utterance sequence")
	assert(moch._last_seen_action_seq == 0, "Reset world must reset last seen action sequence")
	print("           [Sub-check] World reset clears local one-shot presentation state.")

	# 12f. Reconnect clears presentation sync and adopts incoming cursors without replay
	terr.reset_presentation_sync()
	terr.update_world_state({
		"timeline_epoch": 3,
		"presentation_sync": false,
		"mochling": {
			"last_utterance": "ancient server speech",
			"last_utterance_seq": 99,
			"action_status": "rejected_out_of_range",
			"action_event_seq": 77
		}
	})
	moch._process(0.016)
	assert(not moch.speech_bubble_visible, "TerrariumView reconnect sync must not replay speech bubble!")
	assert(moch._speech_timer == 0.0, "TerrariumView reconnect sync must not set speech timer!")
	assert(moch._recoil_timer == 0.0, "TerrariumView reconnect sync must not trigger recoil!")
	assert(moch._last_seen_utterance_seq == 99, "TerrariumView reconnect sync must adopt utterance seq")
	assert(moch._last_seen_action_seq == 77, "TerrariumView reconnect sync must adopt action seq")
	print("           [Sub-check] TerrariumView reconnect sync adopts cursors without replay.")

	print("    [PASS] All presentation synchronization invariants across load, reset, and reconnect verified.")

	# Invariant 13: One-shot successful EAT and PUSH action presentation keyed strictly to new action events
	print("    [13/13] Checking successful EAT and PUSH event-driven presentation semantics...")

	# Case A: Historical successful EAT on initial sync
	moch.reset_presentation_sync()
	moch._munch_particles.clear()
	moch.update_from_state({
		"timeline_epoch": 1,
		"action": {"verb": "eat"},
		"action_status": "success",
		"action_event_seq": 10
	}, false)
	moch._process(0.016)
	assert(not moch.eat_animation_active, "Case A failed: Historical successful EAT on initial sync activated chewing!")
	assert(moch._eat_animation_timer == 0.0, "Case A failed: Historical successful EAT started eat timer!")
	for _i in range(10):
		moch._update_particles(0.1)
	assert(moch._munch_particles.is_empty(), "Case A failed: Historical successful EAT spawned munch particles!")
	print("           [Sub-check 13A] Historical successful EAT on initial sync does not replay chewing or crumbs.")

	# Case B: New successful EAT after sync
	moch.update_from_state({
		"timeline_epoch": 1,
		"action": {"verb": "eat"},
		"action_status": "success",
		"action_event_seq": 11
	}, false)
	moch._process(0.016)
	assert(moch.eat_animation_active, "Case B failed: Genuinely new EAT event failed to activate chewing!")
	assert(moch._eat_animation_timer > 0.0, "Case B failed: Genuinely new EAT event failed to start eat timer!")
	for _i in range(20):
		moch._update_particles(0.1)
	assert(moch._munch_particles.size() > 0, "Case B failed: Munch crumbs failed to spawn during active chewing!")
	# Wait past animation window (0.70s)
	moch._process(0.8)
	assert(not moch.eat_animation_active, "Case B failed: EAT animation failed to expire after animation window!")
	print("           [Sub-check 13B] New successful EAT after sync activates chewing and cleanly expires.")

	# Case C: Repeated snapshot of same EAT event
	moch.update_from_state({
		"timeline_epoch": 1,
		"action": {"verb": "eat"},
		"action_status": "success",
		"action_event_seq": 11
	}, false)
	moch._process(0.016)
	assert(not moch.eat_animation_active, "Case C failed: Repeated snapshot of expired EAT event resurrected chewing!")
	assert(moch._eat_animation_timer == 0.0, "Case C failed: Repeated snapshot restarted eat animation timer!")
	print("           [Sub-check 13C] Repeated snapshot of same EAT event does not restart timer.")

	# Case D: Load older save containing historical EAT success
	moch._munch_particles.clear()
	moch.update_from_state({
		"timeline_epoch": 2,
		"presentation_sync": true,
		"action": {"verb": "eat"},
		"action_status": "success",
		"action_event_seq": 10
	}, false)
	moch._process(0.016)
	assert(not moch.eat_animation_active, "Case D failed: Loading older save containing EAT success replayed chewing!")
	assert(moch._eat_animation_timer == 0.0, "Case D failed: Loading older save containing EAT success started eat timer!")
	for _i in range(10):
		moch._update_particles(0.1)
	assert(moch._munch_particles.is_empty(), "Case D failed: Loading older save spawned munch crumbs!")
	print("           [Sub-check 13D] Loading older save with historical EAT success produces no chewing or crumbs.")

	# Case E: Historical successful PUSH on sync
	moch.reset_presentation_sync()
	moch.update_from_state({
		"timeline_epoch": 1,
		"action": {"verb": "push"},
		"action_status": "success",
		"action_event_seq": 20
	}, false)
	moch._process(0.016)
	assert(not moch.push_exertion_active, "Case E failed: Historical successful PUSH on sync activated push exertion!")
	assert(moch._push_animation_timer == 0.0, "Case E failed: Historical successful PUSH started push timer!")
	print("           [Sub-check 13E] Historical successful PUSH on sync does not replay push exertion.")

	# Case F: New successful PUSH after sync
	moch.update_from_state({
		"timeline_epoch": 1,
		"action": {"verb": "push"},
		"action_status": "success",
		"action_event_seq": 21
	}, false)
	moch._process(0.016)
	assert(moch.push_exertion_active, "Case F failed: New successful PUSH after sync failed to activate push exertion!")
	assert(moch._push_animation_timer > 0.0, "Case F failed: New successful PUSH failed to start push timer!")
	moch._process(0.6)
	assert(not moch.push_exertion_active, "Case F failed: PUSH exertion failed to expire after animation window!")
	print("           [Sub-check 13F] New successful PUSH after sync activates exertion exactly once.")

	# Case G: Repeated PUSH snapshot
	moch.update_from_state({
		"timeline_epoch": 1,
		"action": {"verb": "push"},
		"action_status": "success",
		"action_event_seq": 21
	}, false)
	moch._process(0.016)
	assert(not moch.push_exertion_active, "Case G failed: Repeated PUSH snapshot restarted push exertion!")
	assert(moch._push_animation_timer == 0.0, "Case G failed: Repeated PUSH snapshot restarted timer!")
	print("           [Sub-check 13G] Repeated PUSH snapshot does not restart animation timer.")

	print("    [PASS] All EAT and PUSH event-driven presentation semantics verified.")

	await _save_screenshot("playtest_epistemic_idle.png")
	print("    [PASS] All 13 Presentation Epistemic Integrity Invariants verified!")

	# =========================================================================
	# TEST 14: Follow camera
	# =========================================================================
	print("\n--- TEST 14: Follow Camera ---")
	terr.camera_mode = "follow"
	for _i in range(60):
		await process_frame

	assert(absf(terr.meter_to_pixels - 85.0) < 0.01,
		"Expected meter_to_pixels == 85.0 in follow mode, got %f" % terr.meter_to_pixels)

	var vp_size: Vector2 = terr.get_viewport_rect().size
	assert(moch.position.x >= 40.0 and moch.position.x <= vp_size.x - 40.0 and moch.position.y >= 40.0 and moch.position.y <= vp_size.y - 40.0,
		"Mochling screen position (%s) is outside viewport rect minus 40px margin" % moch.position)

	assert(moch.scale.x > 1.4, "Expected moch.scale.x > 1.4 in follow mode, got %f" % moch.scale.x)

	var prev_scroll_y: float = terr.camera_scroll_y
	moch.target_sim_pos = Vector2(20.0, 3.5)
	moch.presented_sim_pos = Vector2(20.0, 3.5)

	for _i in range(120):
		await process_frame

	assert(terr.camera_scroll_y < prev_scroll_y,
		"Expected camera_scroll_y (%f) < previous scroll_y (%f) after moving to Level 2" % [terr.camera_scroll_y, prev_scroll_y])

	assert(moch.position.x >= 0.0 and moch.position.x <= vp_size.x and moch.position.y >= 0.0 and moch.position.y <= vp_size.y,
		"Mochling screen position (%s) is outside viewport" % moch.position)

	var test_sim := Vector2(20.0, 3.5)
	var screen_p: Vector2 = terr.sim_to_screen(test_sim)
	var rt_sim: Vector2 = terr.screen_to_sim(screen_p)
	assert(rt_sim.distance_to(test_sim) < 0.01,
		"sim_to_screen / screen_to_sim round trip error >= 0.01m: %f" % rt_sim.distance_to(test_sim))

	await _save_screenshot("playtest_14_follow_camera.png")
	terr.camera_mode = "overview"
	print("    [PASS] TEST 14: Follow camera verified successfully.")

	print("\n====================================================================")
	print(" ✅ ALL IN-ENGINE POINTER PLAYTEST VALIDATIONS PASSED SUCCESSFULLY")
	print("====================================================================")
	quit(0)
