extends SceneTree

# Deterministic visual review screenshot harness for Project Mochi.
# Captures consistent camera zones, follow shots, walking steps, caretaker interaction, and science overlay.

var main_node: Node
var net: Node
var terr: Control
var moch: Node2D
var latest_state: Dictionary = {}
var out_dir: String = ""
var seed_val: int = 42
var frames: Array = []
var port: int = 8765


func _init() -> void:
	print("====================================================================")
	print(" 🌸 MOCHI TERRARIUM — DETERMINISTIC VISUAL REVIEW HARNESS 🌸")
	print("====================================================================")

	out_dir = OS.get_environment("MOCHI_HARNESS_OUT")
	if out_dir == "":
		out_dir = "artifacts/visual"

	var seed_env := OS.get_environment("MOCHI_HARNESS_SEED")
	if seed_env != "":
		seed_val = int(seed_env)

	if not DirAccess.dir_exists_absolute(out_dir):
		var err := DirAccess.make_dir_recursive_absolute(out_dir)
		if err != OK:
			_fail("Failed to create output directory: " + out_dir)
			return

	var main_scene = load("res://scenes/main.tscn")
	if main_scene == null:
		_fail("Failed to load res://scenes/main.tscn")
		return

	main_node = main_scene.instantiate()
	root.add_child(main_node)

	net = main_node.get_node("NetworkClient")
	terr = main_node.get_node("TerrariumView")
	moch = terr.get_node("MochlingView")

	net.world_state_updated.connect(func(s): latest_state = s)

	_run_harness()


func _fail(reason: String) -> void:
	print("[HARNESS FAIL] " + reason)
	quit(1)


func _send_motion(screen_pos: Vector2) -> void:
	var ev := InputEventMouseMotion.new()
	ev.position = screen_pos
	ev.global_position = screen_pos
	Input.parse_input_event(ev)


func _send_button(screen_pos: Vector2, btn: MouseButton, pressed: bool) -> void:
	var ev := InputEventMouseButton.new()
	ev.position = screen_pos
	ev.global_position = screen_pos
	ev.button_index = btn
	ev.pressed = pressed
	Input.parse_input_event(ev)


func place_camera_at(sim_point: Vector2, zoom: float = 85.0) -> void:
	terr.camera_mode = "follow"
	terr.meter_to_pixels = zoom
	terr.terrarium_origin = Vector2(0.0, 28.0)

	var vp_size: Vector2 = terr.get_viewport_rect().size
	var vp_w: float = vp_size.x
	var vp_h: float = vp_size.y

	var max_scroll_x: float = maxf(0.0, terr.world_bounds.x * terr.meter_to_pixels - vp_w)
	var max_scroll_y: float = maxf(0.0, terr.world_bounds.y * terr.meter_to_pixels - (vp_h - 28.0))

	var scroll_x: float = terr.terrarium_origin.x + sim_point.x * terr.meter_to_pixels - 640.0
	var scroll_y: float = terr.terrarium_origin.y + sim_point.y * terr.meter_to_pixels - (28.0 + (800.0 - 28.0) * 0.5)

	scroll_x = clampf(scroll_x, 0.0, max_scroll_x)
	scroll_y = clampf(scroll_y, 0.0, max_scroll_y)

	terr.set_process(false)
	terr.camera_scroll_x = scroll_x
	terr.camera_scroll_y = scroll_y
	terr.target_camera_scroll_x = scroll_x
	terr.target_camera_scroll_y = scroll_y
	terr.queue_redraw()
	# ForegroundLayer is normally re-queued from TerrariumView._process, which is disabled here;
	# without this it keeps geometry drawn for the previous scroll (a stale 1 px offset).
	var fg: Node2D = terr.get_node_or_null("ForegroundLayer") as Node2D
	if fg:
		fg.queue_redraw()


func _freeze_presentation_clocks() -> void:
	# Harness-only determinism control: presentation clocks (breathing phase, science
	# overlay pulse) depend on how many frames elapsed before connect. Pin them per capture.
	seed(seed_val)
	_freeze_rig(moch)
	for rig in terr._mochling_views_by_id.values():
		if rig != moch:
			_freeze_rig(rig)
	if "_anim_time" in terr:
		terr._anim_time = 0.0
	var overlay := main_node.get_node_or_null("DebugOverlay")
	if overlay and "_anim_time" in overlay:
		overlay._anim_time = 0.0


func _freeze_rig(rig: Node2D) -> void:
	if "_anim_time" in rig:
		rig._anim_time = 0.0
	# Wall-clock-eased presentation values: snap to their targets so captures do not depend on frame timing.
	if "presented_sim_pos" in rig and "target_sim_pos" in rig:
		rig.presented_sim_pos = rig.target_sim_pos
	if "_facing_target" in rig:
		rig.facing = rig._facing_target
	if "target_heading" in rig:
		rig.current_heading = rig.target_heading
	# Gait phase integrates frame-timed smoothing of the presented position; pin to the rest phase.
	if "_gait_phase" in rig:
		rig._gait_phase = 0.0
	if "_target_gaze" in rig:
		rig._gaze_offset = rig._target_gaze


func capture(name: String, note: String) -> void:
	var was_disabled := not terr.is_processing()
	for _i in range(3):
		_freeze_presentation_clocks()
		if was_disabled:
			terr.camera_scroll_x = terr.target_camera_scroll_x
			terr.camera_scroll_y = terr.target_camera_scroll_y
			terr.queue_redraw()
		await process_frame

	var img: Image = root.get_texture().get_image()
	if was_disabled:
		terr.set_process(true)

	if img == null:
		_fail("Failed to capture image from viewport for " + name)
		return

	var file_name := name + ".png"
	var file_path := out_dir.path_join(file_name)
	var err: Error = img.save_png(file_path)
	if err != OK:
		_fail("Failed to save image to " + file_path + ": error " + str(err))
		return

	print("    [Captured] %s -> %s (scroll: [%.1f, %.1f], scale: %.1f)" % [
		name, file_name, terr.camera_scroll_x, terr.camera_scroll_y, terr.meter_to_pixels
	])

	frames.append({
		"name": name,
		"file": file_name,
		"camera_mode": terr.camera_mode,
		"scroll": [terr.camera_scroll_x, terr.camera_scroll_y],
		"meter_to_pixels": terr.meter_to_pixels,
		"note": note,
		"selected_actor_id": main_node._selected_mochling_id,
		"actor_count": latest_state.get("mochlings", []).size() if latest_state.has("mochlings") else 1,
	})


func _run_harness() -> void:
	print("[*] Waiting for connection to backend on 127.0.0.1:%d..." % port)
	var timeout := 15.0
	var elapsed := 0.0
	while not net._connected and elapsed < timeout:
		await process_frame
		elapsed += 1.0 / 60.0

	if not net._connected:
		_fail("Failed to connect to backend on 127.0.0.1:%d within timeout" % port)
		return

	print("[+] Connected to backend! Resetting world to seed %d and pausing..." % seed_val)
	net.send_command({"command": "reset_world", "seed": seed_val})
	net.send_command({"command": "pause"})

	elapsed = 0.0
	while elapsed < 10.0:
		await process_frame
		if not terr.topology_data.is_empty() and terr.topology_data.has("surfaces") and not terr.entities_data.is_empty():
			break
		elapsed += 1.0 / 60.0

	if terr.topology_data.is_empty() or not terr.topology_data.has("surfaces"):
		_fail("Failed to receive world state with topology within timeout")
		return

	print("[+] Initial WorldState received. Surfaces count: %d" % terr.topology_data["surfaces"].size())
	var requested_actors := int(OS.get_environment("MOCHI_HARNESS_CREATURES"))
	if requested_actors > 1 and latest_state.get("mochlings", []).size() != requested_actors:
		_fail("Backend did not emit the requested real population")
		return

	# 1. ZONE FRAMES (camera fixed at each surface center, sim paused)
	print("\n--- Capturing Zone Frames ---")
	terr.camera_mode = "follow"
	terr._snap_camera = true
	for _i in range(60):
		await process_frame

	var surfaces: Array = terr.topology_data.get("surfaces", [])
	var zone_count := 0
	for surf in surfaces:
		if bool(surf.get("is_ramp", false)):
			continue
		var sid: String = str(surf.get("id", ""))
		var x_start: float = float(surf.get("x_start", 0.0))
		var x_end: float = float(surf.get("x_end", 0.0))
		var y_start: float = float(surf.get("y_start", 0.0))
		var cx: float = (x_start + x_end) * 0.5
		var cy: float = y_start - 1.5
		place_camera_at(Vector2(cx, cy))
		await capture("zone_" + sid, "Zone framing for " + sid)
		zone_count += 1

	print("[+] Captured %d zone frames" % zone_count)
	terr.set_process(true)

	# 2. OVERVIEW FULL FRAME
	print("\n--- Capturing Overview Frame ---")
	terr.camera_mode = "overview"
	for _i in range(30):
		await process_frame
	await capture("overview_full", "Full overview camera")

	# 3. IDLE FOLLOW FRAME
	print("\n--- Capturing Idle Follow Frame ---")
	terr.camera_mode = "follow"
	for _i in range(90):
		await process_frame
	await capture("idle_follow", "Follow camera settled on creature (paused sim)")

	# 3b. CREATURE TURN FRAMES: pinned facing values, including the mid-turn ease between both profiles.
	print("\n--- Capturing Creature Turn Frames ---")
	var turn_facings := [1.0, 0.45, -0.45, -1.0]
	var turn_idx := 0
	for f in turn_facings:
		place_camera_at(moch.presented_sim_pos + Vector2(0.0, -0.35), 165.0)
		moch.facing = f
		moch._facing_target = f
		moch._redraw_all()
		for _i in range(6):
			await process_frame
		await capture("creature_turn_%d" % turn_idx, "Pinned facing %.2f (mirror direction and turn ease)" % f)
		turn_idx += 1
	moch.facing = 1.0
	moch._facing_target = 1.0
	moch._redraw_all()
	terr.meter_to_pixels = 85.0
	terr.camera_mode = "follow"
	terr._snap_camera = true
	terr.set_process(true)
	for _i in range(10):
		await process_frame

	# 4. WALK_0 .. WALK_3 FRAMES (deterministic single steps)
	print("\n--- Capturing Walk Steps (walk_0 .. walk_3) ---")
	# Deterministic: never run the sim on wall-clock; only explicit paused single steps.

	# Issue paused single cognition steps until the creature has actually moved, capturing
	# up to 4 frames on steps where its authoritative position changed. Bounded; deterministic.
	var creature_start_pos: Vector2 = moch.target_sim_pos
	var prev_pos: Vector2 = moch.target_sim_pos
	var walk_captured := 0
	var steps_used := 0
	while walk_captured < 4 and steps_used < 80:
		net.send_command({"command": "step"})
		steps_used += 1
		for _i in range(45):
			await process_frame
		if moch.target_sim_pos.distance_to(prev_pos) > 0.05:
			await capture("walk_" + str(walk_captured), "paused authoritative step %d; motor_mode=%s" % [steps_used, moch.motor_mode])
			walk_captured += 1
		prev_pos = moch.target_sim_pos
	while walk_captured < 4:
		await capture("walk_" + str(walk_captured), "creature did not move within step budget")
		walk_captured += 1
	print("[*] Walk capture used %d steps; moved %.2f m" % [steps_used, creature_start_pos.distance_to(moch.target_sim_pos)])
	if creature_start_pos.distance_to(moch.target_sim_pos) < 0.001:
		print("WARNING: Creature did not move across authoritative steps")

	# 5. INTERACTION POINT FRAME
	print("\n--- Capturing Caretaker Pointing Interaction ---")
	terr.camera_mode = "follow"
	for _i in range(10):
		await process_frame

	var creature_cur_pos: Vector2 = moch.target_sim_pos
	var nearest_ent: Dictionary = {}
	var min_dist: float = 1e9
	for e in terr.entities_data:
		var eid: String = str(e.get("id", ""))
		if eid == "nest":
			continue
		var pos_dict = e.get("position", {})
		var ent_pos := Vector2(float(pos_dict.get("x", 0.0)), float(pos_dict.get("y", 0.0)))
		var dist: float = creature_cur_pos.distance_to(ent_pos)
		if dist < min_dist:
			min_dist = dist
			nearest_ent = e

	if not nearest_ent.is_empty():
		var ent_sim_pos := Vector2(float(nearest_ent["position"]["x"]), float(nearest_ent["position"]["y"]))
		var ent_screen_pos: Vector2 = terr.sim_to_screen(ent_sim_pos)
		_send_motion(ent_screen_pos)
		await process_frame
		_send_button(ent_screen_pos, MOUSE_BUTTON_RIGHT, true)
		await process_frame
		_send_button(ent_screen_pos, MOUSE_BUTTON_RIGHT, false)
		for _i in range(20):
			await process_frame
		await capture("interaction_point", "Caretaker pointing at nearest entity " + str(nearest_ent.get("id", "")))
	else:
		print("WARNING: No non-nest entity found for interaction_point")
		for _i in range(20):
			await process_frame
		await capture("interaction_point", "No non-nest entity found")

	# 6. SCIENCE OVERLAY FRAME
	print("\n--- Capturing Science Telemetry Overlay Frame ---")
	var dbg_node = main_node.get_node_or_null("DebugOverlay")
	if dbg_node == null:
		_fail("DebugOverlay node not found in main scene")
		return

	dbg_node.toggle_overlay()
	for _i in range(20):
		await process_frame
	await capture("science_overlay", "Science mode telemetry debug overlay active")
	dbg_node.toggle_overlay()
	for _i in range(5):
		await process_frame

	# 7. MEMORY VIEWER FRAMES (empty bank, then a bank filled by real paused steps)
	print("\n--- Capturing Memory Viewer Frames ---")
	var mem_node = main_node.get_node_or_null("MemoryViewer")
	if mem_node == null:
		_fail("MemoryViewer node not found in main scene")
		return
	mem_node.toggle_viewer()
	# Frame from the authoritative position: the follow camera's deadzone carries easing history.
	place_camera_at(moch.target_sim_pos + Vector2(0.0, -0.35))
	for _i in range(20):
		await process_frame
	await capture("memories_open", "Memories panel (F2) after the walk steps")
	var mem_steps := 0
	while mem_steps < 120:
		net.send_command({"command": "step"})
		mem_steps += 1
		for _i in range(8):
			await process_frame
		if mem_node.has_method("engram_count") and mem_node.engram_count() >= 3:
			break
	for _i in range(30):
		await process_frame
	place_camera_at(moch.target_sim_pos + Vector2(0.0, -0.35))
	await capture("memories_filled", "Memories panel after %d further paused steps" % mem_steps)
	mem_node.toggle_viewer()
	for _i in range(5):
		await process_frame

	# 6b. TALK BAR FRAME: the collapsed Talk control must actually reveal the chat window.
	print("\n--- Capturing Talk Bar Frame ---")
	var ui_node = main_node.get_node_or_null("UIController")
	var talk_btn = ui_node.get_node_or_null("BtnTalkToggle") if ui_node != null else null
	var talk_bar = ui_node.get_node_or_null("ConversationBar") if ui_node != null else null
	if talk_btn == null or talk_bar == null:
		_fail("Talk control or ConversationBar not found in main scene")
		return
	talk_btn.pressed.emit()
	for _i in range(10):
		await process_frame
	if not talk_bar.visible:
		_fail("Pressing the Talk control did not reveal the ConversationBar")
		return
	await capture("talk_bar_open", "Talk control pressed: experimental prefix dialogue bar revealed")
	talk_btn.pressed.emit()
	for _i in range(5):
		await process_frame

	# 6c. HELP FRAME: player chrome shares one material language, and help carries affordance text.
	print("\n--- Capturing Help Panel Frame ---")
	var help_btn = ui_node.get_node_or_null("TopBar/HBox/BtnHelp") if ui_node != null else null
	var help_panel = ui_node.get_node_or_null("HelpPanel") if ui_node != null else null
	if help_btn == null or help_panel == null:
		_fail("Help button or HelpPanel not found in main scene")
		return
	help_btn.pressed.emit()
	for _i in range(10):
		await process_frame
	if not help_panel.visible:
		_fail("Pressing Help did not reveal the HelpPanel")
		return
	await capture("help_panel_open", "Help panel: controls and affordance guidance")
	help_btn.pressed.emit()
	for _i in range(5):
		await process_frame

	if requested_actors > 1:
		var second_id: String = str(latest_state["mochlings"][1]["id"])
		main_node._creature_selector.select_creature(second_id)
		var selected_rig: Node2D = terr.get_active_mochling_view()
		place_camera_at(selected_rig.target_sim_pos + Vector2(0, -0.35))
		dbg_node.toggle_overlay()
		await capture("second_actor_science", "Real TCP snapshot; science inspector for " + second_id)
		dbg_node.toggle_overlay()
		var learning_node = main_node.get_node("LearningPlanePanel")
		learning_node.toggle_plane()
		await capture("second_actor_learning", "Real TCP snapshot; decision history for " + second_id)
		learning_node.toggle_plane()
		var state_file := FileAccess.open(out_dir.path_join("population_state.json"), FileAccess.WRITE)
		state_file.store_string(JSON.stringify(latest_state, "\t"))
		state_file.close()

	# 7. WRITE FRAMES MANIFEST & FINISH
	var json_str := JSON.stringify(frames, "\t")
	var frames_file := out_dir.path_join("frames.json")
	var f := FileAccess.open(frames_file, FileAccess.WRITE)
	if f == null:
		_fail("Failed to open " + frames_file + " for writing: error " + str(FileAccess.get_open_error()))
		return
	f.store_string(json_str)
	f.close()

	print("[HARNESS DONE] %d frames" % frames.size())
	quit(0)
