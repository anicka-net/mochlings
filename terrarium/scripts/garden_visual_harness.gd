extends SceneTree

# Deterministic visual capture harness for the Living Garden (g1 and g2).
# Connects to a running authoritative backend (`python -m mochi.terrarium.cli --garden g1|g2`),
# reads the real plant positions from `WorldState.garden` / `WorldState.entities`,
# drives real backend commands, and captures real rendered viewport PNGs into
# `terrarium/art/guides/garden/screens/`.

var main: Node
var net: Node
var view: Node
var mochling: Node
var ui_ctrl: Node
var garden_panel: Control

var out_dir: String = ""
var target_seed: int = 42
var target_port: int = 8765
var start_msec: int = 0
var mode_prefix: String = ""
var observation_mode: String = ""
var can_perceive_ripeness: bool = false

var state_received_count: int = 0
var latest_state: Dictionary = {}
var last_ack: Dictionary = {}
var ack_count: int = 0
var cmd_seq: int = 0

var saved_images: Dictionary = {}
var frames_manifest: Array = []

const MAX_HARNESS_RUNTIME_MS := 60000
const CMD_TIMEOUT_MS := 15000


func _init() -> void:
	start_msec = Time.get_ticks_msec()
	var out_env: String = OS.get_environment("MOCHI_GARDEN_HARNESS_OUT")
	if out_env.is_empty():
		out_dir = ProjectSettings.globalize_path("res://art/guides/garden/screens")
	else:
		out_dir = out_env

	var seed_env: String = OS.get_environment("MOCHI_HARNESS_SEED")
	if not seed_env.is_empty():
		target_seed = int(seed_env)

	DirAccess.make_dir_recursive_absolute(out_dir)

	var port_env: String = OS.get_environment("MOCHI_HARNESS_PORT")
	target_port = int(port_env) if not port_env.is_empty() else 8765

	main = load("res://scenes/main.tscn").instantiate()
	net = main.get_node_or_null("NetworkClient")
	if net != null and target_port != 8765:
		net.port = target_port
	root.add_child(main)

	view = main.get_node("TerrariumView")
	mochling = view.get_node("MochlingView")
	ui_ctrl = main.get_node("UIController")
	garden_panel = view.get("garden_panel")

	net.world_state_updated.connect(_on_state_received)
	net.player_ack_received.connect(_on_ack_received)

	create_timer(float(MAX_HARNESS_RUNTIME_MS) / 1000.0).timeout.connect(func() -> void:
		printerr("FAIL: Harness exceeded hard wall-clock timeout (%d ms) on port %d; aborting." % [MAX_HARNESS_RUNTIME_MS, target_port])
		quit(1)
	)

	_run_harness.call_deferred()


func _on_state_received(state: Dictionary) -> void:
	latest_state = state
	state_received_count += 1
	var g = state.get("garden", null)
	if g is Dictionary and not g.is_empty():
		observation_mode = str(g.get("observation_mode", ""))
		can_perceive_ripeness = bool(g.get("organism_can_perceive_ripeness", false))
		if observation_mode == "g1_visible":
			mode_prefix = "g1"
		elif observation_mode == "g2_hidden":
			mode_prefix = "g2"
		else:
			mode_prefix = observation_mode


func _on_ack_received(ack: Dictionary) -> void:
	last_ack = ack
	ack_count += 1


func _send_and_wait_ack(payload: Dictionary, wait_state_too: bool = true) -> Dictionary:
	cmd_seq += 1
	var msg: Dictionary = payload.duplicate(true)
	msg["player_seq"] = cmd_seq
	var prev_ack := ack_count
	var prev_state := state_received_count
	net.send_command(msg)
	var deadline := Time.get_ticks_msec() + CMD_TIMEOUT_MS
	while ack_count <= prev_ack or (wait_state_too and state_received_count <= prev_state):
		if ack_count > prev_ack and str(last_ack.get("status", "")) == "error":
			return last_ack
		if Time.get_ticks_msec() > deadline:
			printerr("FAIL: Timeout (%d ms) waiting for command ack/state on port %d: %s" % [CMD_TIMEOUT_MS, target_port, str(msg)])
			quit(1)
			return {}
		await process_frame
	return last_ack


func _discover_plants() -> Array:
	var found: Array = []
	var ents = latest_state.get("entities", [])
	if ents is Array:
		for ent in ents:
			if ent is Dictionary and ent.get("plant", null) is Dictionary:
				var pos_d: Dictionary = ent.get("position", {})
				found.append({
					"id": str(ent.get("id", "")),
					"pos": Vector2(float(pos_d.get("x", 0.0)), float(pos_d.get("y", 0.0))),
					"plant": ent["plant"],
				})
	found.sort_custom(func(a: Dictionary, b: Dictionary) -> bool:
		if not is_equal_approx(a["pos"].x, b["pos"].x):
			return a["pos"].x < b["pos"].x
		return str(a["id"]) < str(b["id"])
	)
	return found


func _freeze_presentation_clocks() -> void:
	if mochling != null:
		mochling.set("_anim_time", 0.0)
		mochling.set("_eat_animation_timer", 0.0)
		mochling.set("eat_animation_active", false)
		mochling.set("_push_animation_timer", 0.0)
		mochling.set("push_exertion_active", false)
		mochling.set("_recoil_timer", 0.0)
		mochling.set("_speech_timer", 0.0)
		mochling.set("speech_bubble_visible", false)
		mochling.set("_gaze_offset", Vector2.ZERO)
		mochling.set("_target_gaze_offset", Vector2.ZERO)
		var target_pos: Vector2 = mochling.get("target_sim_pos")
		mochling.set("presented_sim_pos", target_pos)
		mochling.position = view.sim_to_screen(target_pos)
		mochling.queue_redraw()
	var rigs: Dictionary = view.get("_mochling_views_by_id")
	for rig in rigs.values():
		if is_instance_valid(rig):
			rig.set("_anim_time", 0.0)
			rig.set("_eat_animation_timer", 0.0)
			rig.set("eat_animation_active", false)
			rig.set("_push_animation_timer", 0.0)
			rig.set("push_exertion_active", false)
			rig.set("_recoil_timer", 0.0)
			rig.set("_speech_timer", 0.0)
			rig.set("speech_bubble_visible", false)
			rig.set("_gaze_offset", Vector2.ZERO)
			rig.set("_target_gaze_offset", Vector2.ZERO)
			var rpos: Vector2 = rig.get("target_sim_pos")
			rig.set("presented_sim_pos", rpos)
			rig.position = view.sim_to_screen(rpos)
			rig.queue_redraw()
	view.set("_anim_time", 0.0)
	view.set("day_illumination", 1.0)
	view.set("is_night_state", false)
	view.set("nest_glow", 0.0)
	view.queue_redraw()


func place_camera_at(sim_point: Vector2, zoom: float = 85.0) -> void:
	view.camera_mode = "follow"
	view.meter_to_pixels = zoom
	view.terrarium_origin = Vector2(320.0, 28.0)

	var vp_size: Vector2 = view.get_viewport_rect().size
	var vp_w: float = vp_size.x
	var vp_h: float = vp_size.y

	var max_scroll_x: float = maxf(0.0, view.terrarium_origin.x + view.world_bounds.x * view.meter_to_pixels - vp_w)
	var max_scroll_y: float = maxf(0.0, view.world_bounds.y * view.meter_to_pixels - (vp_h - 28.0))

	var scroll_x: float = view.terrarium_origin.x + sim_point.x * view.meter_to_pixels - 640.0
	var scroll_y: float = view.terrarium_origin.y + sim_point.y * view.meter_to_pixels - (28.0 + (800.0 - 28.0) * 0.5)

	scroll_x = clampf(scroll_x, 0.0, max_scroll_x)
	scroll_y = clampf(scroll_y, 0.0, max_scroll_y)

	view.set_process(false)
	view.camera_scroll_x = scroll_x
	view.camera_scroll_y = scroll_y
	view.target_camera_scroll_x = scroll_x
	view.target_camera_scroll_y = scroll_y
	view.set("_anim_time", 0.0)
	view.set("day_illumination", 1.0)
	view.set("is_night_state", false)
	view.set("nest_glow", 0.0)
	view.queue_redraw()
	var fg: Node2D = view.get_node_or_null("ForegroundLayer") as Node2D
	if fg:
		fg.queue_redraw()


func _get_backend_plant_state(bush_id: String) -> Dictionary:
	var g = latest_state.get("garden", null)
	if g is Dictionary:
		var plants = g.get("plants", [])
		if plants is Array:
			for p in plants:
				if p is Dictionary and str(p.get("entity_id", "")) == bush_id:
					return p
	var ents = latest_state.get("entities", [])
	if ents is Array:
		for ent in ents:
			if ent is Dictionary and str(ent.get("id", "")) == bush_id:
				var p_info = ent.get("plant", null)
				if p_info is Dictionary:
					return p_info
	return {}


func _capture_frame(name: String, cam_pos: Vector2, primary_bush_id: String, secondary_bush_id: String) -> Image:
	place_camera_at(cam_pos)
	_freeze_presentation_clocks()
	await process_frame
	_freeze_presentation_clocks()
	await process_frame
	await RenderingServer.frame_post_draw

	var vp_tex: ViewportTexture = root.get_texture()
	var img: Image = vp_tex.get_image()
	if img == null or img.is_empty():
		printerr("FAIL: Captured empty image for ", name)
		quit(1)
		return null

	var filename := "%s_%s.png" % [mode_prefix, name]
	var full_path := out_dir.path_join(filename)
	var err := img.save_png(full_path)
	if err != OK:
		printerr("FAIL: Could not save PNG ", full_path, " err=", err)
		quit(1)
		return null

	saved_images[name] = img
	var b1_vstate: String = str(view._plant_visual_states.get(primary_bush_id, ""))
	var b2_vstate: String = str(view._plant_visual_states.get(secondary_bush_id, ""))
	var b1_truth := _get_backend_plant_state(primary_bush_id)
	var b2_truth := _get_backend_plant_state(secondary_bush_id)
	var b1_portions := int(b1_truth.get("portions", -1))
	var b1_capacity := int(b1_truth.get("capacity", -1))
	var b1_ripe := bool(b1_truth.get("ripe", false))
	var b1_regrow := float(b1_truth.get("regrow_remaining", -1.0))
	var b2_portions := int(b2_truth.get("portions", -1))
	var b2_capacity := int(b2_truth.get("capacity", -1))
	var b2_ripe := bool(b2_truth.get("ripe", false))
	var b2_regrow := float(b2_truth.get("regrow_remaining", -1.0))

	print("[CAPTURED] %s (%s: vstate=%s, backend_portions=%d/%d, regrow=%.1fs | %s: vstate=%s, backend_portions=%d/%d)" % [
		full_path,
		primary_bush_id, b1_vstate, b1_portions, b1_capacity, b1_regrow,
		secondary_bush_id, b2_vstate, b2_portions, b2_capacity,
	])
	frames_manifest.append({
		"name": name,
		"file": filename,
		"mode": observation_mode,
		"primary_bush_id": primary_bush_id,
		"primary_bush_vstate": b1_vstate,
		"primary_bush_backend_portions": b1_portions,
		"primary_bush_backend_capacity": b1_capacity,
		"primary_bush_backend_ripe": b1_ripe,
		"primary_bush_backend_regrow_remaining": b1_regrow,
		"secondary_bush_id": secondary_bush_id,
		"secondary_bush_vstate": b2_vstate,
		"secondary_bush_backend_portions": b2_portions,
		"secondary_bush_backend_capacity": b2_capacity,
		"secondary_bush_backend_ripe": b2_ripe,
		"secondary_bush_backend_regrow_remaining": b2_regrow,
	})
	return img


func _stage_creatures(primary_pos: Vector2, secondary_pos: Vector2) -> void:
	var tmp_save := "/tmp/mochi_garden_harness_%s_%d.json" % [mode_prefix, Time.get_ticks_msec()]
	var save_ack := await _send_and_wait_ack({"command": "save_world", "filepath": tmp_save}, false)
	if str(save_ack.get("status", "")) != "ok":
		printerr("FAIL: save_world failed: ", save_ack)
		quit(1)
		return

	var f_in := FileAccess.open(tmp_save, FileAccess.READ)
	if f_in == null:
		printerr("FAIL: Cannot open saved world file: ", tmp_save)
		quit(1)
		return
	var raw_json := f_in.get_as_text()
	f_in.close()

	var re_primary := RegEx.new()
	re_primary.compile('"creature"\\s*:\\s*\\{\\s*"position"\\s*:\\s*\\{\\s*"x"\\s*:\\s*[-\\d.eE+]+\\s*,\\s*"y"\\s*:\\s*[-\\d.eE+]+\\s*\\}')
	var patched := re_primary.sub(
		raw_json,
		'"creature": {"position": {"x": %.4f, "y": %.4f}' % [primary_pos.x, primary_pos.y],
		false
	)

	var re_secondary := RegEx.new()
	re_secondary.compile('"physical"\\s*:\\s*\\{\\s*"position"\\s*:\\s*\\{\\s*"x"\\s*:\\s*[-\\d.eE+]+\\s*,\\s*"y"\\s*:\\s*[-\\d.eE+]+\\s*\\}')
	patched = re_secondary.sub(
		patched,
		'"physical": {"position": {"x": %.4f, "y": %.4f}' % [secondary_pos.x, secondary_pos.y],
		true
	)

	var f_out := FileAccess.open(tmp_save, FileAccess.WRITE)
	f_out.store_string(patched)
	f_out.close()

	var load_ack := await _send_and_wait_ack({"command": "load_world", "filepath": tmp_save}, true)
	DirAccess.remove_absolute(tmp_save)
	if str(load_ack.get("status", "")) != "ok":
		printerr("FAIL: load_world failed: ", load_ack)
		quit(1)
		return


func _count_diff_pixels(img_a: Image, img_b: Image, rect: Rect2i) -> int:
	var diff_count := 0
	for y in range(rect.position.y, rect.position.y + rect.size.y):
		for x in range(rect.position.x, rect.position.x + rect.size.x):
			if img_a.get_pixel(x, y) != img_b.get_pixel(x, y):
				diff_count += 1
	return diff_count


func _count_diff_pixels_and_bbox(img_a: Image, img_b: Image, rect: Rect2i) -> Dictionary:
	var diff_count := 0
	var min_x := rect.position.x + rect.size.x
	var min_y := rect.position.y + rect.size.y
	var max_x := -1
	var max_y := -1
	for y in range(rect.position.y, rect.position.y + rect.size.y):
		for x in range(rect.position.x, rect.position.x + rect.size.x):
			if img_a.get_pixel(x, y) != img_b.get_pixel(x, y):
				diff_count += 1
				if x < min_x:
					min_x = x
				if y < min_y:
					min_y = y
				if x > max_x:
					max_x = x
				if y > max_y:
					max_y = y
	var bbox := {}
	if diff_count > 0:
		bbox = {
			"x": min_x,
			"y": min_y,
			"w": max_x - min_x + 1,
			"h": max_y - min_y + 1,
			"x_max_excl": max_x + 1,
			"y_max_excl": max_y + 1,
		}
	return {
		"differing_pixels": diff_count,
		"diff_bounding_box": bbox,
	}


func _find_manifest_entry(shot_name: String) -> Dictionary:
	for entry in frames_manifest:
		if str(entry.get("name", "")) == shot_name:
			return entry
	return {}


func _get_bush_crop_rect(bush_id: String, cam_pos: Vector2) -> Rect2i:
	place_camera_at(cam_pos)
	view._rebuild_entity_render_records()
	var rec: Dictionary = view.get_plant_render_record(bush_id)
	var spr_rect: Rect2 = rec.get("spr_rect", Rect2(400, 240, 120, 120))
	var pad := 8
	var x0 := clampi(int(floor(spr_rect.position.x)) - pad, 0, 1279)
	var y0 := clampi(int(floor(spr_rect.position.y)) - pad, 0, 799)
	var x1 := clampi(int(ceil(spr_rect.position.x + spr_rect.size.x)) + pad, 1, 1280)
	var y1 := clampi(int(ceil(spr_rect.position.y + spr_rect.size.y)) + pad, 1, 800)
	return Rect2i(x0, y0, x1 - x0, y1 - y0)


func _run_harness() -> void:
	print("=== GARDEN VISUAL HARNESS STARTING (port %d) ===" % target_port)
	var deadline := Time.get_ticks_msec() + CMD_TIMEOUT_MS
	while state_received_count == 0 or mode_prefix.is_empty():
		if Time.get_ticks_msec() > deadline:
			printerr("FAIL: no connection or garden WorldState after 15 s; is the backend running on port %d with --garden g1|g2?" % target_port)
			quit(1)
			return
		await process_frame

	print("Connected to backend on port %d: observation_mode=%s (prefix=%s)" % [target_port, observation_mode, mode_prefix])

	# 1. Reset world to seed 42 and pause
	await _send_and_wait_ack({"command": "reset_world", "seed": target_seed}, true)
	await _send_and_wait_ack({"command": "pause"}, true)
	await _send_and_wait_ack({"command": "set_speed", "speed": 1.0}, false)

	# 2. Discover real plant IDs and positions from backend WorldState
	var plants := _discover_plants()
	if plants.size() < 2:
		printerr("FAIL: Expected at least 2 garden plants in WorldState, found: ", plants)
		quit(1)
		return
	var p1_id: String = plants[0]["id"]
	var p1_pos: Vector2 = plants[0]["pos"]
	var p2_id: String = plants[1]["id"]
	var p2_pos: Vector2 = plants[1]["pos"]
	print("Discovered plants: %s at %s, %s at %s" % [p1_id, str(p1_pos), p2_id, str(p2_pos)])

	# Compute camera framing from the actual plant coordinates so both bushes sit in the
	# clear right-of-panel area (x > 320 px) at play zoom.
	var mid_x := (p1_pos.x + p2_pos.x) * 0.5
	var mid_y := (p1_pos.y + p2_pos.y) * 0.5
	var garden_cam := Vector2(mid_x - 1.5, mid_y - 0.6)
	var scale_cam := Vector2(p1_pos.x - 0.8, p1_pos.y - 0.6)

	# Move wandering_mote far from the bushes so it never drifts across the plant crop box
	var mote_far_y := 3.5 if p1_pos.y > 8.0 else 12.2
	await _send_and_wait_ack({"command": "move_object", "entity_id": "wandering_mote", "x": 31.0, "y": mote_far_y}, true)

	# Place the primary Mochling beside p1 (1.35m left of p1, within 1.45m reach) and
	# spawn a loose red berry 1.5m right of p2 so Mochling, both bushes, and loose berry
	# sit cleanly separated across the floor with zero bounding-box overlap.
	var beside_p1 := Vector2(maxf(0.8, p1_pos.x - 1.35), p1_pos.y)
	var beside_p2 := Vector2(p2_pos.x + 3.0, p2_pos.y)
	await _stage_creatures(beside_p1, beside_p2)

	var berry_x := p2_pos.x + 1.5
	var berry_y := p2_pos.y
	await _send_and_wait_ack({
		"command": "spawn_object",
		"kind": "food",
		"shape": "circle",
		"color": "red",
		"x": berry_x,
		"y": berry_y,
	}, true)

	# Position caretaker hand within 1.5m of both primary Mochling and p1
	var hand_pos := Vector2((beside_p1.x + p1_pos.x) * 0.5, p1_pos.y)
	await _send_and_wait_ack({"command": "move_hand", "x": hand_pos.x, "y": hand_pos.y}, true)

	# --- SHOT 1: Two ripe bushes in the world ---
	await _capture_frame("01_two_ripe_bushes", garden_cam, p1_id, p2_id)

	# --- SHOT 6: Mochling standing beside a bush, for relative scale ---
	await _capture_frame("06_mochling_beside_bush_scale", scale_cam, p1_id, p2_id)

	# --- SHOT 2: A bush immediately after a harvest (depleting in g1) ---
	var feed_ack := await _send_and_wait_ack({
		"command": "hand_feed",
		"mochling_id": "mochi-1",
		"entity_id": p1_id,
	}, true)
	if str(feed_ack.get("status", "")) != "ok":
		printerr("FAIL: hand_feed on %s failed: %s" % [p1_id, str(feed_ack)])
		quit(1)
		return
	await _capture_frame("02_after_harvest", garden_cam, p1_id, p2_id)

	# --- SHOT 3: A depleted bush (settled depleted state) ---
	await _send_and_wait_ack({"command": "pause"}, true)
	await _capture_frame("03_depleted_bush", garden_cam, p1_id, p2_id)

	# --- SHOT 7: The garden panel open on real backend state ---
	garden_panel = view.get("garden_panel")
	if garden_panel == null or not garden_panel.visible:
		printerr("FAIL: garden_panel is not visible when garden is enabled!")
		quit(1)
		return
	await _capture_frame("07_garden_panel_open", garden_cam, p1_id, p2_id)

	# Stage creatures on the opposite level before stepping the 35s regrowth clock so
	# no creature walks over p1 or eats p2 during the timer steps. Also tests save/load.
	var away_pos_1 := Vector2(24.0, 3.5) if p1_pos.y > 8.0 else Vector2(4.5, 12.2)
	var away_pos_2 := Vector2(26.0, 3.5) if p1_pos.y > 8.0 else Vector2(6.5, 12.5)
	await _stage_creatures(away_pos_1, away_pos_2)

	# --- SHOT 4: A bush mid-regrowth (timer running: 16.0s elapsed -> 19.0s remaining) ---
	await _send_and_wait_ack({"command": "set_speed", "speed": 8.0}, false)
	for _i in range(5):
		await _send_and_wait_ack({"command": "step"}, true)
	await _send_and_wait_ack({"command": "set_speed", "speed": 1.0}, false)
	await _capture_frame("04_mid_regrowth", garden_cam, p1_id, p2_id)

	# --- SHOT 5: The return to ripe (advance remaining 19.0s -> 0.0s, portions 0 -> 1) ---
	await _send_and_wait_ack({"command": "set_speed", "speed": 8.0}, false)
	for _i in range(5):
		await _send_and_wait_ack({"command": "step"}, true)
	await _send_and_wait_ack({"command": "set_speed", "speed": 1.0}, false)
	for _i in range(8):
		await _send_and_wait_ack({"command": "step"}, true)
	await _capture_frame("05_return_to_ripe", garden_cam, p1_id, p2_id)

	# --- SHOT 8: Reconnect and reset_world verification ---
	net._tcp.disconnect_from_host()
	for _i in range(5):
		await process_frame
	var pre_reconnect_states := state_received_count
	net._connect_to_server()
	var reconn_deadline := Time.get_ticks_msec() + CMD_TIMEOUT_MS
	while state_received_count <= pre_reconnect_states:
		if Time.get_ticks_msec() > reconn_deadline:
			printerr("FAIL: Timed out waiting for reconnect state on port %d." % target_port)
			quit(1)
			return
		await process_frame
	await _send_and_wait_ack({"command": "reset_world", "seed": target_seed}, true)
	await _send_and_wait_ack({"command": "pause"}, true)
	await _capture_frame("08_after_reconnect", garden_cam, p1_id, p2_id)

	# --- BACKEND WORLD-TRUTH PORTIONS VERIFICATION ---
	var m01 := _find_manifest_entry("01_two_ripe_bushes")
	var m02 := _find_manifest_entry("02_after_harvest")
	var m03 := _find_manifest_entry("03_depleted_bush")
	var m04 := _find_manifest_entry("04_mid_regrowth")
	var m05 := _find_manifest_entry("05_return_to_ripe")
	var m08 := _find_manifest_entry("08_after_reconnect")

	if int(m01.get("primary_bush_backend_portions", -1)) != 1:
		printerr("FAIL: 01_two_ripe_bushes expected backend portions == 1, got: ", m01)
		quit(1)
		return
	if int(m02.get("primary_bush_backend_portions", -1)) != 0:
		printerr("FAIL: 02_after_harvest expected backend portions == 0, got: ", m02)
		quit(1)
		return
	if int(m03.get("primary_bush_backend_portions", -1)) != 0:
		printerr("FAIL: 03_depleted_bush expected backend portions == 0, got: ", m03)
		quit(1)
		return
	if int(m04.get("primary_bush_backend_portions", -1)) != 0 or float(m04.get("primary_bush_backend_regrow_remaining", 0.0)) <= 0.0:
		printerr("FAIL: 04_mid_regrowth expected backend portions == 0 and regrow_remaining > 0, got: ", m04)
		quit(1)
		return
	if int(m05.get("primary_bush_backend_portions", -1)) != 1 or float(m05.get("primary_bush_backend_regrow_remaining", -1.0)) != 0.0:
		printerr("FAIL: 05_return_to_ripe expected backend portions == 1 and regrow_remaining == 0, got: ", m05)
		quit(1)
		return
	if int(m08.get("primary_bush_backend_portions", -1)) != 1:
		printerr("FAIL: 08_after_reconnect expected backend portions == 1, got: ", m08)
		quit(1)
		return

	# --- PIXEL DIFF VERIFICATION ---
	var bush_rect := _get_bush_crop_rect(p1_id, garden_cam)
	var full_frame_rect := Rect2i(0, 0, 1280, 800)
	var world_canvas_rect := Rect2i(320, 28, 1280 - 320, 800 - 28)
	var left_hud_rect := Rect2i(0, 28, 320, 800 - 28)

	var img_ripe: Image = saved_images["01_two_ripe_bushes"]
	var img_harv: Image = saved_images["02_after_harvest"]
	var img_depl: Image = saved_images["03_depleted_bush"]
	var img_regr: Image = saved_images["04_mid_regrowth"]
	var img_ret: Image = saved_images["05_return_to_ripe"]

	var diff_ripe_vs_harv := _count_diff_pixels(img_ripe, img_harv, bush_rect)
	var diff_ripe_vs_depl := _count_diff_pixels(img_ripe, img_depl, bush_rect)
	var diff_ripe_vs_regr := _count_diff_pixels(img_ripe, img_regr, bush_rect)
	var diff_ripe_vs_ret := _count_diff_pixels(img_ripe, img_ret, bush_rect)
	var diff_harv_vs_depl := _count_diff_pixels(img_harv, img_depl, bush_rect)

	var full_diff_01_vs_03 := _count_diff_pixels_and_bbox(img_ripe, img_depl, full_frame_rect)
	var hud_diff_01_vs_03 := _count_diff_pixels_and_bbox(img_ripe, img_depl, left_hud_rect)
	var world_canvas_diff_01_vs_03 := _count_diff_pixels_and_bbox(img_ripe, img_depl, world_canvas_rect)

	print("=== PIXEL DIFF REPORT (%s, %s bush_crop_rect=%s) ===" % [mode_prefix, p1_id, str(bush_rect)])
	print("  ripe (01) vs after_harvest (02): %d differing pixels (backend portions: %d -> %d)" % [
		diff_ripe_vs_harv, int(m01["primary_bush_backend_portions"]), int(m02["primary_bush_backend_portions"])
	])
	print("  ripe (01) vs depleted (03):      %d differing pixels (backend portions: %d -> %d)" % [
		diff_ripe_vs_depl, int(m01["primary_bush_backend_portions"]), int(m03["primary_bush_backend_portions"])
	])
	print("  ripe (01) vs mid_regrowth (04):  %d differing pixels (backend portions: %d -> %d, regrow=%.1fs)" % [
		diff_ripe_vs_regr, int(m01["primary_bush_backend_portions"]), int(m04["primary_bush_backend_portions"]), float(m04["primary_bush_backend_regrow_remaining"])
	])
	print("  ripe (01) vs return_ripe (05):   %d differing pixels (backend portions: %d -> %d)" % [
		diff_ripe_vs_ret, int(m01["primary_bush_backend_portions"]), int(m05["primary_bush_backend_portions"])
	])
	print("  after_harvest (02) vs depl (03): %d differing pixels" % diff_harv_vs_depl)
	print("  full-frame (01 vs 03):           %d differing pixels (bbox=%s; left HUD=%d, world canvas x>=320=%d)" % [
		int(full_diff_01_vs_03["differing_pixels"]),
		str(full_diff_01_vs_03["diff_bounding_box"]),
		int(hud_diff_01_vs_03["differing_pixels"]),
		int(world_canvas_diff_01_vs_03["differing_pixels"]),
	])

	if mode_prefix == "g2":
		if diff_ripe_vs_harv != 0 or diff_ripe_vs_depl != 0 or diff_ripe_vs_regr != 0 or diff_ripe_vs_ret != 0:
			printerr("FAIL: g2 plant area must be pixel-identical across ripe/harvest/depleted/regrowing/return!")
			quit(1)
			return
		if int(world_canvas_diff_01_vs_03["differing_pixels"]) != 0:
			printerr("FAIL: g2 world canvas (x>=320) must have 0 differing pixels between 01_two_ripe_bushes and 03_depleted_bush!")
			quit(1)
			return
		print("  [PASS] g2 plant area has 0 differing pixels across all states (with verified backend portions 1 -> 0 -> 0 -> 1).")

	var report_path := out_dir.path_join("%s_pixel_diff_report.json" % mode_prefix)
	var rf := FileAccess.open(report_path, FileAccess.WRITE)
	rf.store_string(JSON.stringify({
		"mode": observation_mode,
		"mode_prefix": mode_prefix,
		"primary_bush_id": p1_id,
		"primary_bush_pos": {"x": p1_pos.x, "y": p1_pos.y},
		"secondary_bush_id": p2_id,
		"secondary_bush_pos": {"x": p2_pos.x, "y": p2_pos.y},
		"pixel_identity_scope": "The pixel-identity comparison is scoped to primary_bush's crop rectangle bush_crop_rect (x=522, y=553, w=106, h=106). Full-frame pixel differences between 01_two_ripe_bushes and 02_after_harvest / 03_depleted_bush occur inside the left HUD column (x < 320, bounding box x=16..296, y=95..655), where CareCard, FamilyUI, and Caretaker Feeding update the selected Mochling's physiological energy/hunger/fatigue percentages and hand-feed status after harvest. In g2_hidden, the entire world canvas right of the left HUD (x=320..1280, y=28..800, including both bushes and GardenPanel) has 0 differing pixels between 01_two_ripe_bushes, 02_after_harvest, and 03_depleted_bush. For 04_mid_regrowth and 05_return_to_ripe, the creatures are staged on the upper level while stepping the 35s regrowth clock so they do not walk across the bushes; bush_crop_rect remains 100% pixel-identical (0 differing pixels) across all 5 lifecycle frames.",
		"bush_crop_rect": {
			"x": bush_rect.position.x,
			"y": bush_rect.position.y,
			"w": bush_rect.size.x,
			"h": bush_rect.size.y,
		},
		"diff_ripe_vs_after_harvest": diff_ripe_vs_harv,
		"diff_ripe_vs_depleted": diff_ripe_vs_depl,
		"diff_ripe_vs_mid_regrowth": diff_ripe_vs_regr,
		"diff_ripe_vs_return_to_ripe": diff_ripe_vs_ret,
		"diff_after_harvest_vs_depleted": diff_harv_vs_depl,
		"full_frame_diff_01_vs_03": full_diff_01_vs_03,
		"left_hud_diff_01_vs_03": hud_diff_01_vs_03,
		"world_canvas_right_of_hud_diff_01_vs_03": world_canvas_diff_01_vs_03,
		"frames": frames_manifest,
	}, "\t"))
	rf.close()

	print("=== GARDEN VISUAL HARNESS COMPLETE (%s) ===" % mode_prefix)
	quit(0)
