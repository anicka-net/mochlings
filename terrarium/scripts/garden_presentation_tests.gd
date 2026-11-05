extends SceneTree

# Headless acceptance tests for Garden Visual Presentation
# Contract: docs/GEMINI-GARDEN-BRIEF-20261031.md §7 and docs/GARDEN-20261031.md §2, §3, §5.5

var _failures: int = 0
var _passes: int = 0


func _assert(cond: bool, msg: String) -> void:
	if cond:
		_passes += 1
		print("  [PASS] ", msg)
	else:
		_failures += 1
		printerr("  [FAIL] ", msg)


func _make_base_state(sim_time: float = 1.0) -> Dictionary:
	return {
		"sim_time": sim_time,
		"tick": int(sim_time * 10.0),
		"timeline_epoch": 1,
		"presentation_sync": false,
		"is_paused": false,
		"habitat_profile": "flat_debug",
		"bounds": {"width": 16.0, "height": 12.0},
		"nest": {"x": 2.5, "y": 2.5, "radius": 1.8},
		"day_cycle": {"illumination": 1.0, "is_night": false},
		"mochling": {
			"id": "mochling_0",
			"name": "Fern",
			"position": {"x": 6.0, "y": 6.0},
			"velocity": {"x": 0.0, "y": 0.0},
			"facing": {"x": 1.0, "y": 0.0},
			"posture": "idle",
			"locomotion_state": "idle",
			"satiety": 0.7,
			"energy": 0.8,
			"curiosity": 0.5,
			"safety": 0.9,
			"social": 0.6,
		},
		"entities": [],
	}


func _make_plant_entity(
	eid: String,
	pos: Vector2,
	portions: int,
	capacity: int,
	ripe: bool,
	regrow_remaining: float,
	can_perceive_ripeness: bool,
	regrowth_seconds = 35.0
) -> Dictionary:
	# Mirror mochi/terrarium/garden.py build_plant_entity_view
	var shape := "circle"
	if can_perceive_ripeness and not ripe:
		shape = "square"
	var plant_dict := {
		"species": "berry_bush",
		"portions": portions,
		"capacity": capacity,
		"ripe": ripe,
		"regrow_remaining": regrow_remaining,
	}
	if regrowth_seconds != null:
		plant_dict["regrowth_seconds"] = float(regrowth_seconds)
	return {
		"id": eid,
		"shape": shape,
		"color": "green",
		"size": 0.52,
		"position": {"x": pos.x, "y": pos.y},
		"plant": plant_dict,
	}


func _make_garden_frame(
	mode: String,
	can_perceive: bool,
	plants_spec: Array,
	sim_time: float = 1.0
) -> Dictionary:
	var state := _make_base_state(sim_time)
	var entities: Array = []
	var garden_plants: Array = []
	for p in plants_spec:
		var eid: String = str(p.get("id", "garden_bush_0"))
		var pos: Vector2 = p.get("pos", Vector2(5.2, 6.2))
		var portions: int = int(p.get("portions", 1))
		var capacity: int = int(p.get("capacity", 1))
		var ripe: bool = bool(p.get("ripe", portions >= 1))
		var regrow_rem: float = float(p.get("regrow_remaining", 0.0))
		var regrow_sec = null if bool(p.get("omit_regrowth_seconds", false)) else float(p.get("regrowth_seconds", 35.0))
		entities.append(_make_plant_entity(eid, pos, portions, capacity, ripe, regrow_rem, can_perceive, regrow_sec))
		var gp_entry := {
			"entity_id": eid,
			"species": "berry_bush",
			"portions": portions,
			"capacity": capacity,
			"ripe": ripe,
			"regrow_remaining": regrow_rem,
		}
		if regrow_sec != null:
			gp_entry["regrowth_seconds"] = float(regrow_sec)
		garden_plants.append(gp_entry)
	state["entities"] = entities
	state["garden"] = {
		"observation_mode": mode,
		"organism_can_perceive_ripeness": can_perceive,
		"plants": garden_plants,
	}
	return state


func _pump_view(view: Control) -> void:
	view._process(0.016)


func _init() -> void:
	print("=== Running Garden Presentation Headless Tests ===")
	var main_packed: PackedScene = load("res://scenes/main.tscn")
	var main_inst: Node = main_packed.instantiate()
	root.add_child(main_inst)
	await process_frame
	var view: Control = main_inst.get_node("TerrariumView")

	_test_1_legacy_frame(view)
	_test_2_g1_ripe_vs_depleted(view)
	_test_3_g2_ripe_vs_depleted_identical(view)
	_test_4_g2_regrow_remaining_zero_pixel_diff(view)
	_test_5_garden_panel_epistemic_honesty(view)
	_test_6_harvest_transition_without_local_timers(view)
	_test_7_missing_texture_fallback(view)

	main_inst.free()

	print("=== Garden Presentation Summary: %d passed, %d failed ===" % [_passes, _failures])
	if _failures > 0:
		quit(1)
	else:
		quit(0)


# 1. Legacy frame (no `garden` key): renders as before, no errors, no panel.
func _test_1_legacy_frame(view: Control) -> void:
	print("\n--- Test 1: Legacy frame (no garden key) ---")
	var state := _make_base_state(1.0)
	state["entities"] = [
		{
			"id": "berry_0",
			"shape": "circle",
			"color": "red",
			"size": 0.45,
			"position": {"x": 5.0, "y": 6.0},
		},
		{
			"id": "block_0",
			"shape": "square",
			"color": "green",
			"size": 0.50,
			"position": {"x": 8.0, "y": 6.0},
		},
	]
	view.update_world_state(state)
	_pump_view(view)

	var panel: Control = view.get_garden_panel()
	_assert(not view.has_garden(), "Legacy frame has_garden() is false")
	_assert(panel != null and not panel.visible, "Legacy frame hides garden_panel")
	_assert(view.get_plant_render_count() == 0, "Legacy frame renders 0 garden plants")

	var draw_recs: Array = view.get_entity_draw_records()
	_assert(draw_recs.size() == 2, "Legacy frame draws both loose entities normally")
	if draw_recs.size() == 2:
		_assert(str(draw_recs[0].get("render_path", "")) != "garden_plant", "Legacy entity 0 uses legacy draw path")
		_assert(str(draw_recs[1].get("render_path", "")) != "garden_plant", "Legacy entity 1 uses legacy draw path")


# 2. `g1` ripe vs depleted: renders differ (different sprite or fallback shape).
func _test_2_g1_ripe_vs_depleted(view: Control) -> void:
	print("\n--- Test 2: g1_visible ripe vs depleted ---")
	view.reset_presentation_sync()

	var frame_ripe := _make_garden_frame("g1_visible", true, [
		{"id": "garden_bush_0", "portions": 1, "capacity": 1, "ripe": true, "regrow_remaining": 0.0},
	], 1.0)
	view.update_world_state(frame_ripe)
	_pump_view(view)
	var rec_ripe: Dictionary = view.get_plant_render_record("garden_bush_0")
	var img_ripe: Image = view.render_plant_to_image("garden_bush_0", 256)

	view.reset_presentation_sync()
	var frame_dep := _make_garden_frame("g1_visible", true, [
		{"id": "garden_bush_0", "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 35.0},
	], 2.0)
	view.update_world_state(frame_dep)
	_pump_view(view)
	var rec_dep: Dictionary = view.get_plant_render_record("garden_bush_0")
	var img_dep: Image = view.render_plant_to_image("garden_bush_0", 256)

	_assert(str(rec_ripe.get("sprite", "")) == "garden/bush_ripe.png", "g1 ripe binds garden/bush_ripe.png")
	_assert(str(rec_dep.get("sprite", "")) == "garden/bush_depleted.png", "g1 depleted binds garden/bush_depleted.png")
	_assert(rec_ripe.get("sprite", "") != rec_dep.get("sprite", ""), "g1 ripe and depleted sprites differ")
	_assert(rec_ripe.get("fallback_shape", "") != rec_dep.get("fallback_shape", ""), "g1 ripe and depleted fallback shapes differ (circle vs square)")
	_assert(img_ripe.get_data() != img_dep.get_data(), "g1 ripe and depleted rendered RGBA pixel buffers differ")


# 3. `g2` ripe vs depleted: renders are IDENTICAL (same sprite, same modulate, same draw calls).
func _test_3_g2_ripe_vs_depleted_identical(view: Control) -> void:
	print("\n--- Test 3: g2_hidden ripe vs depleted are IDENTICAL ---")
	view.reset_presentation_sync()

	var frame_g2_ripe := _make_garden_frame("g2_hidden", false, [
		{"id": "garden_bush_0", "portions": 1, "capacity": 1, "ripe": true, "regrow_remaining": 0.0},
	], 1.0)
	view.update_world_state(frame_g2_ripe)
	_pump_view(view)
	var rec_g2_ripe: Dictionary = view.get_plant_render_record("garden_bush_0")
	var img_g2_ripe: Image = view.render_plant_to_image("garden_bush_0", 256)

	var frame_g2_dep := _make_garden_frame("g2_hidden", false, [
		{"id": "garden_bush_0", "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 35.0},
	], 2.0)
	view.update_world_state(frame_g2_dep)
	_pump_view(view)
	var rec_g2_dep: Dictionary = view.get_plant_render_record("garden_bush_0")
	var img_g2_dep: Image = view.render_plant_to_image("garden_bush_0", 256)

	_assert(str(rec_g2_ripe.get("sprite", "")) == "garden/bush_ripe.png", "g2 ripe binds garden/bush_ripe.png")
	_assert(str(rec_g2_dep.get("sprite", "")) == "garden/bush_ripe.png", "g2 depleted also binds garden/bush_ripe.png")
	_assert(rec_g2_ripe.get("sprite") == rec_g2_dep.get("sprite"), "g2 ripe and depleted use identical sprite")
	_assert(rec_g2_ripe.get("modulate") == rec_g2_dep.get("modulate"), "g2 ripe and depleted use identical modulate")
	_assert(rec_g2_ripe.get("spr_rect") == rec_g2_dep.get("spr_rect"), "g2 ripe and depleted use identical sprite rect")
	_assert(rec_g2_ripe.get("shadow_rx") == rec_g2_dep.get("shadow_rx") and rec_g2_ripe.get("shadow_ry") == rec_g2_dep.get("shadow_ry"), "g2 ripe and depleted use identical shadow geometry")
	_assert(var_to_str(rec_g2_ripe.get("draw_calls")) == var_to_str(rec_g2_dep.get("draw_calls")), "g2 ripe and depleted emit identical draw_calls")
	_assert(rec_g2_ripe == rec_g2_dep and var_to_str(rec_g2_ripe) == var_to_str(rec_g2_dep), "g2 ripe and depleted FULL render records are identical")
	_assert(img_g2_ripe.get_data() == img_g2_dep.get_data(), "g2 ripe and depleted produce byte-identical RGBA pixel output")


# 4. `regrow_remaining` decreasing across frames: changes zero pixels in `g2`.
func _test_4_g2_regrow_remaining_zero_pixel_diff(view: Control) -> void:
	print("\n--- Test 4: regrow_remaining decreasing across frames changes zero pixels in g2 ---")
	view.reset_presentation_sync()

	var regrow_steps := [35.0, 28.0, 17.5, 6.2, 0.4, 0.0]
	var baseline_bytes := PackedByteArray()
	var baseline_calls := ""
	var all_pixels_identical := true
	var all_calls_identical := true

	for i in range(regrow_steps.size()):
		var rem: float = regrow_steps[i]
		var portions: int = 1 if rem == 0.0 else 0
		var ripe: bool = portions >= 1
		var frame := _make_garden_frame("g2_hidden", false, [
			{"id": "garden_bush_0", "portions": portions, "capacity": 1, "ripe": ripe, "regrow_remaining": rem},
		], 10.0 + float(i))
		view.update_world_state(frame)
		_pump_view(view)
		var rec: Dictionary = view.get_plant_render_record("garden_bush_0")
		var img: Image = view.render_plant_to_image("garden_bush_0", 256)
		var cur_bytes: PackedByteArray = img.get_data()
		var cur_calls: String = var_to_str(rec.get("draw_calls"))
		if i == 0:
			baseline_bytes = cur_bytes
			baseline_calls = cur_calls
		else:
			if cur_bytes != baseline_bytes:
				all_pixels_identical = false
			if cur_calls != baseline_calls:
				all_calls_identical = false

	_assert(all_calls_identical, "regrow_remaining 35.0 -> 0.0 changes zero draw calls in g2_hidden")
	_assert(all_pixels_identical, "regrow_remaining 35.0 -> 0.0 changes zero pixels in g2_hidden")


# 5. `garden_panel.gd`: shows species, `portions/capacity`, and ripeness word in `g1`;
#    in `g2` shows species and 'state unknown to the creature' ONLY (no 'N/M' digit-ratio
#    token and none of the words ripe/empty/depleted/regrowing).
func _test_5_garden_panel_epistemic_honesty(view: Control) -> void:
	print("\n--- Test 5: garden_panel.gd epistemic honesty in g1 vs g2 ---")
	var panel: Control = view.get_garden_panel()
	_assert(panel != null, "garden_panel instance exists on TerrariumView")

	# g1_visible with ripe + depleted + regrowing bushes
	var frame_g1 := _make_garden_frame("g1_visible", true, [
		{"id": "garden_bush_0", "portions": 1, "capacity": 1, "ripe": true, "regrow_remaining": 0.0},
		{"id": "garden_bush_1", "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 35.0},
		{"id": "garden_bush_2", "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 14.0},
	], 1.0)
	view.update_world_state(frame_g1)
	_pump_view(view)

	var text_g1: String = panel.get_rendered_text().to_lower()
	_assert(panel.visible, "garden_panel is visible in g1_visible")
	_assert(panel.position.x >= 320.0 and panel.position.x + panel.custom_minimum_size.x <= 1208.0, "garden_panel position avoids left HUD column and right supplies shelf")
	_assert(text_g1.contains("berry_bush"), "garden_panel shows species in g1_visible")
	_assert(text_g1.contains("regrowth 35s"), "garden_panel shows regrowth interval read from frame in g1_visible")
	_assert(text_g1.contains("1/1") and text_g1.contains("0/1"), "garden_panel shows portions/capacity in g1_visible")
	_assert(text_g1.contains("ripe"), "garden_panel shows 'ripe' in g1_visible when ripe")
	_assert(text_g1.contains("depleted"), "garden_panel shows 'depleted' in g1_visible when newly depleted")
	_assert(text_g1.contains("regrowing"), "garden_panel shows 'regrowing' in g1_visible during partial regrow")

	# g2_hidden with ripe + depleted + regrowing bushes
	var frame_g2 := _make_garden_frame("g2_hidden", false, [
		{"id": "garden_bush_0", "portions": 1, "capacity": 1, "ripe": true, "regrow_remaining": 0.0},
		{"id": "garden_bush_1", "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 35.0},
		{"id": "garden_bush_2", "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 14.0},
	], 2.0)
	view.update_world_state(frame_g2)
	_pump_view(view)

	var raw_text_g2: String = panel.get_rendered_text()
	var text_g2: String = raw_text_g2.to_lower()
	var ratio_regex := RegEx.new()
	ratio_regex.compile("\\d+\\s*/\\s*\\d+")
	_assert(panel.visible, "garden_panel is visible in g2_hidden")
	_assert(text_g2.contains("berry_bush"), "garden_panel shows species in g2_hidden")
	_assert(text_g2.contains("state unknown to the creature"), "garden_panel states 'state unknown to the creature' in g2_hidden")
	_assert(ratio_regex.search(text_g2) == null, "garden_panel contains no 'N/M' digit-ratio token in g2_hidden")
	_assert(not text_g2.contains("ripe"), "garden_panel never contains 'ripe' in g2_hidden")
	_assert(not text_g2.contains("empty"), "garden_panel never contains 'empty' in g2_hidden")
	_assert(not text_g2.contains("depleted"), "garden_panel never contains 'depleted' in g2_hidden")
	_assert(not text_g2.contains("regrowing"), "garden_panel never contains 'regrowing' in g2_hidden")


# 6. Harvest event: transitions plant through `ripe -> depleting -> depleted` without local timer counting.
func _test_6_harvest_transition_without_local_timers(view: Control) -> void:
	print("\n--- Test 6: Harvest transition ripe -> depleting -> depleted -> regrowing -> ready ---")
	view.reset_presentation_sync()

	# Frame 1: bush is ripe (portions = 1)
	var f1 := _make_garden_frame("g1_visible", true, [
		{"id": "garden_bush_0", "portions": 1, "capacity": 1, "ripe": true, "regrow_remaining": 0.0},
	], 1.0)
	view.update_world_state(f1)
	_pump_view(view)
	_assert(view.get_plant_visual_state("garden_bush_0") == "ripe", "Initial state is 'ripe'")

	# Pumping local frames without a server update must NOT advance state
	for _i in range(10):
		_pump_view(view)
	_assert(view.get_plant_visual_state("garden_bush_0") == "ripe", "Local _process frames never mutate state without server frame")

	# Frame 2: harvest occurs on server (portions drops 1 -> 0, regrow_remaining = 35.0)
	var f2 := _make_garden_frame("g1_visible", true, [
		{"id": "garden_bush_0", "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 35.0},
	], 1.2)
	view.update_world_state(f2)
	_pump_view(view)
	_assert(view.get_plant_visual_state("garden_bush_0") == "depleting", "Server harvest transitions plant from 'ripe' to 'depleting'")

	# Pumping local frames without a new server frame keeps it in 'depleting' (no local timer counting)
	for _i in range(5):
		_pump_view(view)
	_assert(view.get_plant_visual_state("garden_bush_0") == "depleting", "No local frame counter advances 'depleting' without server frame")

	# Frame 3: next server frame arrives with portions = 0
	var f3 := _make_garden_frame("g1_visible", true, [
		{"id": "garden_bush_0", "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 35.0},
	], 1.4)
	view.update_world_state(f3)
	_pump_view(view)
	_assert(view.get_plant_visual_state("garden_bush_0") == "depleted", "Subsequent server frame transitions 'depleting' to 'depleted'")

	# Frame 4: server frame mid-regrow (0 < regrow_remaining < 35.0)
	var f4 := _make_garden_frame("g1_visible", true, [
		{"id": "garden_bush_0", "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 18.0},
	], 18.4)
	view.update_world_state(f4)
	_pump_view(view)
	_assert(view.get_plant_visual_state("garden_bush_0") == "regrowing", "Server frame with 0 < regrow_remaining < 35 transitions to 'regrowing'")

	# Frame 5: server frame regrow complete (portions rises 0 -> 1)
	var f5 := _make_garden_frame("g1_visible", true, [
		{"id": "garden_bush_0", "portions": 1, "capacity": 1, "ripe": true, "regrow_remaining": 0.0},
	], 36.4)
	view.update_world_state(f5)
	_pump_view(view)
	_assert(view.get_plant_visual_state("garden_bush_0") == "ready", "Server frame restoring portions 0 -> 1 transitions to 'ready'")

	# Frame 6: steady ripe frame
	var f6 := _make_garden_frame("g1_visible", true, [
		{"id": "garden_bush_0", "portions": 1, "capacity": 1, "ripe": true, "regrow_remaining": 0.0},
	], 36.6)
	view.update_world_state(f6)
	_pump_view(view)
	_assert(view.get_plant_visual_state("garden_bush_0") == "ripe", "Subsequent steady frame settles 'ready' -> 'ripe'")

	var hist: Array = view.get_plant_state_history("garden_bush_0")
	_assert(
		hist == ["ripe", "depleting", "depleted", "regrowing", "ready", "ripe"],
		"Full state history matches ripe -> depleting -> depleted -> regrowing -> ready -> ripe (got %s)" % [str(hist)]
	)

	# Verify missing regrowth_seconds (older server frame) falls back to showing no progress ('depleted')
	view.reset_presentation_sync()
	var f_legacy_srv := _make_garden_frame("g1_visible", true, [
		{"id": "garden_bush_0", "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 18.0, "omit_regrowth_seconds": true},
	], 40.0)
	view.update_world_state(f_legacy_srv)
	_pump_view(view)
	var panel: Control = view.get_garden_panel()
	_assert(view.get_plant_visual_state("garden_bush_0") == "depleted", "Missing regrowth_seconds falls back to 'depleted' rather than inventing an interval")
	_assert(not panel.get_rendered_text().to_lower().contains("regrowing"), "Panel shows no regrowing progress when regrowth_seconds is missing")


# 7. Missing texture fallback: if `bush_*.png` is missing, falls back to the existing
#    `COLOR_ENT_GREEN` polygon path without crashing.
func _test_7_missing_texture_fallback(view: Control) -> void:
	print("\n--- Test 7: Missing texture fallback to COLOR_ENT_GREEN polygon ---")
	view.reset_presentation_sync()
	view.set_missing_art_simulation("garden/bush_ripe.png", true)
	view.set_missing_art_simulation("garden/bush_depleted.png", true)
	view.set_missing_art_simulation("garden/bush_regrowing.png", true)

	var frame := _make_garden_frame("g1_visible", true, [
		{"id": "garden_bush_0", "portions": 1, "capacity": 1, "ripe": true, "regrow_remaining": 0.0},
		{"id": "garden_bush_1", "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 35.0},
	], 1.0)
	view.update_world_state(frame)
	_pump_view(view)

	var rec0: Dictionary = view.get_plant_render_record("garden_bush_0")
	var rec1: Dictionary = view.get_plant_render_record("garden_bush_1")
	_assert(bool(rec0.get("used_fallback", false)), "Missing bush_ripe.png triggers fallback path cleanly")
	_assert(bool(rec1.get("used_fallback", false)), "Missing bush_depleted.png triggers fallback path cleanly")
	_assert(rec0.get("fallback_color") == view.COLOR_ENT_GREEN, "Fallback uses COLOR_ENT_GREEN")
	_assert(str(rec0.get("fallback_shape", "")) == "circle", "Ripe fallback in g1 uses circle polygon")
	_assert(str(rec1.get("fallback_shape", "")) == "square", "Depleted fallback in g1 uses square polygon")

	# Restore textures
	view.set_missing_art_simulation("garden/bush_ripe.png", false)
	view.set_missing_art_simulation("garden/bush_depleted.png", false)
	view.set_missing_art_simulation("garden/bush_regrowing.png", false)
