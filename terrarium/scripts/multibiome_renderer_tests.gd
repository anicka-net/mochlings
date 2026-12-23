extends SceneTree

# WS-C headless validator: multi-biome renderer, camera right-edge clearance,
# biome quick-jump strip, Talk chip dedupe and FamilyUI bottom clamping.
# Run with: godot --headless --path terrarium -s res://scripts/multibiome_renderer_tests.gd

var _fail_count: int = 0
var _pass_count: int = 0


func _record_failure(msg: String) -> void:
	_fail_count += 1
	printerr("[FAIL] ", msg)


func _assert(condition: bool, message: String) -> void:
	if condition:
		_pass_count += 1
	else:
		_record_failure(message)


func _init() -> void:
	call_deferred("_run_all_tests")


func _run_all_tests() -> void:
	print("====================================================================")
	print(" MULTI-BIOME RENDERER, CAMERA CLEARANCE & UI POLISH VALIDATOR (WS-C)")
	print("====================================================================")

	# A headless window starts at 64x64 and ignores the first size request, so
	# the rect must be set twice before the scene is added.
	root.size = Vector2i(1280, 800)
	for _i in range(2):
		await process_frame
	root.size = Vector2i(1280, 800)
	for _i in range(2):
		await process_frame

	var main_scene: PackedScene = load("res://scenes/main.tscn")
	if not main_scene:
		_record_failure("Could not load res://scenes/main.tscn")
		_finish()
		return
	var main: Node = main_scene.instantiate()
	root.add_child(main)
	for _i in range(3):
		await process_frame

	var terr = main.get_node_or_null("TerrariumView")
	if terr == null:
		_record_failure("TerrariumView node not found")
		_finish()
		return
	if "botanical_ui_active" in terr:
		terr.botanical_ui_active = false

	var state := _make_multibiome_state()
	main._on_world_state_updated(state)
	for _i in range(3):
		await process_frame

	await _test_multibiome_accepted_cleanly(main, terr, state)
	await _test_camera_right_edge_clearance(terr)
	await _test_biome_quick_jump_strip(main, terr)
	await _test_talk_chips_dedupe()
	await _test_family_ui_above_talk_bar(main)
	await _test_environment_scrolling(terr)
	await _test_legacy_profiles_unchanged(main, terr)

	main.queue_free()
	_finish()


func _finish() -> void:
	print("--------------------------------------------------------------------")
	print(" Checks passed: ", _pass_count, " | Failures: ", _fail_count)
	if _fail_count == 0:
		print("[ALL PASS] MULTI-BIOME RENDERER & UI POLISH VALIDATOR")
		quit(0)
	else:
		printerr("[VALIDATOR FAILED] with ", _fail_count, " failures")
		quit(1)


func _make_multibiome_state() -> Dictionary:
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
		{"id": "greenhouse_floor", "zone_id": "nest_nook", "level": 0, "is_ramp": false,
			"x_start": 0.0, "x_end": 15.0, "y_start": 12.5, "y_end": 12.5},
		{"id": "meadow_floor", "zone_id": "main_floor", "level": 0, "is_ramp": false,
			"x_start": 15.0, "x_end": 30.0, "y_start": 12.5, "y_end": 12.5},
		{"id": "forest_floor", "zone_id": "alcove", "level": 0, "is_ramp": false,
			"x_start": 30.0, "x_end": 45.0, "y_start": 12.8, "y_end": 12.8},
		{"id": "beach_floor", "zone_id": "garden", "level": 0, "is_ramp": false,
			"x_start": 45.0, "x_end": 60.0, "y_start": 12.2, "y_end": 12.2},
		{"id": "forest_lookout", "zone_id": "lookout", "level": 1, "is_ramp": false,
			"x_start": 33.0, "x_end": 42.0, "y_start": 7.6, "y_end": 7.6},
		{"id": "forest_ramp", "zone_id": "bridge", "level": 1, "is_ramp": true,
			"x_start": 36.0, "x_end": 39.0, "y_start": 7.6, "y_end": 12.8},
	]}
	# Park the primary Mochling on the beach's eastern end for the camera checks.
	state["presentation_sync"] = true
	var mochlings = state.get("mochlings", [])
	if mochlings is Array and not (mochlings as Array).is_empty():
		var primary: Dictionary = (mochlings as Array)[0]
		if primary.has("state"):
			primary["state"]["position"] = {"x": 57.5, "y": 11.0}
	return state


# --- Test 1: multi_biome profile is accepted cleanly, no script errors ------

func _test_multibiome_accepted_cleanly(main: Node, terr, state: Dictionary) -> void:
	print("[RUN] Test 1: multi_biome (60m x 14m, 4 zones) accepted cleanly...")
	_assert(terr.habitat_profile == "multi_biome", "habitat_profile must be stored as multi_biome")
	_assert(terr.world_bounds == Vector2(60.0, 14.0), "world_bounds must be 60m x 14m, got %s" % str(terr.world_bounds))
	_assert(terr._is_layered_profile(), "multi_biome must be treated as a layered side-view habitat")
	_assert(terr._is_biome_dressed_world(), "multi_biome must receive biome dressing")
	_assert(terr.is_biome_strip_active(), "multi_biome must show the biome quick-jump strip")
	_assert(terr.get_biome_labels() == ["Nest", "Meadow", "Forest", "Beach"],
		"biome strip labels must be Nest / Meadow / Forest / Beach")

	# The full drawing pipeline ran across the awaited frames (queue_redraw is
	# driven every _process tick); the world state must remain consistent.
	var rig = terr.get_active_mochling_view()
	_assert(rig != null, "an active Mochling rig must exist after the population frame")
	if rig != null:
		_assert(absf(rig.presented_sim_pos.x - 57.5) < 0.01,
			"primary Mochling must present at x=57.5m (got %.2f)" % rig.presented_sim_pos.x)

	# Coordinate transforms stay exact in the 60m world.
	for p in [Vector2(0.0, 0.0), Vector2(7.5, 3.2), Vector2(57.5, 11.0), Vector2(59.9, 13.9)]:
		var back: Vector2 = terr.screen_to_sim(terr.sim_to_screen(p))
		_assert(back.distance_to(p) < 1e-4, "coordinate roundtrip must stay exact at %s" % str(p))

	# Follow camera keeps its layered side-view metrics.
	terr.camera_mode = "follow"
	terr._snap_camera = true
	terr._process(0.016)
	_assert(terr.meter_to_pixels == 85.0, "layered follow camera must use 85 px/m, got %.1f" % terr.meter_to_pixels)
	print("  [PASS] multi_biome world accepted; camera/topology pipeline live.")


# --- Test 2: right-hand camera clearance past the supplies shelf ------------

func _test_camera_right_edge_clearance(terr) -> void:
	print("[RUN] Test 2: right-hand camera clearance past the supplies shelf...")
	var vp: Vector2 = terr.get_viewport_rect().size
	terr.camera_mode = "manual"
	terr._process(0.016)
	terr.terrarium_origin = Vector2(320.0, 28.0)
	terr.meter_to_pixels = 85.0

	# The clamp must reserve shelf_size.x + 24 px beyond the old bound.
	var expected_max: float = 320.0 + 60.0 * 85.0 - vp.x + terr.shelf_size.x + 24.0
	terr.target_camera_scroll_x = 1.0e9
	terr._clamp_manual_scroll()
	_assert(absf(terr.target_camera_scroll_x - expected_max) < 0.01,
		"manual max_scroll_x must include shelf clearance: expected %.1f, got %.1f" % [expected_max, terr.target_camera_scroll_x])

	# At maximum eastern scroll, a Mochling at x=57.5m must render strictly
	# left of the shelf panel.
	terr.camera_scroll_x = terr.target_camera_scroll_x
	var moch_x: float = terr.sim_to_screen(Vector2(57.5, 11.0)).x
	_assert(moch_x < terr.shelf_origin.x - 1.0,
		"Mochling at 57.5m must render left of shelf_origin.x at max scroll (screen %.1f vs shelf %.1f)" % [moch_x, terr.shelf_origin.x])

	# Follow mode clamps with the same clearance.
	terr.camera_mode = "follow"
	terr._snap_camera = true
	terr._process(0.016)
	terr._process(0.016)
	var follow_x: float = terr.sim_to_screen(Vector2(57.5, 11.0)).x
	_assert(follow_x < terr.shelf_origin.x - 1.0,
		"follow camera must also clear the shelf for a Mochling at 57.5m (screen %.1f vs shelf %.1f)" % [follow_x, terr.shelf_origin.x])
	_assert(terr.target_camera_scroll_x <= expected_max + 0.01,
		"follow-mode target scroll must respect the padded max_scroll_x")

	# The _process-time manual clamp uses the same padded bound.
	terr.camera_mode = "manual"
	terr.target_camera_scroll_x = 1.0e9
	terr._process(0.016)
	_assert(absf(terr.target_camera_scroll_x - expected_max) < 0.01,
		"_process manual clamp must include shelf clearance: expected %.1f, got %.1f" % [expected_max, terr.target_camera_scroll_x])
	print("  [PASS] eastern end scrolls fully clear of the shelf (max scroll %.1f px)." % expected_max)


# --- Test 3: biome quick-jump strip -------------------------------------------

func _test_biome_quick_jump_strip(main: Node, terr) -> void:
	print("[RUN] Test 3: biome quick-jump strip placement, click-to-pan, Z follow...")
	var vp: Vector2 = terr.get_viewport_rect().size
	var bar: Rect2 = terr.get_biome_strip_rect()
	_assert(bar.has_area(), "biome strip must have a visible rect in a multi_biome world")
	if not bar.has_area():
		return
	_assert(bar.position.y >= 28.0, "strip must sit below the TopBar (y >= 28), got y=%.1f" % bar.position.y)
	_assert(bar.end.y <= vp.y - 118.0, "strip must stay above the bottom Talk strip (y <= %.1f)" % (vp.y - 118.0))
	_assert(bar.end.x < terr.shelf_origin.x, "strip must end left of the supplies shelf")
	_assert(absf(bar.get_center().x - vp.x * 0.5) < 1.0, "strip must be centered horizontally")

	# Clicking a segment pans the manual camera; no world command is emitted.
	var recorded_cmds: Array = []
	var record_cmd := func(cmd: Dictionary): recorded_cmds.append(cmd)
	terr.command_requested.connect(record_cmd)

	var seg_w: float = terr.BIOME_STRIP_SEG_W
	var pad: float = terr.BIOME_STRIP_PAD
	var meadow_center := Vector2(bar.position.x + pad + seg_w * 1.0 + seg_w * 0.5, bar.get_center().y)
	var click := InputEventMouseButton.new()
	click.button_index = MOUSE_BUTTON_LEFT
	click.pressed = true
	click.position = meadow_center
	terr._handle_input_event(click)
	_assert(terr.camera_mode == "manual", "strip click must switch to manual camera")
	var expected_meadow_scroll: float = 320.0 + 22.5 * 85.0 - vp.x * 0.5
	_assert(absf(terr.target_camera_scroll_x - expected_meadow_scroll) < 0.01,
		"Meadow click must target its x midpoint (expected scroll %.1f, got %.1f)" % [expected_meadow_scroll, terr.target_camera_scroll_x])
	_assert(recorded_cmds.is_empty(), "biome strip click must not emit world commands, got: %s" % str(recorded_cmds))

	# jump_to_biome_index centers the Beach (x mid 52.5m).
	terr.jump_to_biome_index(3)
	var expected_beach_scroll: float = 320.0 + 52.5 * 85.0 - vp.x * 0.5
	_assert(absf(terr.target_camera_scroll_x - expected_beach_scroll) < 0.01,
		"Beach jump must center on x=52.5m (expected scroll %.1f, got %.1f)" % [expected_beach_scroll, terr.target_camera_scroll_x])

	# The pan glides smoothly toward the target instead of snapping once.
	var scroll_before: float = terr.camera_scroll_x
	for _i in range(3):
		terr._process(0.05)
	_assert(absf(terr.camera_scroll_x - terr.target_camera_scroll_x) < absf(scroll_before - terr.target_camera_scroll_x),
		"manual camera must glide toward the biome target")
	for _i in range(40):
		terr._process(0.05)
	_assert(absf(terr.camera_scroll_x - terr.target_camera_scroll_x) < 0.5,
		"camera must arrive at the biome target (scroll %.1f vs target %.1f)" % [terr.camera_scroll_x, terr.target_camera_scroll_x])
	var centered_sim_x: float = terr.screen_to_sim(Vector2(vp.x * 0.5, 0.0)).x
	_assert(absf(centered_sim_x - 52.5) < 0.05,
		"screen center must sit at the Beach midpoint x=52.5m (got %.2f)" % centered_sim_x)

	# Z returns to follow mode as usual.
	var k_z := InputEventKey.new()
	k_z.keycode = KEY_Z
	k_z.pressed = true
	terr._unhandled_input(k_z)
	_assert(terr.camera_mode == "follow", "Z must return the camera to follow mode from a biome jump")

	terr.command_requested.disconnect(record_cmd)
	print("  [PASS] strip placement, one-click biome pan and Z restore verified.")


# --- Test 4: TALK_CHIPS dedupe -------------------------------------------------

func _chip_similarity(a: String, b: String) -> float:
	var wa := {}
	for w in a.to_lower().replace("?", "").split(" ", false):
		wa[w] = true
	var wb := {}
	for w in b.to_lower().replace("?", "").split(" ", false):
		wb[w] = true
	var shared: int = 0
	for w in wa.keys():
		if wb.has(w):
			shared += 1
	var union: int = wa.size() + wb.size() - shared
	return float(shared) / maxf(1.0, float(union))


func _test_talk_chips_dedupe() -> void:
	print("[RUN] Test 4: TALK_CHIPS hold 4 crisp, non-duplicate prompts...")
	var ui_script: Script = load("res://scripts/ui_controller.gd")
	var chips: Array = ui_script.TALK_CHIPS
	_assert(chips.size() == 4, "TALK_CHIPS must hold exactly 4 chips, got %d" % chips.size())
	var expected := ["Are you hungry?", "What do you see?", "Want to play?", "Did that work?"]
	for chip in expected:
		_assert(chip in chips, "TALK_CHIPS must contain '%s'" % chip)
	for i in range(chips.size()):
		for j in range(i + 1, chips.size()):
			var sim := _chip_similarity(str(chips[i]), str(chips[j]))
			_assert(sim < 0.5, "TALK_CHIPS entries '%s' and '%s' are near-duplicates (similarity %.2f)" % [chips[i], chips[j], sim])
			_assert(str(chips[i]).length() <= 20, "TALK_CHIP '%s' must stay short enough to fit the chip row" % chips[i])
	print("  [PASS] TALK_CHIPS: 4 chips, no near-duplicates.")


# --- Test 5: FamilyUI stays above the open Talk bar at 1280x800 ---------------

func _test_family_ui_above_talk_bar(main: Node) -> void:
	print("[RUN] Test 5: FamilyUI clamps above the Talk bar strip at 1280x800...")
	var vp_y := 800.0
	var limit := vp_y - 118.0

	# Standalone instance: forced low placement must clamp above the limit.
	var fam = load("res://scripts/family_ui.gd").new()
	root.add_child(fam)
	await process_frame
	fam.position = Vector2(16.0, vp_y - 100.0)
	fam.size = Vector2(280.0, 220.0)
	await process_frame
	var bottom: float = fam.position.y + fam.size.y
	_assert(bottom <= limit + 0.01,
		"FamilyUI forced low must clamp its bottom above %.1f (got %.1f)" % [limit, bottom])

	# With room again, the clamp must not shrink a comfortably placed panel.
	var fam2 = load("res://scripts/family_ui.gd").new()
	root.add_child(fam2)
	await process_frame
	fam2.position = Vector2(16.0, 300.0)
	fam2.size = Vector2(280.0, 220.0)
	await process_frame
	_assert(fam2.size.y >= 220.0 - 0.01,
		"a comfortably placed FamilyUI must keep its natural height (got %.1f)" % fam2.size.y)
	_assert(fam2.position.y == 300.0, "a comfortably placed FamilyUI must not be shifted")
	fam.free()
	fam2.free()

	# Real pipeline: main repositions the panel every frame; whatever the
	# care stack does, the FamilyUI bottom must stay above the Talk strip.
	var main_fam = main.get_node_or_null("FamilyUI")
	if main_fam == null:
		main_fam = main.get("_family_ui")
	if main_fam == null:
		_record_failure("FamilyUI not found in the main scene")
		return
	var care_card = main.get("_care_card")
	if care_card is Control:
		care_card.visible = true
		care_card.position.y = 700.0
	await process_frame
	await process_frame
	var main_bottom: float = main_fam.position.y + main_fam.size.y
	_assert(main_bottom <= limit + 0.01,
		"main-scene FamilyUI must stay above the Talk strip even with a deep care stack (bottom %.1f > %.1f)" % [main_bottom, limit])
	print("  [PASS] FamilyUI never tucks behind the open Talk bar (limit %.1f)." % limit)


# --- Test 6: 36m layered greenhouse and flat_debug stay intact -----------------

func _test_legacy_profiles_unchanged(main: Node, terr) -> void:
	print("[RUN] Test 6: layered_habitat (36m) and flat_debug look unchanged...")
	var fixture_text := FileAccess.get_file_as_string("res://fixtures/population_state.json")
	var base: Dictionary = JSON.parse_string(fixture_text)

	var layered := base.duplicate(true)
	layered["habitat_profile"] = "layered_habitat"
	layered["bounds"] = {"width": 36.0, "height": 14.0}
	main._on_world_state_updated(layered)
	await process_frame
	await process_frame
	_assert(terr._is_layered_profile(), "layered_habitat must remain a layered profile")
	_assert(not terr._is_biome_dressed_world(), "the 36m greenhouse world must NOT receive biome dressing")
	_assert(not terr.is_biome_strip_active(), "the 36m greenhouse world must not show the biome strip")

	var flat := base.duplicate(true)
	flat["habitat_profile"] = "flat_debug"
	flat["bounds"] = {"width": 16.0, "height": 12.0}
	main._on_world_state_updated(flat)
	await process_frame
	await process_frame
	_assert(not terr._is_layered_profile(), "flat_debug must remain a flat profile")
	_assert(not terr.is_biome_strip_active(), "flat_debug must not show the biome strip")

	# A wide (>= 50m) layered world with the four biome zone ids does get the
	# dressing and the strip; a 36m world never does.
	var wide := layered.duplicate(true)
	wide["bounds"] = {"width": 60.0, "height": 14.0}
	wide["zones"] = [
		{"id": "greenhouse", "x_start": 0.0, "x_end": 15.0},
		{"id": "meadow", "x_start": 15.0, "x_end": 30.0},
		{"id": "forest", "x_start": 30.0, "x_end": 45.0},
		{"id": "beach", "x_start": 45.0, "x_end": 60.0},
	]
	main._on_world_state_updated(wide)
	await process_frame
	await process_frame
	_assert(terr._is_biome_dressed_world(), "a >= 50m layered world must receive biome dressing")
	_assert(terr.is_biome_strip_active(), "biome zone ids must activate the quick-jump strip")
	print("  [PASS] 36m greenhouse and flat_debug behavior preserved.")


# --- Test 7: wheel, trackpad, left-drag background, and WASD scrolling --------

func _test_environment_scrolling(terr) -> void:
	print("[RUN] Test 7: wheel, trackpad gesture, left-drag background & WASD scrolling...")
	var recorded_cmds: Array = []
	var record_cmd := func(cmd: Dictionary): recorded_cmds.append(cmd)
	terr.command_requested.connect(record_cmd)

	# Start in manual mode near the middle so we can scroll both directions.
	terr.camera_mode = "manual"
	terr.terrarium_origin = Vector2(320.0, 28.0)
	terr.meter_to_pixels = 85.0
	terr.target_camera_scroll_x = 1200.0
	terr.camera_scroll_x = 1200.0
	terr.target_camera_scroll_y = 120.0
	terr.camera_scroll_y = 120.0

	# 1. Mouse wheel down scrolls right; wheel up scrolls left.
	var wheel_down := InputEventMouseButton.new()
	wheel_down.button_index = MOUSE_BUTTON_WHEEL_DOWN
	wheel_down.pressed = true
	wheel_down.position = Vector2(500.0, 300.0)
	terr._handle_input_event(wheel_down)
	_assert(terr.target_camera_scroll_x > 1250.0,
		"wheel down must scroll right (got %.1f)" % terr.target_camera_scroll_x)

	var after_down: float = terr.target_camera_scroll_x
	var wheel_up := InputEventMouseButton.new()
	wheel_up.button_index = MOUSE_BUTTON_WHEEL_UP
	wheel_up.pressed = true
	wheel_up.position = Vector2(500.0, 300.0)
	terr._handle_input_event(wheel_up)
	_assert(terr.target_camera_scroll_x < after_down - 50.0,
		"wheel up must scroll left (got %.1f vs %.1f)" % [terr.target_camera_scroll_x, after_down])

	# 2. Shift + wheel scrolls vertically without shifting x.
	var x_before_shift: float = terr.target_camera_scroll_x
	var y_before_shift: float = terr.target_camera_scroll_y
	var shift_wheel := InputEventMouseButton.new()
	shift_wheel.button_index = MOUSE_BUTTON_WHEEL_DOWN
	shift_wheel.shift_pressed = true
	shift_wheel.pressed = true
	shift_wheel.position = Vector2(500.0, 300.0)
	terr._handle_input_event(shift_wheel)
	_assert(absf(terr.target_camera_scroll_x - x_before_shift) < 0.01,
		"Shift+wheel must not change horizontal scroll")
	_assert(terr.target_camera_scroll_y > y_before_shift + 40.0,
		"Shift+wheel down must scroll vertically (got %.1f vs %.1f)" % [terr.target_camera_scroll_y, y_before_shift])

	# 3. Trackpad two-finger pan gesture scrolls smoothly.
	var x_before_gesture: float = terr.target_camera_scroll_x
	var gesture := InputEventPanGesture.new()
	gesture.position = Vector2(500.0, 300.0)
	gesture.delta = Vector2(2.5, 0.0)
	terr._handle_input_event(gesture)
	_assert(terr.target_camera_scroll_x > x_before_gesture + 80.0,
		"InputEventPanGesture must pan horizontally (got %.1f vs %.1f)" % [terr.target_camera_scroll_x, x_before_gesture])

	# 4. Left-click drag on empty sky background pans camera and emits no commands.
	terr.camera_scroll_x = terr.target_camera_scroll_x
	terr.camera_scroll_y = terr.target_camera_scroll_y
	var scroll_before_drag: float = terr.camera_scroll_x
	var lmb_down := InputEventMouseButton.new()
	lmb_down.button_index = MOUSE_BUTTON_LEFT
	lmb_down.pressed = true
	lmb_down.position = Vector2(500.0, 120.0)
	terr._handle_input_event(lmb_down)
	_assert(terr.is_panning_camera, "left-click on empty background must start camera pan")

	var lmb_drag := InputEventMouseMotion.new()
	lmb_drag.position = Vector2(360.0, 120.0)
	terr._handle_input_event(lmb_drag)
	_assert(absf(terr.camera_scroll_x - (scroll_before_drag + 140.0)) < 1.0,
		"dragging left by 140px must pan camera right by 140px (got %.1f vs %.1f)" % [terr.camera_scroll_x, scroll_before_drag + 140.0])

	var lmb_up := InputEventMouseButton.new()
	lmb_up.button_index = MOUSE_BUTTON_LEFT
	lmb_up.pressed = false
	lmb_up.position = Vector2(360.0, 120.0)
	terr._handle_input_event(lmb_up)
	_assert(not terr.is_panning_camera, "left-mouse release must end background pan")

	# 5. WASD keys pan camera; Ctrl+S must NOT pan.
	var x_before_d: float = terr.target_camera_scroll_x
	var key_d := InputEventKey.new()
	key_d.keycode = KEY_D
	key_d.pressed = true
	_assert(terr._apply_arrow_pan(key_d), "D key must pan right")
	_assert(terr.target_camera_scroll_x > x_before_d + 30.0, "D key must increase scroll_x")

	var key_ctrl_s := InputEventKey.new()
	key_ctrl_s.keycode = KEY_S
	key_ctrl_s.ctrl_pressed = true
	key_ctrl_s.pressed = true
	_assert(not terr._apply_arrow_pan(key_ctrl_s), "Ctrl+S must never be hijacked by camera pan")

	_assert(recorded_cmds.is_empty(),
		"environment scrolling must never emit world commands, got: %s" % str(recorded_cmds))
	terr.command_requested.disconnect(record_cmd)
	print("  [PASS] wheel, Shift+wheel, trackpad pan, left-drag background, and WASD verified.")
