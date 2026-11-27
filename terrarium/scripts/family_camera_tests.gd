extends SceneTree

# Narrow SceneTree validator for:
# 1. Pairing ceremony & birth visual states:
#    - Ceremony active with duration_seconds, progress, ceremony:bool
#    - Bounded emergence cue on recent authoritative birth event (sim_time)
#    - Clearing stale effects on legacy/reset/no-family snapshots
# 2. Free camera & manual panning:
#    - Middle mouse drag switches to manual mode
#    - Arrow keys pan camera when not editing text
#    - Arrow keys (and their held-key echoes) still pan after a real button click
#      holds keyboard focus, without moving UI focus
#    - Clamps to habitat bounds on both axes
#    - Selection switch updates inspectors without recentering manual camera
#    - Z resumes follow mode
#    - Manual pan emits zero world interaction / pointer commands
#    - Screen-to-sim / sim-to-screen coordinate roundtrip remains exact

func _fail(msg: String) -> void:
	printerr("[FAIL] ", msg)
	quit(1)

func _init() -> void:
	print("====================================================================")
	print(" PAIRING VISUALS & FREE CAMERA VALIDATOR")
	print("====================================================================")

	var main_scene = load("res://scenes/main.tscn")
	if not main_scene:
		_fail("Could not load res://scenes/main.tscn")
		return

	var main = main_scene.instantiate()
	root.add_child(main)
	await process_frame

	var terr = main.get_node("TerrariumView")
	if not terr:
		_fail("TerrariumView missing")
		return

	# Load population fixture
	var fixture_text = FileAccess.get_file_as_string("res://fixtures/population_state.json")
	var fixture_data = JSON.parse_string(fixture_text)
	if not (fixture_data is Dictionary):
		_fail("Fixture parse failed")
		return

	# -------------------------------------------------------------
	# TEST 1: Pairing Ceremony Visual State & Reset Clearing
	# -------------------------------------------------------------
	print("[RUN] Test 1: Pairing Ceremony Visual State & Reset Clearing...")
	var state_ceremony = fixture_data.duplicate(true)
	state_ceremony["habitat_profile"] = "layered_habitat"
	state_ceremony["family"] = {
		"cap": 3,
		"count": 2,
		"pending_birth": {
			"id": "birth-1",
			"parent_ids": ["mochi-1", "mochi-2"],
			"duration_seconds": 8.0,
			"seconds_remaining": 4.0,
			"progress": 0.5,
			"ceremony": true
		},
		"events": [],
		"pairs": []
	}

	main._on_world_state_updated(state_ceremony)
	await process_frame

	if not terr.ceremony_active:
		_fail("Ceremony should be active when ceremony=true and pending_birth present")
		return
	if terr.ceremony_progress != 0.5:
		_fail("Ceremony progress mismatch: expected 0.5, got %f" % terr.ceremony_progress)
		return
	if terr.ceremony_parents.size() != 2 or terr.ceremony_parents[0] != "mochi-1":
		_fail("Ceremony parents mismatch: %s" % str(terr.ceremony_parents))
		return

	# Legacy snapshot or absent family clears ritual overlays
	var state_legacy = fixture_data.duplicate(true)
	state_legacy.erase("family")
	main._on_world_state_updated(state_legacy)
	await process_frame

	if terr.ceremony_active:
		_fail("Legacy snapshot should clear ceremony_active")
		return
	if not terr.ceremony_parents.is_empty():
		_fail("Legacy snapshot should clear ceremony_parents")
		return

	# Test reset clears overlays
	main._on_world_state_updated(state_ceremony)
	await process_frame
	if not terr.ceremony_active:
		_fail("Failed to re-arm ceremony")
		return
	terr.reset_presentation_sync()
	if terr.ceremony_active:
		_fail("reset_presentation_sync should clear ceremony_active")
		return
	print("  [PASS] Pairing ceremony state tracking and clean reset clearing.")

	# -------------------------------------------------------------
	# TEST 2: Authoritative Birth Event & Sim-Time Bounded Cue
	# -------------------------------------------------------------
	print("[RUN] Test 2: Bounded Birth Cue...")
	var state_birth = fixture_data.duplicate(true)
	state_birth["sim_time"] = 10.0
	state_birth["family"] = {
		"cap": 3,
		"count": 3,
		"pending_birth": null,
		"events": [
			{
				"id": "ev-birth-1",
				"kind": "birth",
				"child_id": "mochi-3",
				"sim_time": 9.5
			}
		],
		"pairs": []
	}
	main._on_world_state_updated(state_birth)
	await process_frame

	if not terr.birth_cue_active:
		_fail("Birth cue should be active for recent event (0.5s ago <= 2.5s)")
		return
	if terr.birth_cue_child_id != "mochi-3":
		_fail("Birth cue child ID mismatch: expected mochi-3, got %s" % terr.birth_cue_child_id)
		return

	# IPC rounds sim_time, while birth events retain the exact simulation float.
	state_birth["sim_time"] = 8.8
	state_birth["family"]["events"][0]["sim_time"] = 8.800000000000002
	main._on_world_state_updated(state_birth)
	if not terr.birth_cue_active:
		_fail("A just-born child was hidden by floating-point clock rounding")
		return
	state_birth["mochlings"][0]["state"]["execution_source"] = "family"
	main._on_world_state_updated(state_birth)
	if "nesting ceremony" in main._care_card.get_motor_text():
		_fail("Completed nesting must not remain the current care state after birth")
		return
	# Stale event (> 2.5s ago) does NOT activate birth cue
	var state_stale_birth = fixture_data.duplicate(true)
	state_stale_birth["sim_time"] = 20.0
	state_stale_birth["family"] = {
		"cap": 3,
		"count": 3,
		"pending_birth": null,
		"events": [
			{
				"id": "ev-birth-1",
				"kind": "birth",
				"child_id": "mochi-3",
				"sim_time": 9.5
			}
		],
		"pairs": []
	}
	main._on_world_state_updated(state_stale_birth)
	await process_frame
	if terr.birth_cue_active:
		_fail("Stale birth event (10.5s ago) should not trigger birth cue")
		return
	print("  [PASS] Authoritative birth cue bounded strictly to recent sim_time.")

	# -------------------------------------------------------------
	# TEST 3: Coordinate Roundtrip & Camera Scaling
	# -------------------------------------------------------------
	print("[RUN] Test 3: Coordinate Roundtrip Exactness...")
	var test_sim_pts = [Vector2(0.0, 0.0), Vector2(4.5, 3.2), Vector2(15.9, 11.9)]
	for p in test_sim_pts:
		var scr = terr.sim_to_screen(p)
		var back = terr.screen_to_sim(scr)
		if back.distance_to(p) > 1e-4:
			_fail("Coordinate roundtrip error at %s: got %s" % [str(p), str(back)])
			return
	print("  [PASS] sim_to_screen and screen_to_sim roundtrip exact.")

	# -------------------------------------------------------------
	# TEST 4: Free Camera Manual Panning, Arrow Keys, Clamping & Selection Independence
	# -------------------------------------------------------------
	print("[RUN] Test 4: Manual Pan, Clamping, Selection Independence & Z Follow...")
	var state_layered = fixture_data.duplicate(true)
	state_layered["habitat_profile"] = "layered_habitat"
	main._on_world_state_updated(state_layered)
	await process_frame

	terr.camera_mode = "follow"
	terr._process(0.016)

	# Verify middle-mouse drag enters manual pan
	var recorded_cmds: Array = []
	terr.command_requested.connect(func(cmd: Dictionary): recorded_cmds.append(cmd))

	# Middle mouse press at (400, 300)
	var mb_down = InputEventMouseButton.new()
	mb_down.button_index = MOUSE_BUTTON_MIDDLE
	mb_down.pressed = true
	mb_down.position = Vector2(400, 300)
	terr._gui_input(mb_down)

	if not terr.is_panning_camera:
		_fail("Middle mouse down should set is_panning_camera = true")
		return
	if terr.camera_mode != "manual":
		_fail("Middle mouse down should switch camera_mode to 'manual'")
		return

	# Middle mouse drag to (300, 250) (moved mouse left-up -> camera scrolls right-down)
	var mm = InputEventMouseMotion.new()
	mm.position = Vector2(300, 250)
	terr._gui_input(mm)

	if not recorded_cmds.is_empty():
		_fail("Manual camera panning must NOT emit any world commands! Got: %s" % str(recorded_cmds))
		return

	var mb_up = InputEventMouseButton.new()
	mb_up.button_index = MOUSE_BUTTON_MIDDLE
	mb_up.pressed = false
	mb_up.position = Vector2(300, 250)
	terr._gui_input(mb_up)

	if terr.is_panning_camera:
		_fail("Middle mouse up should clear is_panning_camera")
		return

	var scroll_after_drag = Vector2(terr.camera_scroll_x, terr.camera_scroll_y)

	# Selection change must NOT recenter manual camera
	main._on_creature_selected("mochi-2")
	terr._process(0.016)
	if terr.camera_mode != "manual":
		_fail("Selection change should not exit manual camera mode")
		return
	if absf(terr.target_camera_scroll_x - scroll_after_drag.x) > 1.0 or absf(terr.target_camera_scroll_y - scroll_after_drag.y) > 1.0:
		_fail("Selection change shifted manual camera target: %s vs %s" % [str(Vector2(terr.target_camera_scroll_x, terr.target_camera_scroll_y)), str(scroll_after_drag)])
		return

	# Arrow keys pan camera when text is NOT focused
	terr.camera_mode = "manual"
	terr.target_camera_scroll_x = 20.0
	terr.camera_scroll_x = 20.0
	var k_right = InputEventKey.new()
	k_right.keycode = KEY_RIGHT
	k_right.pressed = true
	var target_x_before = terr.target_camera_scroll_x
	terr._unhandled_input(k_right)
	if terr.target_camera_scroll_x <= target_x_before:
		_fail("Right arrow key should increase target_camera_scroll_x (was %.1f, got %.1f)" % [target_x_before, terr.target_camera_scroll_x])
		return

	# Arrow keys guarded when LineEdit has focus
	var dummy_line_edit = LineEdit.new()
	root.add_child(dummy_line_edit)
	dummy_line_edit.grab_focus()
	await process_frame

	var target_x_guarded = terr.target_camera_scroll_x
	terr._unhandled_input(k_right)
	if terr.target_camera_scroll_x != target_x_guarded:
		_fail("Arrow key should not pan camera when LineEdit has focus")
		return
	dummy_line_edit.queue_free()

	# Clamp check: excessive arrow pans stay clamped within habitat bounds
	var vp_size = terr.get_viewport_rect().size
	var max_x = maxf(0.0, terr.terrarium_origin.x + terr.world_bounds.x * terr.meter_to_pixels - vp_size.x + terr.shelf_size.x + 24.0)
	var max_y = maxf(0.0, terr.world_bounds.y * terr.meter_to_pixels - (vp_size.y - 28.0))
	terr.target_camera_scroll_x = 99999.0
	terr.target_camera_scroll_y = 99999.0
	terr._clamp_manual_scroll()
	if terr.target_camera_scroll_x > max_x or terr.target_camera_scroll_y > max_y:
		_fail("Manual camera did not clamp to habitat bounds: (%.1f, %.1f) vs max (%.1f, %.1f)" % [terr.target_camera_scroll_x, terr.target_camera_scroll_y, max_x, max_y])
		return

	# Z restores follow mode
	var k_z = InputEventKey.new()
	k_z.keycode = KEY_Z
	k_z.pressed = true
	terr._unhandled_input(k_z)
	if terr.camera_mode != "follow":
		_fail("Pressing Z should resume follow camera mode, got: %s" % terr.camera_mode)
		return

	terr.is_panning_camera = true
	terr.clear_local_interactions()
	if terr.is_panning_camera:
		_fail("Disconnect/reset interaction clearing left camera dragging active")
		return
	print("  [PASS] Free camera manual panning, arrow keys, focus guard, clamping and Z restore.")

	# -------------------------------------------------------------
	# TEST 5: Arrow pan survives a clicked UI button (real pipeline)
	# -------------------------------------------------------------
	# The test above drove the arrow branch by calling _unhandled_input
	# directly, which hid a real player experience: BaseButton grabs keyboard
	# focus when clicked, and Godot's GUI pass consumes ui_left/ui_right for
	# focus navigation before _unhandled_input ever runs. A caretaker who
	# clicked Pause/Step (or a creature chip) then found the documented arrow
	# pan dead. This test follows the player path instead: a real mouse click
	# that leaves focus on the button, then a real KEY_RIGHT delivered through
	# Input.parse_input_event.
	print("[RUN] Test 5: Arrow pan survives a clicked toolbar button (real input pipeline)...")
	terr.camera_mode = "manual"
	terr.meter_to_pixels = 85.0
	terr.terrarium_origin = Vector2(320.0, 28.0)
	terr.target_camera_scroll_x = 200.0
	terr.camera_scroll_x = 200.0
	terr.target_camera_scroll_y = 200.0
	terr.camera_scroll_y = 200.0
	await process_frame

	var step_button: Button = main.get_node_or_null("UIController/TopBar/HBox/BtnStep")
	if step_button == null:
		_fail("TopBar BtnStep control missing")
		return
	# A real mouse click on this button grabs keyboard focus (verified against the
	# live Xvfb client, docs/PLAYABILITY-AUDIT-20261026.md). Focus is set directly
	# here so the check is deterministic in headless CI too; what this test owns
	# is the arrow-key behaviour in that focused state, not Godot's click focus.
	step_button.grab_focus()
	await process_frame
	var focus_owner = root.gui_get_focus_owner()
	if focus_owner != step_button:
		_fail("Toolbar button could not hold keyboard focus (regression setup), got: %s" % str(focus_owner))
		return

	var pan_x_before: float = terr.target_camera_scroll_x
	var arrow_down := InputEventKey.new()
	arrow_down.keycode = KEY_RIGHT
	arrow_down.pressed = true
	Input.parse_input_event(arrow_down)
	await process_frame
	var arrow_up := InputEventKey.new()
	arrow_up.keycode = KEY_RIGHT
	arrow_up.pressed = false
	Input.parse_input_event(arrow_up)
	await process_frame
	if terr.target_camera_scroll_x <= pan_x_before:
		_fail("Right arrow must pan the camera after a toolbar click left focus on the button (was %.1f, got %.1f)" % [pan_x_before, terr.target_camera_scroll_x])
		return
	if root.gui_get_focus_owner() != step_button:
		_fail("A world camera arrow press must not move UI keyboard focus")
		return

	# A held arrow repeats with echo = true. Those events must be consumed by the
	# camera as well: otherwise key-repeat reaches Godot's GUI focus navigation
	# and the focus walks across the toolbar while the arrow is still held.
	var echo_x_before: float = terr.target_camera_scroll_x
	var arrow_echo := InputEventKey.new()
	arrow_echo.keycode = KEY_RIGHT
	arrow_echo.pressed = true
	arrow_echo.echo = true
	Input.parse_input_event(arrow_echo)
	await process_frame
	if terr.target_camera_scroll_x <= echo_x_before:
		_fail("Held-arrow echo must keep panning the camera (was %.1f, got %.1f)" % [echo_x_before, terr.target_camera_scroll_x])
		return
	if root.gui_get_focus_owner() != step_button:
		_fail("Held-arrow echo must not move UI keyboard focus")
		return

	# A text field still owns its arrows; the world must not pan behind the caret.
	var caret_field := LineEdit.new()
	root.add_child(caret_field)
	caret_field.grab_focus()
	await process_frame
	var guarded_x: float = terr.target_camera_scroll_x
	var caret_arrow := InputEventKey.new()
	caret_arrow.keycode = KEY_LEFT
	caret_arrow.pressed = true
	Input.parse_input_event(caret_arrow)
	await process_frame
	if terr.target_camera_scroll_x != guarded_x:
		_fail("Arrow keys must not pan the camera while a text field holds focus (%.1f -> %.1f)" % [guarded_x, terr.target_camera_scroll_x])
		return
	caret_field.queue_free()
	await process_frame
	print("  [PASS] Arrow keys pan with a focused toolbar button and stay off text fields.")

	print("[ALL PASS] PAIRING VISUALS & FREE CAMERA VALIDATOR")
	quit(0)
