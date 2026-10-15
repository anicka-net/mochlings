extends SceneTree

# Headless unit tests for Phase 0 visual calm invariants on MochlingView.
# Run with: godot --headless --path terrarium -s res://scripts/presentation_unit_tests.gd

func _init() -> void:
	print("====================================================================")
	print(" 🌸 MOCHI TERRARIUM — PRESENTATION UNIT TESTS (PHASE 0 CALM) 🌸")
	print("====================================================================")

	var moch = load("res://scripts/mochling_view.gd").new()
	root.add_child(moch)
	await process_frame

	var delta := 1.0 / 60.0

	# -------------------------------------------------------------------------
	# (a) FLAT WALK: target_sim_pos moves along +x at constant y for 120 frames.
	# Assertions:
	# - pose_root_offset.y is identical (abs diff < 1e-4) on every frame
	# - pose_scale == Vector2.ONE
	# - _gait_phase changed
	# - facing ends > 0.9
	# Then walk -x for 60 frames:
	# - facing ends < -0.9
	# -------------------------------------------------------------------------
	print("[RUN] (a) FLAT WALK...")
	moch.target_sim_pos = Vector2(2.0, 3.5)
	moch.current_pos = moch.target_sim_pos * 58.0
	moch.position = moch.current_pos
	moch.current_velocity = Vector2(0.8, 0.0)
	moch.motor_mode = "walking"

	var initial_gait_phase: float = moch._gait_phase
	var baseline_pose_root_y: float = 0.0
	var baseline_recorded := false

	for frame in range(120):
		moch.target_sim_pos.x += 0.8 * delta
		moch._process(delta)

		if not baseline_recorded:
			baseline_pose_root_y = moch.pose_root_offset.y
			baseline_recorded = true

		if absf(moch.pose_root_offset.y - baseline_pose_root_y) >= 1e-4:
			print("[FAIL] (a) FLAT WALK: pose_root_offset.y varied at frame %d: got %f, baseline %f" % [frame, moch.pose_root_offset.y, baseline_pose_root_y])
			quit(1)
			return

		if not moch.pose_scale.is_equal_approx(Vector2.ONE):
			print("[FAIL] (a) FLAT WALK: pose_scale != Vector2.ONE at frame %d: got %s" % [frame, str(moch.pose_scale)])
			quit(1)
			return

	if absf(moch._gait_phase - initial_gait_phase) < 1e-5:
		print("[FAIL] (a) FLAT WALK: _gait_phase did not change during 120 frames of movement")
		quit(1)
		return

	if moch.facing <= 0.9:
		print("[FAIL] (a) FLAT WALK: facing did not end > 0.9 (got %f)" % moch.facing)
		quit(1)
		return

	# Walk in -x for 60 frames
	moch.current_velocity = Vector2(-0.8, 0.0)
	for frame in range(60):
		moch.target_sim_pos.x -= 0.8 * delta
		moch._process(delta)

	if moch.facing >= -0.9:
		print("[FAIL] (a) FLAT WALK: facing did not end < -0.9 after walking -x (got %f)" % moch.facing)
		quit(1)
		return

	print("  [PASS] (a) FLAT WALK: constant y, scale ONE, gait advanced, facing aligned (+x then -x).")

	# -------------------------------------------------------------------------
	# (b) STATIONARY: hold target_sim_pos fixed and velocity zero for 120 frames
	# after presented position has converged.
	# Assertion: _gait_phase does not change at all.
	# -------------------------------------------------------------------------
	print("[RUN] (b) STATIONARY GAIT FREEZE...")
	moch.current_velocity = Vector2.ZERO
	moch.motor_mode = "stopped"

	# Allow presented position to converge to target
	for _c in range(60):
		moch._process(delta)

	var stationary_phase: float = moch._gait_phase
	for frame in range(120):
		moch._process(delta)
		if absf(moch._gait_phase - stationary_phase) > 1e-6:
			print("[FAIL] (b) STATIONARY: _gait_phase changed while stationary at frame %d: was %f, now %f" % [frame, stationary_phase, moch._gait_phase])
			quit(1)
			return

	print("  [PASS] (b) STATIONARY: _gait_phase completely frozen when stopped.")

	# -------------------------------------------------------------------------
	# (c) NO SLEEP/AFFECT STATE: fatigue_level = 0.95, stopped.
	# Assertion: active_feedback_kind != "sleep" (must be "none").
	# -------------------------------------------------------------------------
	print("[RUN] (c) NO SLEEP/AFFECT STATE...")
	moch.fatigue_level = 0.95
	moch.motor_mode = "stopped"
	moch.current_velocity = Vector2.ZERO
	moch._process(delta)

	if moch.active_feedback_kind == "sleep":
		print("[FAIL] (c) NO SLEEP/AFFECT STATE: active_feedback_kind is 'sleep'!")
		quit(1)
		return

	if moch.active_feedback_kind != "none":
		print("[FAIL] (c) NO SLEEP/AFFECT STATE: active_feedback_kind is '%s' (expected 'none')" % moch.active_feedback_kind)
		quit(1)
		return

	print("  [PASS] (c) NO SLEEP/AFFECT STATE: high fatigue produces no symbolic 'sleep' feedback.")

	# -------------------------------------------------------------------------
	# (d) NO SPARKLES: is_touching = true for 60 frames.
	# Assertion: node has no property "_sparkle_particles".
	# -------------------------------------------------------------------------
	print("[RUN] (d) NO SPARKLES...")
	moch.set_touching(true)
	for frame in range(60):
		moch._process(delta)

	if "_sparkle_particles" in moch:
		print("[FAIL] (d) NO SPARKLES: _sparkle_particles property exists in mochling_view node!")
		quit(1)
		return

	print("  [PASS] (d) NO SPARKLES: touch sparkles are completely absent.")

	# -------------------------------------------------------------------------
	# (e) IDLE STILLNESS: stopped, no target, 120 frames.
	# Assertion: _gaze_offset stays Vector2.ZERO (length < 1e-3).
	# -------------------------------------------------------------------------
	print("[RUN] (e) IDLE STILLNESS...")
	moch.set_touching(false)
	moch.current_velocity = Vector2.ZERO
	moch.motor_mode = "stopped"
	moch.attended_target_id = ""

	for frame in range(120):
		moch._process(delta)
		if moch._gaze_offset.length() >= 1e-3:
			print("[FAIL] (e) IDLE STILLNESS: _gaze_offset drifted at frame %d: length = %f" % [frame, moch._gaze_offset.length()])
			quit(1)
			return

	print("  [PASS] (e) IDLE STILLNESS: gaze remains still at Vector2.ZERO when idle.")

	print("====================================================================")
	print(" [ALL PASS] All presentation unit tests passed successfully.")
	print("====================================================================")
	quit(0)
