extends SceneTree

# Focused motion regressions for Neon's motion brief:
# 1. Stance foot stays planted (lift == 0.0) while swing foot lifts on an arc (lift < 0.0).
# 2. Stopping blends legs smoothly into settled pose (no single-frame snap to 0.0).
# 3. Low-speed velocity noise holds facing steady (no left-right flicker).
# 4. Direction reversal never produces paper-thin width (|sx| >= 0.78 * body_scale).
# 5. Ear/tail follow-through trails turns and settles back to 0.0 at idle.
# 6. reset_presentation_sync() clears all motion state cleanly.

var _passed := 0
var _failed := 0

func _check(cond: bool, msg: String) -> void:
	if cond:
		_passed += 1
	else:
		_failed += 1
		printerr("[FAIL] ", msg)

func _init() -> void:
	var mv_script := load("res://scripts/mochling_view.gd")
	var mv: Node2D = mv_script.new()
	root.add_child(mv)
	mv.target_sim_pos = Vector2(2.0, 10.0)
	mv.presented_sim_pos = Vector2(2.0, 10.0)
	mv.body_scale = 1.0

	# 1. Stance planted vs swing lift
	mv._stride_blend = 1.0
	mv._gait_phase = PI * 0.5
	_check(absf(mv._rig_leg_lift(0.0)) < 0.001, "stance foot lift must be 0.0 during stance half-cycle")
	_check(mv._rig_leg_lift(PI) < -1.0, "swing foot must lift on an upward arc during swing half-cycle")

	# 2. Smooth settle on stop (no single-frame snap)
	mv._is_moving = true
	mv._stride_blend = 1.0
	mv.current_velocity = Vector2.ZERO
	mv.target_sim_pos = mv.presented_sim_pos
	mv._process(0.016)
	_check(mv._stride_blend > 0.5 and mv._stride_blend < 1.0, "stride_blend must decay smoothly on stop, got %f" % mv._stride_blend)
	for _i in range(40):
		mv._process(0.025)
	_check(mv._stride_blend <= 0.001, "stride_blend must settle to 0.0 at idle")
	_check(absf(mv._rig_leg_rot(0.0)) <= 0.001, "settled leg rot must be 0.0")
	_check(absf(mv._rig_leg_lift(0.0)) <= 0.001, "settled leg lift must be 0.0")

	# 3. Low-speed velocity hysteresis (no flicker inside deadband)
	mv.facing = 1.0
	mv._facing_target = 1.0
	mv.current_velocity = Vector2(-0.05, 0.0)
	mv._process(0.016)
	_check(mv._facing_target == 1.0 and mv.facing > 0.9, "low-speed velocity inside deadband must not flip facing")

	# 4. Full reversal keeps solid width (>= 0.78) and triggers weight transfer
	var min_abs_sx := 999.0
	var saw_turn_weight := false
	mv.current_velocity = Vector2(-0.8, 0.0)
	for _i in range(40):
		mv._process(0.02)
		var xf: Transform2D = mv._rig_xf()
		min_abs_sx = minf(min_abs_sx, absf(xf.x.x))
		if mv._turn_weight > 0.1:
			saw_turn_weight = true
	_check(min_abs_sx >= 0.779, "turn width must stay solid (>= 0.78), got %f" % min_abs_sx)
	_check(saw_turn_weight, "reversal must trigger subtle weight-transfer phase")

	# 5. Ear & tail follow-through settles back to 0.0
	mv.current_velocity = Vector2.ZERO
	mv.target_sim_pos = mv.presented_sim_pos
	for _i in range(50):
		mv._process(0.025)
	_check(absf(mv._ear_follow) < 0.01, "ear follow-through must settle near 0.0, got %f" % mv._ear_follow)
	_check(absf(mv._tail_follow) < 0.01, "tail follow-through must settle near 0.0, got %f" % mv._tail_follow)

	# 6. reset_presentation_sync() clears motion state cleanly
	mv._stride_blend = 0.8
	mv._turn_weight = 0.7
	mv._ear_follow = 0.15
	mv._tail_follow = -0.18
	mv._is_settled = true
	mv.reset_presentation_sync()
	_check(mv._stride_blend == 0.0 and mv._turn_weight == 0.0 and mv._ear_follow == 0.0 and mv._tail_follow == 0.0 and not mv._is_settled,
		"reset_presentation_sync must clear gait, turn, settled anchor and follow-through state")

	# 7. Noisy stationary input at 30 fps & 60 fps: zero shuttle, zero false flips/steps, prompt real departure
	for fps in [30, 60]:
		var dt := 1.0 / float(fps)
		mv.target_sim_pos = Vector2(5.0, 12.5)
		mv.presented_sim_pos = Vector2(5.0, 12.5)
		mv.facing = 1.0
		mv._facing_target = 1.0
		mv._prev_facing_sign = 1.0
		mv._is_settled = false
		mv._quiet_timer = 0.0
		mv._depart_timer = 0.0
		mv._stride_blend = 0.0
		mv._turn_weight = 0.0
		for _i in range(fps):
			mv.current_velocity = Vector2.ZERO
			mv._process(dt)
		var min_x: float = 9999.0
		var max_x: float = -9999.0
		var flips: int = 0
		var step_starts: int = 0
		var prev_sign: float = 1.0 if mv.facing >= 0.0 else -1.0
		var prev_moving: bool = false
		for i in range(fps * 4):
			var s: float = 1.0 if (i / 3) % 2 == 0 else -1.0
			mv.target_sim_pos = Vector2(5.0 + s * 0.038, 12.5)
			mv.current_velocity = Vector2(s * 0.095, 0.0)
			mv._process(dt)
			var px: float = mv.presented_sim_pos.x * 85.0
			min_x = minf(min_x, px)
			max_x = maxf(max_x, px)
			var cur_sign: float = 1.0 if mv.facing >= 0.0 else -1.0
			if cur_sign != prev_sign:
				flips += 1
				prev_sign = cur_sign
			if mv._is_moving and not prev_moving:
				step_starts += 1
			prev_moving = mv._is_moving
		var p2p := max_x - min_x
		_check(p2p <= 0.001, "%dfps noisy idle must stay planted (0 px), got %.3f px" % [fps, p2p])
		_check(flips == 0, "%dfps noisy idle must have 0 false flips, got %d" % [fps, flips])
		_check(step_starts == 0, "%dfps noisy idle must have 0 false step starts, got %d" % [fps, step_starts])
		# Prompt departure on real sustained walk
		var first_step_s: float = -1.0
		for i in range(fps * 2):
			mv.current_velocity = Vector2(0.85, 0.0)
			mv.target_sim_pos.x += 0.85 * dt
			mv._process(dt)
			if mv._is_moving and first_step_s < 0.0:
				first_step_s = float(i + 1) * dt
		_check(first_step_s > 0.0 and first_step_s <= 0.16, "%dfps departure must respond promptly (<=0.16s), got %.3fs" % [fps, first_step_s])
		print("AFTER @ %dfps | idle_p2p_px=%.2f | flips=%d | step_starts=%d | first_step_s=%.3f" % [fps, p2p, flips, step_starts, first_step_s])

	print("MOTION REGRESSION TESTS: %d passed, %d failed" % [_passed, _failed])
	quit(0 if _failed == 0 else 1)
