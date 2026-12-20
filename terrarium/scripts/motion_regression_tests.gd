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
	mv.reset_presentation_sync()
	_check(mv._stride_blend == 0.0 and mv._turn_weight == 0.0 and mv._ear_follow == 0.0 and mv._tail_follow == 0.0,
		"reset_presentation_sync must clear gait, turn and follow-through state")

	print("MOTION REGRESSION TESTS: %d passed, %d failed" % [_passed, _failed])
	quit(0 if _failed == 0 else 1)
