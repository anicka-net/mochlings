extends Node2D

# Visual rendering and animation node for the Mochling organism.
# Phase 0 visual calm: grounded distance-driven gait, authoritative physical pose,
# Turing coat pattern shader, no affect cues, stillness by default.

# Coordinate transform is unified in TerrariumView; MochlingView maintains no separate scale or origin
var target_sim_pos := Vector2(3.5, 3.5)
var presented_sim_pos := Vector2.ZERO
var current_pos := Vector2.ZERO
var target_heading: float = 0.0
var current_heading: float = 0.0
var current_velocity := Vector2.ZERO
var motor_mode: String = "stopped"

# Phenotype parameters from protocol & appearance
var body_scale: float = 1.0
var head_scale: float = 1.25
var eye_scale: float = 1.15
var ear_shape: String = "tuft"
var ear_size: float = 0.90
var tail_shape: String = "puff"
var pattern_type: String = "dappled"
var base_color := Color("#FFDFD3")
var accent_color := Color("#FF9AA2")
var eye_color := Color("#2B2D42")
var pattern_seed: int = 42
var life_stage: String = "adult"

# Internal state
var current_action_verb: String = "wait"
var current_executed_verb: String = "wait"
var execution_source: String = "controller"
var attended_target_id: String = ""
var action_status: String = "success"
var is_touching: bool = false
var is_sleeping: bool = false
var is_resting: bool = false
var is_speech_pending: bool = false
var rest_ticks: int = 0
var fatigue_level: float = 0.0
var hunger_level: float = 0.0
var energy_level: float = 0.5
var curiosity_level: float = 0.5
var last_utterance: String = ""
var last_utterance_seq: int = 0
var action_event_seq: int = 0
var retrieved_memories_count: int = 0

# Epistemic integrity & presentation test introspection properties
var gaze_source: String = "idle" # "neural_target", "movement", "idle"
var eat_animation_active: bool = false
var push_exertion_active: bool = false
var speech_bubble_visible: bool = false
var active_feedback_kind: String = "none" # "speech", "recoil", "none"

# Pose computation (deduplicated, computed once per frame in _process)
var pose_root_offset := Vector2.ZERO
var pose_scale := Vector2.ONE
var pose_breath: float = 0.0
var pose_lean: float = 0.0

# Facing direction of travel (with hysteresis + weight-transfer turn)
var facing: float = 1.0
var _facing_target: float = 1.0
var _turn_weight: float = 0.0 # 1.0 = mid-turn weight transfer trough, decays smoothly to 0.0
var _prev_facing_sign: float = 1.0

# Distance-driven gait & smooth settle
var _gait_phase: float = 0.0
const STRIDE_PX: float = 28.0
const RIG_FOOT_LIFT: float = 3.2
const TURN_VEL_HYSTERESIS: float = 0.08
const TURN_POS_HYSTERESIS: float = 0.05
# Stable resting anchor & start/stop hysteresis so stationary Mochlings stand planted.
const SETTLE_QUIET_S: float = 0.22
const SETTLE_STOP_VEL: float = 0.06
const SETTLE_STOP_DIST: float = 0.05
const DEPART_VEL: float = 0.14
const DEPART_DIST: float = 0.14
const DEPART_HOLD_S: float = 0.08
var _is_moving: bool = false
var _is_settled: bool = false
var _rest_anchor_sim := Vector2.ZERO
var _quiet_timer: float = 0.0
var _depart_timer: float = 0.0
var _stride_blend: float = 0.0 # 0.0 = settled stance, 1.0 = active walk
var _tail_follow: float = 0.0 # brief damped follow-through after travel/turns
var _ear_follow: float = 0.0
var _prev_presented_vel_x: float = 0.0
var _sleep_settle: float = 0.0 # 0.0 = alert height, 1.0 = smoothly settled resting/nesting dip

# Speech bubble presentation TTL and authoritative event sequence tracking
var _speech_timer: float = 0.0
var _last_seen_utterance_seq: int = 0
var _last_seen_action_seq: int = 0
var timeline_epoch: int = 1
var _last_seen_timeline_epoch: int = 0
const SPEECH_TTL: float = 5.0
var suppress_legacy_speech_bubble: bool = false

# Authoritative action-event presentation timers
var _eat_animation_timer: float = 0.0
var _push_animation_timer: float = 0.0
var _hand_feed_feedback_timer: float = 0.0
var _hand_feed_feedback_text: String = ""
const EAT_ANIM_DURATION: float = 0.70
const PUSH_ANIM_DURATION: float = 0.50
const HAND_FEED_FEEDBACK_DURATION: float = 1.25

# WS-4 grounded micro-animation windows: strictly one-shot, event-driven,
# decayed in _process, and zero while the creature is awake and idle.
var _tart_wiggle_timer: float = 0.0
var _look_lean_timer: float = 0.0
var _engram_write_timer: float = 0.0
var _engram_retrieve_timer: float = 0.0
const TART_WIGGLE_DURATION: float = 0.55
const LOOK_LEAN_DURATION: float = 0.45
const ENGRAM_WRITE_DURATION: float = 0.65
const ENGRAM_RETRIEVE_DURATION: float = 0.45

# WS-4 grounded non-verbal state mirroring (authoritative protocol fields only)
var show_action_icons: bool = true
var is_exhausted: bool = false
var taste_outcome: String = ""
var memory_bank_count: int = 0
var _prev_memory_bank_count: int = 0

# Animation timer (strictly for breathing and eat chewing)
var _anim_time: float = 0.0
var _recoil_timer: float = 0.0

# Pupil gaze steering
var _gaze_offset := Vector2.ZERO
var _target_gaze := Vector2.ZERO

# Particle systems (crumbs during authoritative EAT only)
var _munch_particles: Array = []

# Child rendering layers for shader layering
var _body_layer: Node2D
var _face_layer: Node2D
var _turing_material: ShaderMaterial = null

# --- Painted cut-out rig (Phase 2) ---
# Parts are neutral-grey paintings tinted by coat_rig.gdshader. If any part is missing the
# procedural Phase-0 drawing is used instead.
var _rig: Dictionary = {}
var _rig_material: ShaderMaterial = null
var _rig_ready: bool = false
# Heritable coat pattern masks, keyed by pattern_type ("dappled", "striped",
# "saddle", "starry"). Any missing texture falls back to the dappled mask.
var _pattern_masks: Dictionary = {}
var _thinking_icon_tex: Texture2D = null
# Rig-space layout, in local px (x forward, y down, ground contact at y = 0).
const RIG_BODY_W := 84.0
const RIG_BODY_BOTTOM_FRAC := 0.84
const RIG_CLEARANCE := 11.0
const RIG_HIND_ANCHOR := Vector2(0.20, 0.62)
const RIG_FORE_ANCHOR := Vector2(0.51, 0.62)
const RIG_TAIL_ANCHOR := Vector2(0.07, 0.52)
const RIG_EAR_ANCHOR := Vector2(0.72, 0.05)
const RIG_EYE_ANCHOR := Vector2(0.845, 0.32)
const RIG_MOUTH_ANCHOR := Vector2(0.955, 0.455)
const RIG_HEAD_ANCHOR := Vector2(0.78, 0.08)
const RIG_LEG_SWING := 0.28
# WS-1 morphology: the painted bodyhead texture carries body (left of the cut)
# and head (right of the cut, profile view). head_scale widens only the head
# region from the neck cut, so the seam stays pixel-exact.
const RIG_HEAD_CUT_FRAC := 0.57


func _ready() -> void:
	presented_sim_pos = target_sim_pos
	var terrarium_view = get_parent()
	if terrarium_view and terrarium_view.has_method("sim_to_screen"):
		current_pos = terrarium_view.sim_to_screen(presented_sim_pos)
	else:
		current_pos = presented_sim_pos * 58.0
	position = current_pos

	# Setup Turing coat shader material
	var shader_path := "res://shaders/turing_coat.gdshader"
	if ResourceLoader.exists(shader_path):
		var shader_res = load(shader_path)
		if shader_res is Shader:
			_turing_material = ShaderMaterial.new()
			_turing_material.shader = shader_res

	# Setup child rendering layers for clean compositing:
	# Layer 1: MochlingView _draw() renders background shadow & tail
	# Layer 2: _body_layer renders torso and head with Turing coat shader
	# Layer 3: _face_layer renders feet, ears, eyes with gaze & mouth
	_body_layer = Node2D.new()
	_body_layer.name = "BodyLayer"
	if _turing_material:
		_body_layer.material = _turing_material
	_body_layer.draw.connect(_on_draw_body)
	add_child(_body_layer)

	_face_layer = Node2D.new()
	_face_layer.name = "FaceLayer"
	_face_layer.draw.connect(_on_draw_face)
	add_child(_face_layer)

	_setup_rig()


func _load_part(name: String) -> Texture2D:
	# TODO(export): switch to imported resources when an export preset exists.
	var res_path := "res://art/creature/" + name
	if not FileAccess.file_exists(res_path):
		return null
	var img := Image.load_from_file(ProjectSettings.globalize_path(res_path))
	if img == null:
		return null
	return ImageTexture.create_from_image(img)


func _load_svg_icon(res_path: String, scale_factor: float = 1.0) -> Texture2D:
	if not FileAccess.file_exists(res_path):
		return null
	var svg_text := FileAccess.get_file_as_string(res_path)
	if svg_text.is_empty():
		return null
	var img := Image.new()
	if img.load_svg_from_string(svg_text, scale_factor) != OK:
		return null
	return ImageTexture.create_from_image(img)


func _setup_rig() -> void:
	_thinking_icon_tex = _load_svg_icon("res://art/ui/icon_thinking.svg", 1.0)
	for part in ["bodyhead", "leg", "ear", "tail"]:
		var tex := _load_part("part_" + part + ".png")
		if tex == null:
			push_warning("creature rig part missing: " + part + "; using procedural creature")
			return
		_rig[part] = tex
	var juv_tex := _load_part("part_bodyhead_juvenile.png")
	if juv_tex != null:
		_rig["bodyhead_juvenile"] = juv_tex
	for pattern_key in ["dappled", "striped", "saddle", "starry"]:
		var mask_tex := _load_part("part_pattern_mask.png" if pattern_key == "dappled" \
			else "part_pattern_" + pattern_key + ".png")
		if mask_tex != null:
			_pattern_masks[pattern_key] = mask_tex
	var shader_path := "res://shaders/coat_rig.gdshader"
	if not FileAccess.file_exists(shader_path):
		push_warning("coat_rig shader missing; using procedural creature")
		return
	var sh := Shader.new()
	sh.code = FileAccess.get_file_as_string(shader_path)
	_rig_material = ShaderMaterial.new()
	_rig_material.shader = sh
	var default_mask: Texture2D = _pattern_masks.get("dappled", null)
	if default_mask != null:
		_rig_material.set_shader_parameter("pattern_mask", default_mask)
		_rig_material.set_shader_parameter("has_pattern_mask", true)
	else:
		_rig_material.set_shader_parameter("has_pattern_mask", false)
	_body_layer.material = _rig_material
	_body_layer.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	_rig_ready = true


func set_touching(touching: bool) -> void:
	is_touching = touching
	_redraw_all()


func reset_presentation_sync() -> void:
	presented_sim_pos = target_sim_pos
	_last_seen_timeline_epoch = 0
	_speech_timer = 0.0
	_recoil_timer = 0.0
	_eat_animation_timer = 0.0
	_push_animation_timer = 0.0
	_hand_feed_feedback_timer = 0.0
	_hand_feed_feedback_text = ""
	_tart_wiggle_timer = 0.0
	_look_lean_timer = 0.0
	_engram_write_timer = 0.0
	_engram_retrieve_timer = 0.0
	_prev_memory_bank_count = 0
	speech_bubble_visible = false
	eat_animation_active = false
	push_exertion_active = false
	last_utterance = ""
	is_sleeping = false
	is_resting = false
	is_speech_pending = false
	is_exhausted = false
	taste_outcome = ""
	rest_ticks = 0
	execution_source = "controller"
	current_executed_verb = "wait"
	_is_moving = false
	_is_settled = false
	_rest_anchor_sim = target_sim_pos
	_quiet_timer = 0.0
	_depart_timer = 0.0
	_stride_blend = 0.0
	_turn_weight = 0.0
	_tail_follow = 0.0
	_ear_follow = 0.0
	_prev_presented_vel_x = 0.0
	_prev_facing_sign = 1.0 if facing >= 0.0 else -1.0
	_sleep_settle = 0.0


func _redraw_all() -> void:
	queue_redraw()
	if _body_layer and is_instance_valid(_body_layer):
		_body_layer.queue_redraw()
	if _face_layer and is_instance_valid(_face_layer):
		_face_layer.queue_redraw()


func _process(delta: float) -> void:
	_anim_time += delta

	if _recoil_timer > 0.0:
		_recoil_timer = maxf(0.0, _recoil_timer - delta)

	# Action-event presentation timers: driven strictly by authoritative event window
	if _eat_animation_timer > 0.0:
		_eat_animation_timer = maxf(0.0, _eat_animation_timer - delta)
	eat_animation_active = (_eat_animation_timer > 0.0)

	if _push_animation_timer > 0.0:
		_push_animation_timer = maxf(0.0, _push_animation_timer - delta)
	push_exertion_active = (_push_animation_timer > 0.0)

	if _hand_feed_feedback_timer > 0.0:
		_hand_feed_feedback_timer = maxf(0.0, _hand_feed_feedback_timer - delta)
		if _hand_feed_feedback_timer <= 0.0:
			_hand_feed_feedback_text = ""

	# WS-4 micro-animation windows decay identically to the eat/push windows
	if _tart_wiggle_timer > 0.0:
		_tart_wiggle_timer = maxf(0.0, _tart_wiggle_timer - delta)
	if _look_lean_timer > 0.0:
		_look_lean_timer = maxf(0.0, _look_lean_timer - delta)
	if _engram_write_timer > 0.0:
		_engram_write_timer = maxf(0.0, _engram_write_timer - delta)
	if _engram_retrieve_timer > 0.0:
		_engram_retrieve_timer = maxf(0.0, _engram_retrieve_timer - delta)

	# Presentation TTL: speech bubble expires automatically after SPEECH_TTL
	if _speech_timer > 0.0:
		_speech_timer = maxf(0.0, _speech_timer - delta)
	speech_bubble_visible = (_speech_timer > 0.0 and last_utterance != "")

	# Update active feedback state (no symbolic sleep cue)
	if speech_bubble_visible:
		active_feedback_kind = "speech"
	elif _recoil_timer > 0.0:
		active_feedback_kind = "recoil"
	else:
		active_feedback_kind = "none"

	# Stable resting anchor & start/stop hysteresis: let stationary creatures stand planted.
	var prev_sim := presented_sim_pos
	var external_impulse := (_recoil_timer > 0.0 or push_exertion_active)
	var vel_mag := current_velocity.length()
	var dist_to_target_raw := target_sim_pos.distance_to(presented_sim_pos)
	if _is_settled:
		var net_disp := target_sim_pos.distance_to(_rest_anchor_sim)
		if vel_mag >= DEPART_VEL:
			_depart_timer += delta
		else:
			_depart_timer = maxf(0.0, _depart_timer - delta * 2.0)
		if external_impulse or net_disp >= DEPART_DIST or _depart_timer >= DEPART_HOLD_S:
			_is_settled = false
			_quiet_timer = 0.0
			_depart_timer = 0.0
		else:
			# Stay planted firmly at the resting anchor (zero pixel shuttle / turn flicker).
			presented_sim_pos = _rest_anchor_sim
	else:
		if not external_impulse and vel_mag <= SETTLE_STOP_VEL and dist_to_target_raw <= SETTLE_STOP_DIST:
			_quiet_timer += delta
			if _quiet_timer >= SETTLE_QUIET_S:
				_is_settled = true
				_rest_anchor_sim = target_sim_pos
				presented_sim_pos = _rest_anchor_sim
				_quiet_timer = 0.0
				_depart_timer = 0.0
		else:
			_quiet_timer = 0.0

	if not _is_settled:
		# Smooth framerate-independent trajectory tracking (no abrupt move_toward snap).
		var follow_t := 1.0 - exp(-delta * 6.5)
		presented_sim_pos = presented_sim_pos.lerp(target_sim_pos, follow_t)
		if presented_sim_pos.distance_to(target_sim_pos) < 0.0005:
			presented_sim_pos = target_sim_pos

	var scale_px: float = 58.0
	var terrarium_view = get_parent()
	if terrarium_view and "meter_to_pixels" in terrarium_view:
		scale_px = maxf(1.0, float(terrarium_view.meter_to_pixels))
	if terrarium_view and terrarium_view.has_method("sim_to_screen"):
		current_pos = terrarium_view.sim_to_screen(presented_sim_pos)
	else:
		current_pos = presented_sim_pos * scale_px
	position = current_pos

	var moved_vec := presented_sim_pos - prev_sim
	var moved_local_px := moved_vec.length() * scale_px
	if not _is_settled and moved_local_px > 0.05:
		# Guard against huge teleport/reset spikes advancing a wild gait burst
		var step_px := minf(moved_local_px, STRIDE_PX * 1.5)
		_gait_phase = fmod(_gait_phase + TAU * step_px / STRIDE_PX, TAU)

	var pres_vel_x := (moved_vec.x / maxf(0.001, delta)) if (not _is_settled and delta > 0.0001) else 0.0
	var dist_to_target := presented_sim_pos.distance_to(target_sim_pos)
	# Idle deadband prevents tiny separation jitter in place from triggering jerky step flicker.
	_is_moving = (not _is_settled) and (vel_mag > SETTLE_STOP_VEL or dist_to_target > SETTLE_STOP_DIST)

	# Smooth blend into / out of walking stride so feet settle cleanly on stop (no snap to 0.0).
	var blend_target := 1.0 if _is_moving else 0.0
	var blend_rate := 8.5 if _is_moving else 6.5
	_stride_blend = move_toward(_stride_blend, blend_target, delta * blend_rate)

	# Smooth heading (hold heading cleanly when settled so gaze doesn't swing body)
	if not _is_settled:
		current_heading = lerp_angle(current_heading, target_heading, clampf(delta * 9.0, 0.0, 1.0))

	# Facing direction with low-speed hysteresis (avoids left-right flicker) + readable weight transfer.
	if not _is_settled:
		var desired_sign := _facing_target
		if absf(current_velocity.x) > TURN_VEL_HYSTERESIS:
			desired_sign = 1.0 if current_velocity.x > 0.0 else -1.0
		elif absf(target_sim_pos.x - presented_sim_pos.x) > TURN_POS_HYSTERESIS:
			desired_sign = 1.0 if (target_sim_pos.x - presented_sim_pos.x) > 0.0 else -1.0
		_facing_target = desired_sign
	else:
		_facing_target = 1.0 if _prev_facing_sign >= 0.0 else -1.0

	var prev_sign := 1.0 if facing >= 0.0 else -1.0
	facing = move_toward(facing, _facing_target, delta * 5.2)
	var cur_sign := 1.0 if facing >= 0.0 else -1.0
	if cur_sign != _prev_facing_sign:
		# Moment the painted profile crosses over: peak weight transfer dip + brief follow-through.
		_prev_facing_sign = cur_sign
		_turn_weight = 1.0
		_ear_follow = clampf(_ear_follow - cur_sign * 0.16, -0.25, 0.25)
		_tail_follow = clampf(_tail_follow + cur_sign * 0.18, -0.25, 0.25)
	if _turn_weight > 0.0:
		_turn_weight = maxf(0.0, _turn_weight - delta * 4.2)

	# Brief damped ear & tail follow-through on acceleration / stops (settles to exact 0.0 at idle).
	var accel_x := clampf(pres_vel_x - _prev_presented_vel_x, -2.5, 2.5)
	_prev_presented_vel_x = pres_vel_x
	_ear_follow = move_toward(_ear_follow + clampf(-accel_x * 0.018, -0.04, 0.04), 0.0, delta * 1.45)
	_ear_follow = clampf(_ear_follow, -0.22, 0.22)
	_tail_follow = move_toward(_tail_follow + clampf(accel_x * 0.022, -0.05, 0.05), 0.0, delta * 1.25)
	_tail_follow = clampf(_tail_follow, -0.24, 0.24)

	# --- Single Pose Computation (deduplicated) ---
	# Touch compression: ease toward Vector2(1.03, 0.95), back to Vector2.ONE when not touching.
	if not is_touching and pose_scale == Vector2.ONE:
		pass
	else:
		var target_scale := Vector2(1.03, 0.95) if is_touching else Vector2.ONE
		pose_scale = pose_scale.lerp(target_scale, clampf(delta * 10.0, 0.0, 1.0))
		if not is_touching and pose_scale.is_equal_approx(Vector2.ONE):
			pose_scale = Vector2.ONE

	# Breathing: amplitude max 0.012 (0.015 when nesting); slower rate for fatigue/nesting.
	var is_nesting: bool = _check_is_nesting()
	var breath_speed := 1.2 if (fatigue_level > 0.6 or is_nesting) else 2.6
	pose_breath = sin(_anim_time * breath_speed) * (0.015 if is_nesting else 0.012)

	# Smooth gradual settle into nesting / resting / sleeping posture (no abrupt vertical snap).
	var target_settle := 1.0 if (is_nesting or _is_sleepy_posture()) else 0.0
	_sleep_settle = move_toward(_sleep_settle, target_settle, delta * (1.8 if target_settle > _sleep_settle else 2.6))
	var settle_ease := _sleep_settle * _sleep_settle * (3.0 - 2.0 * _sleep_settle)
	var rest_dip: float = (3.5 if is_nesting else 2.0) * settle_ease

	var eat_dip := 0.0
	var push_dip := 0.0
	if eat_animation_active:
		var eat_u := clampf(_eat_animation_timer / EAT_ANIM_DURATION, 0.0, 1.0)
		eat_dip = sin(eat_u * PI) * 2.0
	elif push_exertion_active:
		var push_u := clampf(_push_animation_timer / PUSH_ANIM_DURATION, 0.0, 1.0)
		push_dip = sin(push_u * PI) * 1.5

	var recoil_offset := Vector2.ZERO
	if _recoil_timer > 0.0:
		var recoil_norm := _recoil_timer / 0.55
		recoil_offset = Vector2(-sin(current_heading) * 6.0, -cos(current_heading) * 6.0) * recoil_norm
	elif push_exertion_active:
		recoil_offset = Vector2(cos(current_heading), sin(current_heading)) * 3.0

	pose_root_offset = Vector2(0.0, rest_dip + eat_dip + push_dip) + recoil_offset

	# WS-4 grounded lean windows + subtle weight-transfer lean during turn / eat / push.
	# Exactly zero when idle, so the default pose stays perfectly still.
	pose_lean = 0.0
	if _look_lean_timer > 0.0 and current_executed_verb == "look" and attended_target_id != "":
		pose_lean = facing * 0.05 * clampf(_look_lean_timer / LOOK_LEAN_DURATION, 0.0, 1.0)
	elif push_exertion_active:
		pose_lean = facing * 0.075 * sin(clampf(_push_animation_timer / PUSH_ANIM_DURATION, 0.0, 1.0) * PI)
	elif eat_animation_active:
		pose_lean = facing * 0.045 * sin(clampf(_eat_animation_timer / EAT_ANIM_DURATION, 0.0, 1.0) * PI)
	elif _turn_weight > 0.0:
		# Subtle counterbalance shift during a direction reversal
		var w := sin(_turn_weight * PI)
		pose_lean = _prev_facing_sign * 0.038 * w

	# --- Pupil Gaze Steering ---
	_update_gaze_steering(delta)

	# --- Particle Systems ---
	_update_particles(delta)

	# --- Update Turing Coat Shader Material Uniforms ---
	_update_shader_uniforms()

	_redraw_all()


func _update_gaze_steering(delta: float) -> void:
	var terrarium_view = get_parent()
	var target_screen_pos := Vector2.ZERO
	var has_target := false

	if terrarium_view:
		# Gaze target MUST strictly be the authoritative neural action/attention target only
		# Caretaker pointing must never steer Mochling's eyes directly
		var look_id := attended_target_id

		if look_id != "" and terrarium_view.has_method("target_sim_position"):
			var sim_p = terrarium_view.target_sim_position(look_id)
			if sim_p != null:
				target_screen_pos = terrarium_view.sim_to_screen(sim_p)
				has_target = true

	if has_target:
		gaze_source = "neural_target"
		var eye_center := current_pos + Vector2(0.0, -11.0)
		var dir := (target_screen_pos - eye_center).normalized()
		_target_gaze = dir * clampf(2.4 * eye_scale, 1.2, 2.8)
	else:
		if _is_moving:
			gaze_source = "movement"
			_target_gaze = Vector2(cos(current_heading), sin(current_heading) * 0.4) * 1.5
		else:
			gaze_source = "idle"
			_target_gaze = Vector2.ZERO

	_gaze_offset = _gaze_offset.lerp(_target_gaze, clampf(delta * 9.0, 0.0, 1.0))


func _update_particles(delta: float) -> void:
	# Munch particles during successful EAT only
	if eat_animation_active:
		if randf() < delta * 14.0:
			_munch_particles.append({
				"pos": Vector2(randf_range(-6.0, 6.0), 4.0),
				"vel": Vector2(randf_range(-16.0, 16.0), randf_range(-22.0, 6.0)),
				"life": 0.45,
				"max_life": 0.45,
				"color": Color("#FFE066").lerp(Color("#FF9AA2"), randf()),
			})

	var surviving_crumbs: Array = []
	for p in _munch_particles:
		p["life"] -= delta
		p["pos"] += p["vel"] * delta
		p["vel"].y += 42.0 * delta # gentle gravity
		if p["life"] > 0.0:
			surviving_crumbs.append(p)
	_munch_particles = surviving_crumbs


func _update_shader_uniforms() -> void:
	if _rig_ready:
		_rig_material.set_shader_parameter("base_color", base_color)
		_rig_material.set_shader_parameter("accent_color", accent_color)
		_rig_material.set_shader_parameter("pattern_seed", float(pattern_seed))
		_rig_material.set_shader_parameter("fatigue_softness", clampf(fatigue_level, 0.0, 1.0))
		var mask: Texture2D = _pattern_masks.get(pattern_type, null)
		if mask == null:
			mask = _pattern_masks.get("dappled", null)
		if mask != null:
			_rig_material.set_shader_parameter("pattern_mask", mask)
			_rig_material.set_shader_parameter("has_pattern_mask", true)
		else:
			_rig_material.set_shader_parameter("has_pattern_mask", false)
		return
	if not _turing_material:
		return

	var body_w := 25.0 * body_scale * pose_scale.x * (1.0 - pose_breath)
	var body_h := 21.0 * body_scale * pose_scale.y * (1.0 + pose_breath)
	var head_radius := 21.0 * head_scale
	var head_w := head_radius * pose_scale.x * (1.0 - pose_breath * 0.5)
	var head_h := head_radius * pose_scale.y * (1.0 + pose_breath * 0.5)

	var b_center := pose_root_offset + Vector2(0.0, 4.0 * pose_scale.y)
	var h_center := pose_root_offset + Vector2(0.0, -11.0 * pose_scale.y)

	_turing_material.set_shader_parameter("base_color", base_color)
	_turing_material.set_shader_parameter("accent_color", accent_color)
	_turing_material.set_shader_parameter("pattern_seed", float(pattern_seed))
	_turing_material.set_shader_parameter("pattern_intensity", 0.65)
	_turing_material.set_shader_parameter("touch_contact_glow", 0.0)
	_turing_material.set_shader_parameter("fatigue_softness", clampf(fatigue_level, 0.0, 1.0))

	_turing_material.set_shader_parameter("body_center", b_center)
	_turing_material.set_shader_parameter("body_radii", Vector2(body_w, body_h))
	_turing_material.set_shader_parameter("head_center", h_center)
	_turing_material.set_shader_parameter("head_radii", Vector2(head_w, head_h))


func _parse_color(c_in, default_col: Color = Color.WHITE) -> Color:
	if c_in is Color:
		return c_in
	if c_in is String:
		return Color(c_in)
	if c_in is Array:
		if c_in.size() >= 4:
			return Color(float(c_in[0]), float(c_in[1]), float(c_in[2]), float(c_in[3]))
		elif c_in.size() >= 3:
			return Color(float(c_in[0]), float(c_in[1]), float(c_in[2]))
	return default_col


func update_from_state(moch_data: Dictionary, player_touching: bool = false) -> void:
	var has_epoch: bool = moch_data.has("timeline_epoch")
	var incoming_epoch: int = int(moch_data.get("timeline_epoch", _last_seen_timeline_epoch if _last_seen_timeline_epoch > 0 else 1))
	var presentation_sync: bool = bool(moch_data.get("presentation_sync", false))
	var is_sync: bool = presentation_sync or (_last_seen_timeline_epoch == 0) or (has_epoch and incoming_epoch != _last_seen_timeline_epoch)

	if is_sync:
		_last_seen_timeline_epoch = incoming_epoch
		timeline_epoch = incoming_epoch
		_speech_timer = 0.0
		_recoil_timer = 0.0
		_eat_animation_timer = 0.0
		_push_animation_timer = 0.0
		_tart_wiggle_timer = 0.0
		_look_lean_timer = 0.0
		_engram_write_timer = 0.0
		_engram_retrieve_timer = 0.0
		_is_settled = false
		_rest_anchor_sim = target_sim_pos
		_quiet_timer = 0.0
		_depart_timer = 0.0
		_stride_blend = 0.0
		_turn_weight = 0.0
		_tail_follow = 0.0
		_ear_follow = 0.0
		_prev_presented_vel_x = 0.0
		_prev_facing_sign = 1.0 if facing >= 0.0 else -1.0
		speech_bubble_visible = false
		eat_animation_active = false
		push_exertion_active = false

	if moch_data.has("position"):
		var p: Dictionary = moch_data["position"]
		target_sim_pos = Vector2(float(p.get("x", 3.5)), float(p.get("y", 3.5)))
	if is_sync:
		presented_sim_pos = target_sim_pos

	if moch_data.has("heading"):
		target_heading = float(moch_data["heading"])

	if moch_data.has("velocity"):
		var v: Dictionary = moch_data["velocity"]
		current_velocity = Vector2(float(v.get("x", 0.0)), float(v.get("y", 0.0)))

	if moch_data.has("motor_mode"):
		motor_mode = str(moch_data["motor_mode"])

	is_sleeping = bool(moch_data.get("is_sleeping", false))
	is_resting = bool(moch_data.get("is_resting", false))
	rest_ticks = int(moch_data.get("rest_ticks", 0))
	# WS-4 grounded state mirrors: benign taste outcome, exhaustion flag
	is_exhausted = bool(moch_data.get("is_exhausted", false))
	var raw_taste = moch_data.get("taste_outcome", null)
	taste_outcome = "" if (raw_taste == null or str(raw_taste) == "<null>") else str(raw_taste)

	if moch_data.has("execution_source"):
		execution_source = str(moch_data["execution_source"])
	else:
		execution_source = "controller"

	var executed_act = moch_data.get("executed_action", null)
	if executed_act is Dictionary and not executed_act.is_empty():
		current_executed_verb = str(executed_act.get("verb", "wait"))
	elif execution_source in ["physiology", "family"]:
		current_executed_verb = "wait"
	elif moch_data.has("action"):
		var a_dict: Dictionary = moch_data["action"]
		current_executed_verb = str(a_dict.get("verb", "wait"))
	else:
		current_executed_verb = "wait"

	if moch_data.has("action"):
		var act: Dictionary = moch_data["action"]
		current_action_verb = str(act.get("verb", "wait"))
		var raw_tid = act.get("target_id")
		if execution_source in ["physiology", "family"]:
			# Body rest reflex overrides motor execution to WAIT; clear gaze/attention
			# so we do not falsely draw gaze/attention arcs from body-overridden proposals
			attended_target_id = ""
		else:
			attended_target_id = str(raw_tid) if (raw_tid != null and str(raw_tid) != "<null>") else ""

	# WS-4: a fresh decision (new action_event_seq) may also carry retrieved memories
	var fresh_decision := false
	if moch_data.has("action_status"):
		var has_action_seq_field: bool = moch_data.has("action_event_seq")
		var incoming_action_seq: int = int(moch_data.get("action_event_seq", 0))
		var new_status := str(moch_data["action_status"])
		var is_rejection := (new_status.begins_with("rejected") or new_status in ["rejected", "illegal"])
		# Authoritative executed action verb determines physical animations (eat, push)
		var act_verb := current_executed_verb
		# physiological_rest is a benign body reflex, not a rejection/recoil or eat animation
		var is_phys_rest := (new_status in ["physiological_rest", "family_ceremony"] or execution_source in ["physiology", "family"])

		if is_sync or is_phys_rest:
			if has_action_seq_field:
				action_event_seq = incoming_action_seq
				_last_seen_action_seq = incoming_action_seq
			_recoil_timer = 0.0
			_eat_animation_timer = 0.0
			_push_animation_timer = 0.0
			_tart_wiggle_timer = 0.0
			_look_lean_timer = 0.0
			eat_animation_active = false
			push_exertion_active = false
			action_status = new_status
		elif has_action_seq_field:
			action_event_seq = incoming_action_seq
			if incoming_action_seq > 0:
				if incoming_action_seq != _last_seen_action_seq:
					_last_seen_action_seq = incoming_action_seq
					fresh_decision = true
					if is_rejection:
						_recoil_timer = 0.55
						_eat_animation_timer = 0.0
						_push_animation_timer = 0.0
						_tart_wiggle_timer = 0.0
						_look_lean_timer = 0.0
						eat_animation_active = false
						push_exertion_active = false
					else:
						# WS-4 curious lean: only a fresh LOOK at a real target
						if act_verb == "look" and attended_target_id != "":
							_look_lean_timer = LOOK_LEAN_DURATION
						if new_status == "success":
							if act_verb == "eat":
								_eat_animation_timer = EAT_ANIM_DURATION
								eat_animation_active = true
								_look_lean_timer = 0.0
								# WS-3 benign taste outcome drives a playful, benign wiggle
								if taste_outcome == "tart":
									_tart_wiggle_timer = TART_WIGGLE_DURATION
							elif act_verb == "push":
								_push_animation_timer = PUSH_ANIM_DURATION
								push_exertion_active = true
								_tart_wiggle_timer = 0.0
								_look_lean_timer = 0.0
			else:
				_last_seen_action_seq = 0
			action_status = new_status
		else:
			if is_rejection and action_status != new_status:
				_recoil_timer = 0.55
				_eat_animation_timer = 0.0
				_push_animation_timer = 0.0
				_tart_wiggle_timer = 0.0
				_look_lean_timer = 0.0
				eat_animation_active = false
				push_exertion_active = false
			elif new_status == "success" and action_status != new_status:
				fresh_decision = true
				if act_verb == "eat":
					_eat_animation_timer = EAT_ANIM_DURATION
					eat_animation_active = true
					if taste_outcome == "tart":
						_tart_wiggle_timer = TART_WIGGLE_DURATION
				elif act_verb == "push":
					_push_animation_timer = PUSH_ANIM_DURATION
					push_exertion_active = true
				elif act_verb == "look" and attended_target_id != "":
					_look_lean_timer = LOOK_LEAN_DURATION
			action_status = new_status

	if moch_data.has("body"):
		var b: Dictionary = moch_data["body"]
		fatigue_level = float(b.get("fatigue", 0.0))
		hunger_level = float(b.get("hunger", 0.0))
		energy_level = float(b.get("energy", 0.5))
		curiosity_level = float(b.get("curiosity", 0.5))

	if moch_data.has("retrieved_memories"):
		var mems = moch_data["retrieved_memories"]
		if mems is Array:
			retrieved_memories_count = mems.size()

	# WS-4 real engram feedback: a fresh decision that retrieved memories gets
	# a brief glint; growth of the memory bank gets a brief write halo. The
	# baseline count is re-adopted on every timeline epoch change so resets and
	# loads never fire a spurious shimmer.
	if fresh_decision and retrieved_memories_count >= 1:
		_engram_retrieve_timer = ENGRAM_RETRIEVE_DURATION

	if moch_data.has("memory_bank_count"):
		memory_bank_count = int(moch_data["memory_bank_count"])
		if is_sync:
			_prev_memory_bank_count = memory_bank_count
		else:
			if memory_bank_count > _prev_memory_bank_count:
				_engram_write_timer = ENGRAM_WRITE_DURATION
			_prev_memory_bank_count = memory_bank_count

	is_touching = player_touching

	if moch_data.has("stage") and moch_data["stage"] != null:
		life_stage = str(moch_data["stage"])
	elif moch_data.has("life_stage") and moch_data["life_stage"] != null:
		life_stage = str(moch_data["life_stage"])
	elif moch_data.has("appearance"):
		var sc := float(moch_data["appearance"].get("body_scale", 1.0))
		life_stage = "juvenile" if sc < 0.82 else "adult"

	# Update phenotype appearance
	if moch_data.has("appearance"):
		var app: Dictionary = moch_data["appearance"]
		body_scale = float(app.get("body_scale", 1.0))
		head_scale = float(app.get("head_scale", 1.25))
		eye_scale = float(app.get("eye_scale", 1.15))
		ear_shape = str(app.get("ear_shape", "tuft"))
		ear_size = float(app.get("ear_size", 0.90))
		tail_shape = str(app.get("tail_shape", "puff"))
		pattern_type = str(app.get("pattern_type", "dappled"))
		pattern_seed = int(app.get("pattern_seed", 42))
		if app.has("base_color"):
			base_color = _parse_color(app["base_color"], base_color)
		if app.has("accent_color"):
			accent_color = _parse_color(app["accent_color"], accent_color)
		if app.has("eye_color"):
			eye_color = _parse_color(app["eye_color"], eye_color)

	var has_seq_field: bool = moch_data.has("last_utterance_seq")
	var incoming_seq: int = int(moch_data.get("last_utterance_seq", 0))
	var raw_ut: String = str(moch_data.get("last_utterance", "")) if moch_data.get("last_utterance") != null else ""
	if raw_ut == "<null>":
		raw_ut = ""

	if is_sync:
		if has_seq_field:
			_last_seen_utterance_seq = incoming_seq
			last_utterance_seq = incoming_seq
		last_utterance = raw_ut
		_speech_timer = 0.0
		speech_bubble_visible = false
	elif has_seq_field:
		if incoming_seq > 0 and raw_ut != "":
			if incoming_seq != _last_seen_utterance_seq:
				_last_seen_utterance_seq = incoming_seq
				last_utterance = raw_ut
				last_utterance_seq = incoming_seq
				_speech_timer = SPEECH_TTL
		else:
			_last_seen_utterance_seq = incoming_seq
			last_utterance = ""
			last_utterance_seq = 0
			_speech_timer = 0.0
	else:
		if raw_ut != "":
			if raw_ut != last_utterance:
				last_utterance = raw_ut
				_speech_timer = SPEECH_TTL
		else:
			last_utterance = ""
			_speech_timer = 0.0


func _check_is_nesting() -> bool:
	var terrarium_view = get_parent()
	if terrarium_view and "nest_center" in terrarium_view and "nest_radius" in terrarium_view:
		if target_sim_pos.distance_to(terrarium_view.nest_center) <= (terrarium_view.nest_radius * 1.1) and motor_mode == "stopped":
			return true
	return false


# ---------------------------------------------------------------------------
# Painted cut-out rig
# Every animated channel has an authoritative driver:
#   legs/tail swing  <- _gait_phase (advances only with presented travel distance)
#   facing / turn    <- travel direction (facing)
#   ear flatten/perk <- _recoil_timer (authoritative recoil) / current_action_verb == "look"
#   eyelid           <- fatigue_level
#   eye glint offset <- _gaze_offset (neural attention target only)
#   chew             <- eat_animation_active (authoritative EAT event window)
#   breathing        <- pose_breath (<= 1.5 %)
#   nest dip / push  <- pose_root_offset
# ---------------------------------------------------------------------------

func _rig_body_size() -> Vector2:
	var tex: Texture2D = _rig["bodyhead"]
	return Vector2(RIG_BODY_W, RIG_BODY_W * float(tex.get_height()) / float(tex.get_width()))


func _rig_body_top_left() -> Vector2:
	var sz := _rig_body_size()
	return Vector2(-sz.x * 0.5, -RIG_CLEARANCE - RIG_BODY_BOTTOM_FRAC * sz.y)


func _rig_point(frac: Vector2) -> Vector2:
	var fx := frac.x
	if fx > RIG_HEAD_CUT_FRAC:
		fx = RIG_HEAD_CUT_FRAC + (fx - RIG_HEAD_CUT_FRAC) * _rig_head_factor()
	return _rig_body_top_left() + Vector2(fx, frac.y) * _rig_body_size()


func _rig_head_factor() -> float:
	# The painted head region widens with the inherited head_scale; the
	# phenotype default 1.25 maps to exactly 1.0, so default renders are
	# pixel-identical to the unmodified rig.
	return clampf(head_scale / 1.25, 0.896, 1.104)


# Rig space -> MochlingView local space.
func _rig_xf() -> Transform2D:
	var turn_sign := 1.0 if facing >= 0.0 else -1.0
	# Readable weight transfer without ever collapsing into a paper-thin silhouette (min 0.78 width).
	var turn_ease := lerpf(0.84, 1.0, absf(facing))
	var weight_squish := 1.0 - sin(_turn_weight * PI) * 0.07
	var sx := turn_sign * clampf(turn_ease * weight_squish, 0.78, 1.0) * body_scale * pose_scale.x * (1.0 - pose_breath * 0.5)
	var sy := body_scale * pose_scale.y * (1.0 + pose_breath)
	var ground := Vector2(0.0, 18.0) + pose_root_offset
	var ca := cos(pose_lean)
	var sa := sin(pose_lean)
	return Transform2D(Vector2(sx * ca, sx * sa), Vector2(-sy * sa, sy * ca), ground)


# Draw texture `tex` into `node` so that image point `pivot_frac` lands on rig point `at`,
# with size `size` (rig px) and rotation `rot` (rad, rig space).
func _rig_part(node: Node2D, xf: Transform2D, tex: Texture2D, at: Vector2, pivot_frac: Vector2, size: Vector2, rot: float, mod: Color) -> void:
	node.draw_set_transform_matrix(xf * Transform2D(rot, at))
	node.draw_texture_rect(tex, Rect2(-pivot_frac * size, size), false, mod)


func _rig_leg_size() -> Vector2:
	var tex: Texture2D = _rig["leg"]
	var anchor_y := _rig_point(RIG_FORE_ANCHOR).y
	var pivot_y := 0.18
	var length := -anchor_y / (1.0 - pivot_y)
	return Vector2(length * float(tex.get_width()) / float(tex.get_height()), length)


func _rig_ear_params() -> Dictionary:
	# The approved reference shows a broad feathery fan, not a spike: the plume image is narrow
	# (aspect 0.41), so it is fanned out and the far/near pair are splayed apart.
	var length := 26.0 * ear_size
	var width_mul := 1.75
	var rot := -0.30
	if ear_shape == "round":
		length *= 0.7
		width_mul = 2.1
	elif ear_shape == "floppy":
		rot = -1.35
	if _recoil_timer > 0.0:
		rot -= 0.7
	elif is_speech_pending or speech_bubble_visible:
		# Authoritative dialogue/talking cue: perked ear-plumes while attending to caretaker speech.
		rot += 0.28
	elif current_executed_verb == "look":
		rot += 0.22
		if _look_lean_timer > 0.0:
			rot += 0.15 * clampf(_look_lean_timer / LOOK_LEAN_DURATION, 0.0, 1.0)
	elif attended_target_id != "" and curiosity_level > 0.65:
		# Subtle curiosity perk when actively attending a target with high curiosity.
		rot += 0.16 * clampf((curiosity_level - 0.65) / 0.35, 0.0, 1.0)
	if _is_sleepy_posture():
		rot += 0.45
	# Subtle damped follow-through during turns/acceleration/deceleration (0.0 at rest).
	rot += _ear_follow
	var tex: Texture2D = _rig["ear"]
	var w := length * float(tex.get_width()) / float(tex.get_height()) * width_mul
	var chew_bob := _eat_ear_bob_px()
	return {"size": Vector2(w, length), "rot": rot, "bob": chew_bob}


func _rig_tail_params() -> Dictionary:
	var length := 32.0
	var thick := 1.0
	var rot := -0.12
	if tail_shape == "slim":
		length = 40.0
		thick = 0.75
	elif tail_shape == "puff":
		length = 24.0
		thick = 1.25
	elif tail_shape == "curled":
		length = 22.0
		thick = 1.35
		rot = -0.65
	if _stride_blend > 0.001:
		rot += sin(_gait_phase) * 0.075 * _stride_blend
	rot += _tail_follow
	var tex: Texture2D = _rig["tail"]
	var h := length * float(tex.get_height()) / float(tex.get_width()) * thick
	return {"size": Vector2(length, h), "rot": rot}


# Planted stance / lifted swing arc gait cycle, smoothly blended into settled pose on stop.
func _rig_leg_rot(phase_offset: float) -> float:
	if _stride_blend <= 0.001:
		return 0.0
	var p := fmod(_gait_phase + phase_offset, TAU)
	if p < 0.0:
		p += TAU
	var raw_rot: float
	if p < PI:
		# Stance half-cycle: steady linear sweep backward relative to body (foot stays planted on ground).
		var t := p / PI
		raw_rot = lerpf(RIG_LEG_SWING, -RIG_LEG_SWING, t)
	else:
		# Swing half-cycle: smooth cosine-eased advance forward while lifted on a small arc.
		var t := (p - PI) / PI
		raw_rot = lerpf(-RIG_LEG_SWING, RIG_LEG_SWING, 0.5 - 0.5 * cos(t * PI))
	return raw_rot * _stride_blend


func _rig_leg_lift(phase_offset: float) -> float:
	if _stride_blend <= 0.001:
		return 0.0
	var p := fmod(_gait_phase + phase_offset, TAU)
	if p < 0.0:
		p += TAU
	if p < PI:
		# Planted stance foot stays flush on the ground (0 px lift).
		return 0.0
	var t := (p - PI) / PI
	return -sin(t * PI) * RIG_FOOT_LIFT * _stride_blend


func trigger_hand_feed_feedback(energy_gain: float = 0.0) -> void:
	# Honest physical feedback for an accepted caretaker hand-feed (crumbs + chew + telemetry float; no fake emotions).
	_hand_feed_feedback_timer = HAND_FEED_FEEDBACK_DURATION
	if energy_gain > 0.005:
		_hand_feed_feedback_text = "+%.0f%% energy" % (energy_gain * 100.0)
	else:
		_hand_feed_feedback_text = "+energy"
	if _eat_animation_timer < 0.45:
		_eat_animation_timer = 0.55
		eat_animation_active = true
	_redraw_all()


const ConservatoryArt = preload("res://scripts/conservatory_art.gd")


func _creature_light_tint() -> Color:
	var parent = get_parent()
	if parent == null or not ("day_illumination" in parent):
		return Color(0.98, 0.96, 0.94, 1.0)
	var day_i := clampf(float(parent.day_illumination), 0.0, 1.0)
	var night_amt := 1.0 - day_i
	# Gentle watercolor daylight harmony preserving individual coat colors.
	var day_tint := Color(0.98, 0.96, 0.93, 1.0)
	var night_cool := Color(0.58, 0.70, 0.78, 1.0)
	var ambient := day_tint.lerp(night_cool, night_amt * 0.85)
	var local_warm := ConservatoryArt.local_light_at(parent, presented_sim_pos)
	if local_warm > 0.01:
		var warm_tint := Color(1.03, 0.93, 0.76, 1.0)
		ambient = ambient.lerp(warm_tint, local_warm * (0.28 + 0.58 * night_amt))
	return ambient


func _in_observation_mode() -> bool:
	var p = get_parent()
	return p != null and ("observation_mode" in p) and bool(p.observation_mode)


func _draw_rig_shadow() -> void:
	var is_nesting := _check_is_nesting()
	var nest_dip: float = 3.5 if is_nesting else 0.0
	var shadow_center := Vector2(0, 17.5 + nest_dip)
	# Two-layer warm-umber contact shadow grounding the paws into mossy terrain.
	var sx := 31.0 * body_scale * pose_scale.x
	_draw_ellipse(shadow_center + Vector2(0.0, 1.0), sx * 1.15, 7.2 * body_scale, Color(0.14, 0.10, 0.06, 0.18))
	_draw_ellipse(shadow_center, sx * 0.88, 4.4 * body_scale, Color(0.11, 0.08, 0.04, 0.34))
	if is_exhausted and not _in_observation_mode():
		# Subtle slow-breathing diegetic recovery ring (hidden in serene Observation Mode).
		var pulse := 0.55 + 0.18 * sin(_anim_time * 1.4)
		draw_arc(shadow_center, 34.0 * body_scale, 0.0, TAU, 36, Color(0.92, 0.72, 0.34, 0.38 * pulse), 1.8, true)


func _draw_rig_body() -> void:
	var xf := _rig_xf()
	var light_c := _creature_light_tint()
	var leg_near := Color(light_c.r, light_c.g, light_c.b, 0.85)
	var leg_far := Color(0.74 * light_c.r, 0.71 * light_c.g, 0.75 * light_c.b, 0.85)
	var ear_near := Color(light_c.r, light_c.g, light_c.b, 0.50)
	var ear_far := Color(0.80 * light_c.r, 0.76 * light_c.g, 0.80 * light_c.b, 0.50)
	var body_mod := Color(light_c.r, light_c.g, light_c.b, 1.0)
	var leg_tex: Texture2D = _rig["leg"]
	var leg_sz := _rig_leg_size()
	var leg_pivot := Vector2(0.48, 0.18)
	var hind := _rig_point(RIG_HIND_ANCHOR)
	var fore := _rig_point(RIG_FORE_ANCHOR)
	var ear := _rig_ear_params()
	var tail := _rig_tail_params()
	var ear_at := _rig_point(RIG_EAR_ANCHOR) + Vector2(_tart_shake_px(), float(ear["bob"]))

	# Far side (behind the body, darker): legs in diagonal gait opposite to the near side, far ear, tail.
	_rig_part(_body_layer, xf, leg_tex, hind + Vector2(-3.5, -1.0 + _rig_leg_lift(PI)), leg_pivot, leg_sz, _rig_leg_rot(PI), leg_far)
	_rig_part(_body_layer, xf, leg_tex, fore + Vector2(-3.5, -1.0 + _rig_leg_lift(0.0)), leg_pivot, leg_sz, _rig_leg_rot(0.0), leg_far)
	_rig_part(_body_layer, xf, _rig["ear"], ear_at + Vector2(4.0, 1.0), Vector2(0.5, 0.92), ear["size"], float(ear["rot"]) - 0.32, ear_far)
	_rig_part(_body_layer, xf, _rig["tail"], _rig_point(RIG_TAIL_ANCHOR), Vector2(0.94, 0.5), tail["size"], tail["rot"], body_mod)

	# WS-1 morphology: head_scale stretches only the painted head region (right
	# of the neck cut) horizontally from the seam, so a baby's head proportions
	# are visible on the rig; the body strip stays unscaled.
	var bodyhead_tex: Texture2D = _rig["bodyhead"]
	if life_stage == "juvenile" and _rig.has("bodyhead_juvenile"):
		bodyhead_tex = _rig["bodyhead_juvenile"]
	var bodyhead_sz := _rig_body_size()
	var bodyhead_tl := _rig_body_top_left()
	var cut_px := RIG_HEAD_CUT_FRAC * bodyhead_sz.x
	var tex_w := float(bodyhead_tex.get_width())
	var tex_h := float(bodyhead_tex.get_height())
	_body_layer.draw_set_transform_matrix(xf)
	_body_layer.draw_texture_rect_region(
		bodyhead_tex,
		Rect2(bodyhead_tl, Vector2(cut_px, bodyhead_sz.y)),
		Rect2(0.0, 0.0, RIG_HEAD_CUT_FRAC * tex_w, tex_h),
		body_mod)
	_body_layer.draw_texture_rect_region(
		bodyhead_tex,
		Rect2(bodyhead_tl + Vector2(cut_px + _tart_shake_px(), 0.0),
			Vector2((bodyhead_sz.x - cut_px) * _rig_head_factor(), bodyhead_sz.y)),
		Rect2(RIG_HEAD_CUT_FRAC * tex_w, 0.0, (1.0 - RIG_HEAD_CUT_FRAC) * tex_w, tex_h),
		body_mod)

	# Near side.
	_rig_part(_body_layer, xf, leg_tex, hind + Vector2(1.5, _rig_leg_lift(0.0)), leg_pivot, leg_sz, _rig_leg_rot(0.0), leg_near)
	_rig_part(_body_layer, xf, leg_tex, fore + Vector2(1.5, _rig_leg_lift(PI)), leg_pivot, leg_sz, _rig_leg_rot(PI), leg_near)
	_rig_part(_body_layer, xf, _rig["ear"], ear_at + Vector2(-1.0, 2.0), Vector2(0.5, 0.92), ear["size"], ear["rot"], ear_near)
	_body_layer.draw_set_transform_matrix(Transform2D.IDENTITY)


func _draw_rig_face() -> void:
	var xf := _rig_xf()
	var turn_sign := 1.0 if facing >= 0.0 else -1.0

	# Eye (profile: one visible eye). Eyelid lowers continuously with fatigue.
	var eye := _rig_point(RIG_EYE_ANCHOR) + Vector2(_tart_shake_px() - 1.5, 1.4)
	var eye_rx := 3.4 * eye_scale
	var eye_ry := 3.8 * eye_scale
	var lid: float = clampf((fatigue_level - 0.30) / 0.70, 0.0, 1.0) * 0.78
	var current_eye_ry: float = eye_ry * (1.0 - lid)
	if is_sleeping:
		# Authoritative rest cue: eyes fully closed while the organism sleeps.
		current_eye_ry = 0.0
	_face_layer.draw_set_transform_matrix(xf)
	# Soft watercolor rosy-peach cheek blush nestled below and slightly behind the eye
	_draw_ellipse_node(_face_layer, eye + Vector2(-2.6, 3.8), 3.8 * eye_scale, 2.2 * eye_scale, Color(0.92, 0.50, 0.46, 0.40))
	# Warm sepia-darkened iris preserving inherited eye_color as a subtle rich tint (never flat neon)
	var warm_iris := Color("#2B1F1B").lerp(eye_color, 0.28)
	var warm_pupil := Color("#1B1310")
	if current_eye_ry < 1.1:
		# Gentle curved resting eyelid arc
		_face_layer.draw_line(eye + Vector2(-eye_rx, 0.4), eye + Vector2(0.0, 1.2), warm_iris, 1.6, true)
		_face_layer.draw_line(eye + Vector2(0.0, 1.2), eye + Vector2(eye_rx, 0.1), warm_iris, 1.6, true)
	else:
		_draw_ellipse_node(_face_layer, eye, eye_rx, current_eye_ry, warm_iris)
		var gaze_local := Vector2(_gaze_offset.x * turn_sign, _gaze_offset.y) * 0.35
		_draw_ellipse_node(_face_layer, eye + gaze_local * 0.5, eye_rx * 0.68, current_eye_ry * 0.68, warm_pupil)
		# Crisp warm-ivory twin catchlights (storybook sparkle)
		_draw_ellipse_node(_face_layer, eye + Vector2(1.0, -1.2) + gaze_local, eye_rx * 0.30, current_eye_ry * 0.30, Color(1.0, 0.99, 0.95, 0.95))
		_draw_ellipse_node(_face_layer, eye + Vector2(-1.0, 1.0) + gaze_local * 0.6, eye_rx * 0.14, current_eye_ry * 0.14, Color(1.0, 0.98, 0.92, 0.68))
		# Subtle warm upper-eyelash accent so the eye feels drawn in ink rather than stamped
		_face_layer.draw_arc(eye + Vector2(0.0, -0.3), eye_rx * 1.06, -PI * 0.85, -PI * 0.15, 10, Color("#3B2A22", 0.72), 1.25, true)
		# Soft upper-eyelid droop arc when fatigued so fatigue reads clearly at a glance.
		if lid > 0.12:
			var lid_col := base_color.darkened(0.28)
			var lid_y := eye.y - current_eye_ry - 0.4
			_face_layer.draw_line(
				Vector2(eye.x - eye_rx * 1.05, lid_y + lid * 0.8),
				Vector2(eye.x + eye_rx * 1.05, lid_y + lid * 0.4),
				lid_col,
				1.6 + lid * 1.1,
				true
			)

	# Mouth: crisp gentle sepia smile-seam so it never washes out on pale coats; chew during EAT.
	var mouth := _rig_point(RIG_MOUTH_ANCHOR) + Vector2(_tart_shake_px(), 0.0)
	if eat_animation_active:
		var chew: float = absf(sin(_anim_time * 16.0)) * 1.6 + 0.8
		_draw_ellipse_node(_face_layer, mouth + Vector2(-1.5, 0.0), 2.2, chew, warm_iris)
	else:
		_face_layer.draw_arc(mouth + Vector2(-1.2, -1.0), 2.4, PI * 0.15, PI * 0.72, 8, Color("#4A3428", 0.72), 1.25, true)
	_face_layer.draw_set_transform_matrix(Transform2D.IDENTITY)

	var mouth_local := xf * mouth
	if eat_animation_active:
		for p in _munch_particles:
			var p_col: Color = p["color"]
			p_col.a = clampf(p["life"] / p["max_life"], 0.0, 1.0)
			_face_layer.draw_circle(mouth_local + p["pos"], 2.0, p_col)

	var head_pos := xf * _rig_point(RIG_HEAD_ANCHOR) + Vector2(_tart_shake_px(), 6.0)
	_draw_diegetic_feedback(head_pos)
	_draw_micro_animations(head_pos)


# --- LAYER 1: Shadow & Tail (Drawn directly by MochlingView behind body) ---
func _draw() -> void:
	_draw_engram_halos()
	if _rig_ready:
		_draw_rig_shadow()
		_draw_push_ripple()
		return
	var is_nesting := _check_is_nesting()
	var nest_dip: float = 3.5 if is_nesting else 0.0

	# 1. Ground Drop Shadow (Anchored to ground platform level, constant)
	var shadow_pos := Vector2(0, 18.0 + nest_dip)
	_draw_ellipse(
		shadow_pos,
		24.0 * body_scale * pose_scale.x,
		8.0 * body_scale,
		Color(0.0, 0.0, 0.0, 0.22)
	)

	_draw_push_ripple()

	# 2. Tail (rendered behind body, on side opposite to facing)
	# While moving, tail may follow the gait; no idle tail wiggle.
	var tail_y_offset: float = sin(_gait_phase) * 2.0 if _is_moving else 0.0
	var tail_pos := pose_root_offset + Vector2(-facing * 18.0 * body_scale, (2.0 + tail_y_offset) * pose_scale.y)
	if tail_shape == "slim":
		# Elongated sleek tail: a narrow tapered ellipse trailing the body.
		_draw_ellipse(tail_pos + Vector2(-3.0 * body_scale * pose_scale.x, 0.0),
			11.0 * body_scale * pose_scale.x, 3.4 * body_scale * pose_scale.y, accent_color)
		_draw_ellipse(tail_pos + Vector2(2.0, 0.0),
			3.0 * body_scale * pose_scale.x, 2.2 * body_scale * pose_scale.y, base_color)
	elif tail_shape == "curled":
		_draw_ellipse(tail_pos, 7.0 * pose_scale.x, 10.0 * pose_scale.y, accent_color)
	else: # puff
		_draw_circle_shape(tail_pos, 8.0 * body_scale * pose_scale.x, accent_color)
		_draw_circle_shape(tail_pos + Vector2(2, 0), 5.0 * body_scale * pose_scale.x, base_color)


# --- LAYER 2: Torso & Head (Drawn by _body_layer with Turing Coat Shader) ---
func _on_draw_body() -> void:
	if _rig_ready:
		_draw_rig_body()
		return
	var body_w := 25.0 * body_scale * pose_scale.x * (1.0 - pose_breath)
	var body_h := 21.0 * body_scale * pose_scale.y * (1.0 + pose_breath)
	var head_radius := 21.0 * head_scale
	var head_w := head_radius * pose_scale.x * (1.0 - pose_breath * 0.5)
	var head_h := head_radius * pose_scale.y * (1.0 + pose_breath * 0.5)

	var b_center := pose_root_offset + Vector2(0.0, 4.0 * pose_scale.y)
	var h_center := pose_root_offset + Vector2(0.0, -11.0 * pose_scale.y)

	if _turing_material != null:
		# Draw bounding quad covering both body and head for the shader
		var min_x := minf(b_center.x - body_w, h_center.x - head_w) - 6.0
		var max_x := maxf(b_center.x + body_w, h_center.x + head_w) + 6.0
		var min_y := minf(b_center.y - body_h, h_center.y - head_h) - 6.0
		var max_y := maxf(b_center.y + body_h, h_center.y + head_h) + 6.0
		var rect := Rect2(min_x, min_y, max_x - min_x, max_y - min_y)
		_body_layer.draw_rect(rect, Color.WHITE)
	else:
		# Fallback procedural drawing if shader unavailable
		_draw_ellipse_node(_body_layer, b_center, body_w, body_h, base_color)
		_draw_ellipse_node(_body_layer, b_center + Vector2(0, 4), body_w * 0.8, body_h * 0.5, accent_color.lerp(base_color, 0.65))
		_draw_ellipse_node(_body_layer, h_center, head_w, head_h, base_color)


# --- LAYER 3: Feet, Ears, Facial Triangle, Speech (Drawn on top) ---
func _on_draw_face() -> void:
	if _rig_ready:
		_draw_rig_face()
		return
	var h_center := pose_root_offset + Vector2(0.0, -11.0 * pose_scale.y) + Vector2(sin(pose_lean) * 10.0, 0.0)
	var head_radius := 21.0 * head_scale
	var head_h := head_radius * pose_scale.y

	# 1. Feet (constant y, alternating horizontally with gait)
	var foot_y := 14.0 * pose_scale.y
	var foot_l_x := -10.0 * pose_scale.x + sin(_gait_phase) * 3.0
	var foot_r_x := 10.0 * pose_scale.x - sin(_gait_phase) * 3.0
	_draw_ellipse_node(_face_layer, pose_root_offset + Vector2(foot_l_x, foot_y), 7.0 * pose_scale.x, 5.0 * pose_scale.y, accent_color)
	_draw_ellipse_node(_face_layer, pose_root_offset + Vector2(foot_r_x, foot_y), 7.0 * pose_scale.x, 5.0 * pose_scale.y, accent_color)

	# Face feature horizontal shift from travel facing
	# TODO(phase1): Replace horizontal shift with full profile rig and turn pose.
	var face_shift_x: float = facing * 4.0 * head_scale + _tart_shake_px()

	# 2. Ears / Tufts on top of head
	var ear_dist: float = 12.0 * head_scale * pose_scale.x
	# Recoil lowers ears/tufts by 3 px for the duration of _recoil_timer (authoritative recoil cue)
	# TODO(phase1): Authoritative ear-frond flattening rig for recoil.
	var ear_perk: float = 3.0 if _recoil_timer > 0.0 else (-3.0 if current_executed_verb == "look" else 0.0)
	ear_perk += _eat_ear_bob_px()
	if _is_sleepy_posture():
		ear_perk += 2.5
	if current_executed_verb == "look" and _look_lean_timer > 0.0:
		ear_perk -= 1.0 * clampf(_look_lean_timer / LOOK_LEAN_DURATION, 0.0, 1.0)
	var ear_l_pos := h_center + Vector2(face_shift_x - ear_dist, -head_h * 0.78 + ear_perk)
	var ear_r_pos := h_center + Vector2(face_shift_x + ear_dist, -head_h * 0.78 + ear_perk)

	if ear_shape == "round":
		_face_layer.draw_circle(ear_l_pos, 8.0 * ear_size * pose_scale.x, accent_color)
		_face_layer.draw_circle(ear_r_pos, 8.0 * ear_size * pose_scale.x, accent_color)
	elif ear_shape == "floppy":
		_draw_ellipse_node(_face_layer, ear_l_pos + Vector2(-3, 6), 6.0 * ear_size * pose_scale.x, 10.0 * ear_size * pose_scale.y, accent_color)
		_draw_ellipse_node(_face_layer, ear_r_pos + Vector2(3, 6), 6.0 * ear_size * pose_scale.x, 10.0 * ear_size * pose_scale.y, accent_color)
	else: # tuft
		var tuft_l := PackedVector2Array([
			ear_l_pos + Vector2(-5 * pose_scale.x, 4),
			ear_l_pos + Vector2(0, -10.0 * ear_size * pose_scale.y),
			ear_l_pos + Vector2(5 * pose_scale.x, 4),
		])
		var tuft_r := PackedVector2Array([
			ear_r_pos + Vector2(-5 * pose_scale.x, 4),
			ear_r_pos + Vector2(0, -10.0 * ear_size * pose_scale.y),
			ear_r_pos + Vector2(5 * pose_scale.x, 4),
		])
		_face_layer.draw_colored_polygon(tuft_l, accent_color)
		_face_layer.draw_colored_polygon(tuft_r, accent_color)

	# 3. Facial Triangle: eyes set low with continuous fatigue-scaled eyelid
	# TODO(phase1): Authored eyelid geometry rather than vertical ellipse squashing.
	var eye_offset_x := 10.5 * head_scale * pose_scale.x
	var eye_y := h_center.y + 2.5 * head_scale * pose_scale.y
	var eye_l_pos := Vector2(h_center.x + face_shift_x - eye_offset_x, eye_y)
	var eye_r_pos := Vector2(h_center.x + face_shift_x + eye_offset_x, eye_y)
	var eye_rx := 5.2 * eye_scale * pose_scale.x
	var eye_ry := 6.2 * eye_scale * pose_scale.y

	var lid: float = clampf((fatigue_level - 0.4) / 0.6, 0.0, 1.0) * 0.75
	var current_eye_ry: float = eye_ry * (1.0 - lid)
	if is_sleeping:
		# Authoritative rest cue: eyes fully closed while the organism sleeps.
		current_eye_ry = 0.0

	if current_eye_ry < 1.4:
		# Slit line when eyelid lowers near shut
		_face_layer.draw_line(eye_l_pos - Vector2(eye_rx, 0), eye_l_pos + Vector2(eye_rx, 0), eye_color, 2.2)
		_face_layer.draw_line(eye_r_pos - Vector2(eye_rx, 0), eye_r_pos + Vector2(eye_rx, 0), eye_color, 2.2)
	else:
		_draw_ellipse_node(_face_layer, eye_l_pos, eye_rx, current_eye_ry, eye_color)
		_draw_ellipse_node(_face_layer, eye_r_pos, eye_rx, current_eye_ry, eye_color)

		# Steered pupil reflection center
		var p_left := eye_l_pos + _gaze_offset * 0.45
		var p_right := eye_r_pos + _gaze_offset * 0.45

		# Static primary glint per eye, size eye_rx * 0.25
		var glint_offset := Vector2(1.6 * pose_scale.x, -1.8)
		var glint_rx := eye_rx * 0.25
		var glint_ry := current_eye_ry * 0.25
		_draw_ellipse_node(_face_layer, p_left + glint_offset, glint_rx, glint_ry, Color.WHITE)
		_draw_ellipse_node(_face_layer, p_right + glint_offset, glint_rx, glint_ry, Color.WHITE)

	# 4. Mouth: Tucked right between the eyes
	var mouth_pos := h_center + Vector2(face_shift_x, 5.8 * head_scale * pose_scale.y)
	if eat_animation_active:
		var chew: float = absf(sin(_anim_time * 16.0)) * 2.5 + 1.2
		_draw_ellipse_node(_face_layer, mouth_pos, 3.2 * pose_scale.x, chew, eye_color)
		for p in _munch_particles:
			var p_col: Color = p["color"]
			p_col.a = clampf(p["life"] / p["max_life"], 0.0, 1.0)
			_face_layer.draw_circle(mouth_pos + p["pos"], 2.0, p_col)
	else:
		# Single faint straight seam, no smile
		_face_layer.draw_line(mouth_pos + Vector2(-2.0, 0), mouth_pos + Vector2(2.0, 0), Color(eye_color, 0.35), 1.0)

	# 5. Diegetic Feedback (authoritative physical/dialogue state only)
	_draw_diegetic_feedback(h_center)
	_draw_micro_animations(h_center)


func _draw_diegetic_feedback(head_center: Vector2) -> void:
	match active_feedback_kind:
		"speech":
			if not suppress_legacy_speech_bubble:
				_draw_speech_bubble(last_utterance, head_center)
		"recoil":
			pass


func _draw_speech_bubble(text: String, head_center: Vector2) -> void:
	var font: Font = ThemeDB.fallback_font
	var font_size := 12
	var text_size := font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size)
	var pad := Vector2(10.0, 6.0)
	var bubble_size := text_size + pad * 2.0
	var bubble_pos := head_center + Vector2(-bubble_size.x * 0.5, -45.0 - bubble_size.y)
	var rect := Rect2(bubble_pos, bubble_size)

	# Bubble shadow and body
	_face_layer.draw_rect(rect.grow(1.5), Color(0, 0, 0, 0.25), true)
	_face_layer.draw_rect(rect, Color("#FFFDF5"), true)
	_face_layer.draw_rect(rect, Color("#EE9B00"), false, 1.5)

	# Tail pointing down
	var tail_pts := PackedVector2Array([
		Vector2(-4.0, bubble_pos.y + bubble_size.y),
		Vector2(0.0, bubble_pos.y + bubble_size.y + 6.0),
		Vector2(4.0, bubble_pos.y + bubble_size.y),
	])
	_face_layer.draw_colored_polygon(tail_pts, Color("#FFFDF5"))
	_face_layer.draw_polyline(tail_pts, Color("#EE9B00"), 1.5)

	# Text
	_face_layer.draw_string(font, bubble_pos + Vector2(pad.x, pad.y + text_size.y * 0.8), text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, Color("#2B2D42"))


# --- Helper Drawing Routines ---
func _draw_circle_shape(center: Vector2, radius: float, color: Color) -> void:
	draw_circle(center, radius, color)


func _draw_ellipse(center: Vector2, rx: float, ry: float, color: Color) -> void:
	var points := PackedVector2Array()
	var segs := 24
	for i in range(segs):
		var theta := i * TAU / segs
		points.append(center + Vector2(cos(theta) * rx, sin(theta) * ry))
	draw_colored_polygon(points, color)


func _draw_ellipse_node(node: Node2D, center: Vector2, rx: float, ry: float, color: Color) -> void:
	var points := PackedVector2Array()
	var segs := 24
	for i in range(segs):
		var theta := i * TAU / segs
		points.append(center + Vector2(cos(theta) * rx, sin(theta) * ry))
	node.draw_colored_polygon(points, color)

# --- WS-4 Grounded Micro-Animation Channels ---
# Every channel below is gated by an authoritative one-shot event window or a
# real body-state flag. When all timers are zero and the creature is awake and
# idle, these helpers return zero / draw nothing and the pose stays still.


func _is_sleepy_posture() -> bool:
	return is_sleeping or is_resting or is_exhausted


func _eat_ear_bob_px() -> float:
	# Gentle rhythmic ear perk/bob, only inside the authoritative EAT window.
	if not eat_animation_active:
		return 0.0
	return sin(_anim_time * 16.0) * 1.2


func _tart_shake_px() -> float:
	# Playful, benign horizontal head wiggle for a tart EAT outcome (WS-3).
	if _tart_wiggle_timer <= 0.0:
		return 0.0
	return sin(_anim_time * 36.0) * 2.0 * clampf(_tart_wiggle_timer / TART_WIGGLE_DURATION, 0.0, 1.0)


func _draw_engram_halos() -> void:
	# Hidden in serene Observation Mode so watching creatures feels completely calm.
	if _in_observation_mode():
		return
	# Gentle slow ease-in/ease-out halos (no rapid strobe blink).
	var center := pose_root_offset + Vector2(0.0, -6.0)
	if _engram_write_timer > 0.0:
		var u := clampf(_engram_write_timer / ENGRAM_WRITE_DURATION, 0.0, 1.0)
		var soft_fade := sin(u * PI)
		draw_arc(center, 42.0 * body_scale, 0.0, TAU, 48, Color(1.0, 0.84, 0.52, 0.22 * soft_fade), 2.0, true)
	if _engram_retrieve_timer > 0.0:
		var u := clampf(_engram_retrieve_timer / ENGRAM_RETRIEVE_DURATION, 0.0, 1.0)
		var soft_fade := sin(u * PI)
		draw_arc(center, 37.0 * body_scale, 0.0, TAU, 48, Color(0.62, 0.86, 0.92, 0.16 * soft_fade), 1.6, true)


func _draw_push_ripple() -> void:
	# Small expanding soft ring at the contact side during authoritative PUSH.
	if _push_animation_timer <= 0.0:
		return
	var t := 1.0 - clampf(_push_animation_timer / PUSH_ANIM_DURATION, 0.0, 1.0)
	var dir := Vector2(cos(current_heading), sin(current_heading))
	var contact := pose_root_offset + Vector2(0.0, 10.0) + dir * (26.0 * body_scale)
	draw_arc(contact, 5.0 + t * 13.0, 0.0, TAU, 32, Color(1.0, 1.0, 1.0, 0.28 * (1.0 - t)), 2.0, true)


func _draw_micro_animations(head_pos: Vector2) -> void:
	if is_speech_pending and not speech_bubble_visible:
		_draw_thinking_icon(head_pos)
	if _hand_feed_feedback_timer > 0.0 and not _hand_feed_feedback_text.is_empty():
		_draw_hand_feed_float(head_pos)
	if is_exhausted:
		_draw_recovering_badge(head_pos)
	if is_sleeping or is_resting:
		_draw_rest_glyphs(head_pos)
	if show_action_icons:
		_draw_action_icon(head_pos)


func _draw_hand_feed_float(head_pos: Vector2) -> void:
	var t := 1.0 - clampf(_hand_feed_feedback_timer / HAND_FEED_FEEDBACK_DURATION, 0.0, 1.0)
	var fade := clampf(_hand_feed_feedback_timer / 0.45, 0.0, 1.0)
	var font: Font = ThemeDB.fallback_font
	var font_size := 11
	var text_sz := font.get_string_size(_hand_feed_feedback_text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size)
	var pos := head_pos + Vector2(-text_sz.x * 0.5, -34.0 - t * 20.0)
	var pill := Rect2(pos - Vector2(5.0, text_sz.y), text_sz + Vector2(10.0, 6.0))
	_face_layer.draw_rect(pill, Color(0.11, 0.16, 0.12, 0.80 * fade), true)
	_face_layer.draw_rect(pill, Color(0.50, 0.72, 0.44, 0.85 * fade), false, 1.0)
	_face_layer.draw_string(font, pos + Vector2(0.0, -1.0), _hand_feed_feedback_text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, Color(0.86, 0.96, 0.78, fade))


func _draw_recovering_badge(_head_pos: Vector2) -> void:
	var font: Font = ThemeDB.fallback_font
	var txt := "recovering"
	var font_size := 10
	var text_sz := font.get_string_size(txt, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size)
	var pos := Vector2(-text_sz.x * 0.5, 31.0)
	var pill := Rect2(pos - Vector2(5.0, text_sz.y - 1.0), text_sz + Vector2(10.0, 4.0))
	_face_layer.draw_rect(pill, Color(0.14, 0.12, 0.08, 0.78), true)
	_face_layer.draw_rect(pill, Color(0.88, 0.68, 0.34, 0.75), false, 1.0)
	_face_layer.draw_string(font, pos, txt, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, Color(0.95, 0.82, 0.52, 0.95))


func _draw_thinking_icon(head_pos: Vector2) -> void:
	# Authoritative dialogue-pending indicator: shown strictly while the caretaker
	# is waiting for a reply from the backend dialogue model.
	var pos := head_pos + Vector2(6.0, -52.0)
	if _thinking_icon_tex != null:
		var sz := Vector2(36.0, 28.0)
		_face_layer.draw_texture_rect(_thinking_icon_tex, Rect2(pos - Vector2(sz.x * 0.5, sz.y), sz), false, Color(1.0, 1.0, 1.0, 0.94))
	else:
		var r := Rect2(pos + Vector2(-16.0, -22.0), Vector2(32.0, 18.0))
		_face_layer.draw_rect(r, Color("#F7F2E4"), true)
		_face_layer.draw_rect(r, Color("#5A6352"), false, 1.4)
		for i in range(3):
			_face_layer.draw_circle(pos + Vector2(-6.0 + float(i) * 6.0, -13.0), 1.8, Color("#5A6B54"))


func _draw_rest_glyphs(head_pos: Vector2) -> void:
	# Authoritative rest cue: tiny subtle drifting z marks above a sleeping or
	# resting body. Geometric glyphs only, never prose.
	var font: Font = ThemeDB.fallback_font
	var drift := fmod(_anim_time * 3.0, 4.5)
	for i in range(2):
		var p := head_pos + Vector2(9.0 + 8.0 * float(i), -30.0 - 10.0 * float(i) - drift - 2.0 * sin(_anim_time * 1.6 + float(i)))
		var col := Color(0.45, 0.45, 0.55, 0.40 if i == 0 else 0.30)
		_face_layer.draw_string(font, p, "z", HORIZONTAL_ALIGNMENT_LEFT, -1, 11 - 2 * i, col)


func _draw_action_icon(head_pos: Vector2) -> void:
	# Tiny translucent non-verbal icons, strictly grounded in authoritative
	# action windows: berry (or tart square) for EAT, chevron for PUSH, eye for
	# LOOK at a target. Never prose, never affect symbols; each icon fades out
	# with its window so idle creatures stay completely uncluttered.
	var icon_pos := head_pos + Vector2(0.0, -26.0)
	if _eat_animation_timer > 0.0:
		var eat_fade := clampf(_eat_animation_timer / EAT_ANIM_DURATION, 0.0, 1.0)
		if taste_outcome == "tart":
			_face_layer.draw_rect(Rect2(icon_pos + Vector2(-3.5, -3.5), Vector2(7.0, 7.0)), Color(1.0, 0.86, 0.40, 0.55 * eat_fade))
		else:
			_face_layer.draw_circle(icon_pos, 3.5, Color(0.95, 0.45, 0.45, 0.55 * eat_fade))
	elif _push_animation_timer > 0.0:
		var push_fade := clampf(_push_animation_timer / PUSH_ANIM_DURATION, 0.0, 1.0)
		var dir := Vector2(cos(current_heading), sin(current_heading))
		var perp := Vector2(-dir.y, dir.x)
		var col := Color(1.0, 1.0, 1.0, 0.55 * push_fade)
		var tip := icon_pos + dir * 2.0
		_face_layer.draw_polyline(PackedVector2Array([tip - dir * 5.0 - perp * 3.5, tip, tip - dir * 5.0 + perp * 3.5]), col, 1.5)
		_face_layer.draw_polyline(PackedVector2Array([tip - dir * 9.0 - perp * 2.0, tip - dir * 5.0, tip - dir * 9.0 + perp * 2.0]), col, 1.2)
	elif _look_lean_timer > 0.0 and attended_target_id != "":
		var look_fade := clampf(_look_lean_timer / LOOK_LEAN_DURATION, 0.0, 1.0)
		_draw_ellipse_node(_face_layer, icon_pos, 5.0, 3.0, Color(1.0, 1.0, 1.0, 0.35 * look_fade))
		_face_layer.draw_circle(icon_pos, 1.3, Color(0.17, 0.18, 0.26, 0.5 * look_fade))
