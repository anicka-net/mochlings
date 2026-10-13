extends Node2D

# Visual rendering and animation node for the Mochling organism
# Features plush-toy kawaii proportions, 2D spring squash-and-stretch,
# pupil gaze tracking, expressive blinking, Turing coat pattern shader,
# and diegetic thought/state emoticons.

# Coordinate transform is unified in TerrariumView; MochlingView maintains no separate scale or origin
var target_sim_pos := Vector2(3.5, 3.5)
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
var base_color := Color("#FFDFD3")
var accent_color := Color("#FF9AA2")
var eye_color := Color("#2B2D42")
var pattern_seed: int = 42

# Internal state
var current_action_verb: String = "wait"
var attended_target_id: String = ""
var action_status: String = "success"
var is_touching: bool = false
var fatigue_level: float = 0.0
var hunger_level: float = 0.0
var energy_level: float = 0.5
var curiosity_level: float = 0.5
var last_utterance: String = ""
var retrieved_memories_count: int = 0

# Animation timers and spring state
var _anim_time: float = 0.0
var _blink_timer: float = 0.0
var _is_blinking: bool = false
var _blink_progress: float = 0.0
var _next_blink_interval: float = 4.0
var _waddle_phase: float = 0.0
var _is_moving: bool = false
var _head_tilt: float = 0.0
var _recoil_timer: float = 0.0

# 2D Spring-Damper Squash & Stretch state
# Δscale_y = -k_s * v_y, Δscale_x = -Δscale_y * 0.5
var _squash_pos: float = 0.0 # scale_y delta
var _squash_vel: float = 0.0 # spring velocity
const SPRING_K: float = 150.0
const SPRING_DAMP: float = 12.0
var _prev_hop_height: float = 0.0
var _prev_screen_pos := Vector2.ZERO

# Pupil gaze steering
var _gaze_offset := Vector2.ZERO
var _target_gaze := Vector2.ZERO

# Particle systems (crumbs, thought sparks)
var _munch_particles: Array = []
var _sparkle_particles: Array = []

# Child rendering layers for shader layering
var _body_layer: Node2D
var _face_layer: Node2D
var _turing_material: ShaderMaterial = null


func _ready() -> void:
	var terrarium_view = get_parent()
	if terrarium_view and terrarium_view.has_method("sim_to_screen"):
		current_pos = terrarium_view.sim_to_screen(target_sim_pos)
		position = current_pos
	_prev_screen_pos = current_pos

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
	# Layer 3: _face_layer renders feet, ears, cheeks, eyes with gaze & mouth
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


func set_touching(touching: bool) -> void:
	is_touching = touching
	_redraw_all()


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

	# Smoothly interpolate position towards target using TerrariumView's unified coordinate transform
	var terrarium_view = get_parent()
	var dest_pixels: Vector2
	if terrarium_view and terrarium_view.has_method("sim_to_screen"):
		dest_pixels = terrarium_view.sim_to_screen(target_sim_pos)
	else:
		dest_pixels = target_sim_pos * 58.0

	var dist := current_pos.distance_to(dest_pixels)
	var vel_mag := current_velocity.length()
	_is_moving = vel_mag > 0.05 or dist > 1.5

	# Trajectory tracking
	var follow_factor := clampf(delta * 10.0, 0.0, 1.0)
	current_pos = current_pos.lerp(dest_pixels, follow_factor)
	current_pos = current_pos.move_toward(dest_pixels, delta * 30.0)
	position = current_pos

	# Smooth heading
	current_heading = lerp_angle(current_heading, target_heading, clampf(delta * 9.0, 0.0, 1.0))

	# Waddle phase & locomotion hop
	if _is_moving:
		var speed_rate := 12.0 if vel_mag <= 0.05 else clampf(vel_mag * 15.0, 8.0, 20.0)
		_waddle_phase += delta * speed_rate
	else:
		_waddle_phase = move_toward(_waddle_phase, 0.0, delta * 8.0)

	var waddle_tilt := sin(_waddle_phase) * 0.12 if _is_moving else 0.0
	_head_tilt = lerp_angle(_head_tilt, -waddle_tilt * 0.65, clampf(delta * 8.0, 0.0, 1.0))

	# --- Procedural 2D Spring-Damper Squash & Stretch ---
	var hop_amp := 5.2 if current_action_verb == "approach" else 4.0
	var cur_hop := absf(sin(_waddle_phase)) * hop_amp if _is_moving else 0.0
	var hop_vy := (cur_hop - _prev_hop_height) / maxf(delta, 0.001)
	_prev_hop_height = cur_hop

	var trans_vy := (current_pos.y - _prev_screen_pos.y) / maxf(delta, 0.001)
	_prev_screen_pos = current_pos

	# Screen coordinate velocity (up is -y)
	var eff_screen_vy := -hop_vy + trans_vy * 0.25
	var target_squash := -0.012 * eff_screen_vy

	# Action-specific squash & stretch impulses
	if current_action_verb == "eat":
		target_squash += sin(_anim_time * 16.0) * 0.07 # chewing bounce
	elif current_action_verb == "approach" and _is_moving:
		target_squash += 0.04 # forward stretch
	
	if is_touching:
		target_squash -= 0.08 # cushy compression when petted

	# Spring integration
	var spring_force := SPRING_K * (target_squash - _squash_pos) - SPRING_DAMP * _squash_vel
	_squash_vel += spring_force * delta
	_squash_pos += _squash_vel * delta
	_squash_pos = clampf(_squash_pos, -0.35, 0.45)

	# --- Eye Life: Expressive Blink Timer ---
	_blink_timer += delta
	if not _is_blinking:
		if _blink_timer >= _next_blink_interval:
			_is_blinking = true
			_blink_progress = 0.0
	else:
		_blink_progress += delta / 0.15 # 150ms smooth blink duration
		if _blink_progress >= 1.0:
			_is_blinking = false
			_blink_timer = 0.0
			_next_blink_interval = randf_range(3.2, 5.0)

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
		# Check attended target or player pointed entity
		var look_id := attended_target_id
		if look_id == "" and "pointed_entity_id" in terrarium_view:
			look_id = str(terrarium_view.pointed_entity_id)

		if look_id != "" and "entities_data" in terrarium_view:
			for ent in terrarium_view.entities_data:
				if str(ent.get("id", "")) == look_id:
					var ep: Dictionary = ent.get("position", {})
					var sim_p := Vector2(float(ep.get("x", 0.0)), float(ep.get("y", 0.0)))
					target_screen_pos = terrarium_view.sim_to_screen(sim_p)
					has_target = true
					break

	if has_target:
		var eye_center := current_pos + Vector2(0.0, -11.0)
		var dir := (target_screen_pos - eye_center).normalized()
		_target_gaze = dir * clampf(2.4 * eye_scale, 1.2, 2.8)
	else:
		if _is_moving:
			_target_gaze = Vector2(cos(current_heading), sin(current_heading) * 0.4) * 1.5
		else:
			# Slow ambient gaze wander
			var slow_t := _anim_time * 0.8
			_target_gaze = Vector2(sin(slow_t) * 1.0, cos(slow_t * 1.3) * 0.5)

	_gaze_offset = _gaze_offset.lerp(_target_gaze, clampf(delta * 9.0, 0.0, 1.0))


func _update_particles(delta: float) -> void:
	# Munch particles during EAT
	if current_action_verb == "eat":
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

	# Sparkle particles on memory retrieval or petting
	if is_touching or retrieved_memories_count > 0:
		if randf() < delta * 6.0:
			_sparkle_particles.append({
				"pos": Vector2(randf_range(-14.0, 14.0), randf_range(-25.0, -5.0)),
				"vel": Vector2(randf_range(-8.0, 8.0), randf_range(-25.0, -10.0)),
				"life": 0.65,
				"max_life": 0.65,
				"color": Color("#FFF3B0") if is_touching else Color("#A0C4FF"),
				"size": randf_range(2.0, 4.0),
			})

	var surviving_sparkles: Array = []
	for spk in _sparkle_particles:
		spk["life"] -= delta
		spk["pos"] += spk["vel"] * delta
		if spk["life"] > 0.0:
			surviving_sparkles.append(spk)
	_sparkle_particles = surviving_sparkles


func _update_shader_uniforms() -> void:
	if not _turing_material:
		return

	var scale_y := 1.0 + _squash_pos
	var scale_x := 1.0 - _squash_pos * 0.5

	var is_nesting: bool = _check_is_nesting()
	var breath_speed := 1.2 if (fatigue_level > 0.6 or is_nesting) else 2.6
	var breath: float = sin(_anim_time * breath_speed) * (0.04 if is_nesting else 0.025)

	var body_w := 25.0 * body_scale * scale_x * (1.0 - breath)
	var body_h := 21.0 * body_scale * scale_y * (1.0 + breath)
	var head_radius := 21.0 * head_scale
	var head_w := head_radius * scale_x * (1.0 - breath * 0.5)
	var head_h := head_radius * scale_y * (1.0 + breath * 0.5)

	var waddle_hop: float = absf(sin(_waddle_phase)) * (5.2 if current_action_verb == "approach" else 4.0) if _is_moving else 0.0
	var nest_dip: float = 3.5 if is_nesting else 0.0
	var root_offset := Vector2(0, -waddle_hop + nest_dip)

	var b_center := root_offset + Vector2(0.0, 4.0 * scale_y)
	var h_center := root_offset + Vector2(0.0, -11.0 * scale_y)

	_turing_material.set_shader_parameter("base_color", base_color)
	_turing_material.set_shader_parameter("accent_color", accent_color)
	_turing_material.set_shader_parameter("pattern_seed", float(pattern_seed))
	_turing_material.set_shader_parameter("pattern_intensity", 0.65)
	
	# Dynamic inner weather glow: warm peach bloom when social drive satisfied
	var glow_val := 0.85 if is_touching else clampf(energy_level * 0.35, 0.0, 0.4)
	_turing_material.set_shader_parameter("inner_weather_glow", glow_val)
	_turing_material.set_shader_parameter("fatigue_softness", clampf(fatigue_level, 0.0, 1.0))

	_turing_material.set_shader_parameter("body_center", b_center)
	_turing_material.set_shader_parameter("body_radii", Vector2(body_w, body_h))
	_turing_material.set_shader_parameter("head_center", h_center)
	_turing_material.set_shader_parameter("head_radii", Vector2(head_w, head_h))


func update_from_state(moch_data: Dictionary, player_touching: bool = false) -> void:
	if moch_data.has("position"):
		var p: Dictionary = moch_data["position"]
		target_sim_pos = Vector2(float(p.get("x", 3.5)), float(p.get("y", 3.5)))

	if moch_data.has("heading"):
		target_heading = float(moch_data["heading"])

	if moch_data.has("velocity"):
		var v: Dictionary = moch_data["velocity"]
		current_velocity = Vector2(float(v.get("x", 0.0)), float(v.get("y", 0.0)))

	if moch_data.has("motor_mode"):
		motor_mode = str(moch_data["motor_mode"])

	if moch_data.has("action"):
		var act: Dictionary = moch_data["action"]
		current_action_verb = str(act.get("verb", "wait"))
		var raw_tid = act.get("target_id")
		attended_target_id = str(raw_tid) if (raw_tid != null and str(raw_tid) != "<null>") else ""

	if moch_data.has("action_status"):
		var new_status := str(moch_data["action_status"])
		if new_status in ["rejected", "illegal"] and action_status != new_status:
			_recoil_timer = 0.55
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

	is_touching = player_touching

	# Update phenotype appearance
	if moch_data.has("appearance"):
		var app: Dictionary = moch_data["appearance"]
		body_scale = float(app.get("body_scale", 1.0))
		head_scale = float(app.get("head_scale", 1.25))
		eye_scale = float(app.get("eye_scale", 1.15))
		ear_shape = str(app.get("ear_shape", "tuft"))
		ear_size = float(app.get("ear_size", 0.90))
		tail_shape = str(app.get("tail_shape", "puff"))
		pattern_seed = int(app.get("pattern_seed", 42))
		if app.has("base_color"):
			base_color = Color(app["base_color"])
		if app.has("accent_color"):
			accent_color = Color(app["accent_color"])
		if app.has("eye_color"):
			eye_color = Color(app["eye_color"])

	if moch_data.has("last_utterance") and moch_data["last_utterance"] != null:
		last_utterance = str(moch_data["last_utterance"])
	else:
		last_utterance = ""


func _check_is_nesting() -> bool:
	var terrarium_view = get_parent()
	if terrarium_view and "nest_center" in terrarium_view and "nest_radius" in terrarium_view:
		if target_sim_pos.distance_to(terrarium_view.nest_center) <= (terrarium_view.nest_radius * 1.1) and motor_mode == "stopped":
			return true
	return false


# --- LAYER 1: Shadow & Tail (Drawn directly by MochlingView behind body) ---
func _draw() -> void:
	var is_nesting := _check_is_nesting()
	var nest_dip: float = 3.5 if is_nesting else 0.0
	var waddle_hop: float = absf(sin(_waddle_phase)) * (5.2 if current_action_verb == "approach" else 4.0) if _is_moving else 0.0

	var scale_y := 1.0 + _squash_pos
	var scale_x := 1.0 - _squash_pos * 0.5

	var recoil_offset := Vector2.ZERO
	if _recoil_timer > 0.0:
		var recoil_norm := _recoil_timer / 0.55
		recoil_offset = Vector2(-sin(current_heading) * 6.0, -cos(current_heading) * 6.0) * recoil_norm
	elif current_action_verb == "push":
		var push_phase: float = sin(_anim_time * 12.0) * 3.5
		recoil_offset = Vector2(cos(current_heading), sin(current_heading)) * push_phase

	var root_offset := Vector2(0, -waddle_hop + nest_dip) + recoil_offset

	# 1. Ground Drop Shadow (Anchored to ground platform level, does not fly into air on hop)
	var shadow_elevation_shrink := clampf(1.0 - waddle_hop * 0.04, 0.72, 1.0)
	var shadow_alpha := clampf(0.22 - waddle_hop * 0.015, 0.12, 0.22)
	var shadow_pos := Vector2(0, 18.0 + nest_dip)
	_draw_ellipse(
		shadow_pos,
		24.0 * body_scale * scale_x * shadow_elevation_shrink,
		8.0 * body_scale * shadow_elevation_shrink,
		Color(0.0, 0.0, 0.0, shadow_alpha)
	)

	# 2. Tail (rendered behind body)
	var tail_wiggle: float = sin(_anim_time * 4.0) * 4.0
	if _is_moving:
		tail_wiggle += sin(_waddle_phase) * 6.0
	var tail_pos := root_offset + Vector2(-18.0 * body_scale * scale_x, (2.0 + tail_wiggle) * scale_y)
	if tail_shape == "curled":
		_draw_ellipse(tail_pos, 7.0 * scale_x, 10.0 * scale_y, accent_color)
	else: # puff
		_draw_circle_shape(tail_pos, 8.0 * body_scale * scale_x, accent_color)
		_draw_circle_shape(tail_pos + Vector2(2, 0), 5.0 * body_scale * scale_x, base_color)


# --- LAYER 2: Torso & Head (Drawn by _body_layer with Turing Coat Shader) ---
func _on_draw_body() -> void:
	var is_nesting := _check_is_nesting()
	var nest_dip: float = 3.5 if is_nesting else 0.0
	var waddle_hop: float = absf(sin(_waddle_phase)) * (5.2 if current_action_verb == "approach" else 4.0) if _is_moving else 0.0

	var scale_y := 1.0 + _squash_pos
	var scale_x := 1.0 - _squash_pos * 0.5

	var recoil_offset := Vector2.ZERO
	if _recoil_timer > 0.0:
		var recoil_norm := _recoil_timer / 0.55
		recoil_offset = Vector2(-sin(current_heading) * 6.0, -cos(current_heading) * 6.0) * recoil_norm

	var root_offset := Vector2(0, -waddle_hop + nest_dip) + recoil_offset

	var breath_speed := 1.2 if (fatigue_level > 0.6 or is_nesting) else 2.6
	var breath: float = sin(_anim_time * breath_speed) * (0.04 if is_nesting else 0.025)

	var body_w := 25.0 * body_scale * scale_x * (1.0 - breath)
	var body_h := 21.0 * body_scale * scale_y * (1.0 + breath)
	var head_radius := 21.0 * head_scale
	var head_w := head_radius * scale_x * (1.0 - breath * 0.5)
	var head_h := head_radius * scale_y * (1.0 + breath * 0.5)

	var b_center := root_offset + Vector2(0.0, 4.0 * scale_y)
	var h_center := root_offset + Vector2(0.0, -11.0 * scale_y)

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


# --- LAYER 3: Feet, Ears, Facial Triangle, Emotes, Speech (Drawn on top) ---
func _on_draw_face() -> void:
	var is_nesting := _check_is_nesting()
	var nest_dip: float = 3.5 if is_nesting else 0.0
	var waddle_hop: float = absf(sin(_waddle_phase)) * (5.2 if current_action_verb == "approach" else 4.0) if _is_moving else 0.0

	var scale_y := 1.0 + _squash_pos
	var scale_x := 1.0 - _squash_pos * 0.5

	var recoil_offset := Vector2.ZERO
	if _recoil_timer > 0.0:
		var recoil_norm := _recoil_timer / 0.55
		recoil_offset = Vector2(-sin(current_heading) * 6.0, -cos(current_heading) * 6.0) * recoil_norm

	var root_offset := Vector2(0, -waddle_hop + nest_dip) + recoil_offset
	var h_center := root_offset + Vector2(0.0, -11.0 * scale_y)
	var head_radius := 21.0 * head_scale
	var head_h := head_radius * scale_y

	# 1. Waddling Feet
	var foot_l_y: float = (14.0 + sin(_waddle_phase) * 4.0) * scale_y
	var foot_r_y: float = (14.0 - sin(_waddle_phase) * 4.0) * scale_y
	_draw_ellipse_node(_face_layer, root_offset + Vector2(-10.0 * scale_x, foot_l_y), 7.0 * scale_x, 5.0 * scale_y, accent_color)
	_draw_ellipse_node(_face_layer, root_offset + Vector2(10.0 * scale_x, foot_r_y), 7.0 * scale_x, 5.0 * scale_y, accent_color)

	# 2. Ears / Tufts on top of head
	var ear_dist: float = 12.0 * head_scale * scale_x
	var ear_perk: float = -3.0 if current_action_verb == "look" else 0.0
	var ear_l_pos := h_center + Vector2(-ear_dist, -head_h * 0.78 + ear_perk)
	var ear_r_pos := h_center + Vector2(ear_dist, -head_h * 0.78 + ear_perk)
	var ear_twitch: float = sin(_anim_time * 5.0) * 1.5 if is_touching else 0.0

	if ear_shape == "round":
		_face_layer.draw_circle(ear_l_pos + Vector2(0, ear_twitch), 8.0 * ear_size * scale_x, accent_color)
		_face_layer.draw_circle(ear_r_pos - Vector2(0, ear_twitch), 8.0 * ear_size * scale_x, accent_color)
	elif ear_shape == "floppy":
		_draw_ellipse_node(_face_layer, ear_l_pos + Vector2(-3, 6 + ear_twitch), 6.0 * ear_size * scale_x, 10.0 * ear_size * scale_y, accent_color)
		_draw_ellipse_node(_face_layer, ear_r_pos + Vector2(3, 6 - ear_twitch), 6.0 * ear_size * scale_x, 10.0 * ear_size * scale_y, accent_color)
	else: # tuft
		var tuft_l := PackedVector2Array([
			ear_l_pos + Vector2(-5 * scale_x, 4),
			ear_l_pos + Vector2(0, (-10.0 * ear_size + ear_twitch) * scale_y),
			ear_l_pos + Vector2(5 * scale_x, 4),
		])
		var tuft_r := PackedVector2Array([
			ear_r_pos + Vector2(-5 * scale_x, 4),
			ear_r_pos + Vector2(0, (-10.0 * ear_size - ear_twitch) * scale_y),
			ear_r_pos + Vector2(5 * scale_x, 4),
		])
		_face_layer.draw_colored_polygon(tuft_l, accent_color)
		_face_layer.draw_colored_polygon(tuft_r, accent_color)

	# 3. Soft Plush Cheeks (Warm bloom when social drive satisfied)
	var cheek_dist := 13.5 * head_scale * scale_x
	var cheek_l := h_center + Vector2(-cheek_dist, 4.5 * scale_y)
	var cheek_r := h_center + Vector2(cheek_dist, 4.5 * scale_y)
	var blush_pulse := sin(_anim_time * 4.0) * 0.08 if is_touching else 0.0
	var blush_alpha := (0.75 + blush_pulse) if is_touching else (0.50 if curiosity_level > 0.7 else 0.38)
	var cheek_color := Color(accent_color.r, accent_color.g, accent_color.b, clampf(blush_alpha, 0.0, 1.0))
	_draw_ellipse_node(_face_layer, cheek_l, 6.8 * scale_x, 4.5 * scale_y, cheek_color)
	_draw_ellipse_node(_face_layer, cheek_r, 6.8 * scale_x, 4.5 * scale_y, cheek_color)

	# 4. The Facial Triangle: Two large, glossy oval eyes set wide apart and low
	var eye_offset_x := 10.5 * head_scale * scale_x
	var eye_y := h_center.y + 2.5 * head_scale * scale_y
	var eye_l_pos := Vector2(h_center.x - eye_offset_x, eye_y)
	var eye_r_pos := Vector2(h_center.x + eye_offset_x, eye_y)
	var eye_rx := 5.2 * eye_scale * scale_x
	var eye_ry := 6.2 * eye_scale * scale_y

	# Calculate smooth blink scale
	var blink_factor := 1.0
	if _is_blinking:
		blink_factor = 1.0 - sin(_blink_progress * PI) * 0.92

	# Sleepy droop on high fatigue
	if fatigue_level > 0.65:
		var droop := clampf((fatigue_level - 0.65) / 0.35, 0.0, 1.0)
		blink_factor = minf(blink_factor, 1.0 - droop * 0.55)

	var current_eye_ry := eye_ry * blink_factor

	if is_nesting or (fatigue_level > 0.88 and not _is_moving):
		# Serene closed sleeping arcs
		_face_layer.draw_arc(eye_l_pos, eye_rx, 0.1, PI - 0.1, 12, eye_color, 2.2)
		_face_layer.draw_arc(eye_r_pos, eye_rx, 0.1, PI - 0.1, 12, eye_color, 2.2)
	elif _recoil_timer > 0.0:
		# Displeased squint (> <)
		_face_layer.draw_line(eye_l_pos + Vector2(-3, -2), eye_l_pos + Vector2(3, 0), eye_color, 2.2)
		_face_layer.draw_line(eye_l_pos + Vector2(-3, 2), eye_l_pos + Vector2(3, 0), eye_color, 2.2)
		_face_layer.draw_line(eye_r_pos + Vector2(3, -2), eye_r_pos + Vector2(-3, 0), eye_color, 2.2)
		_face_layer.draw_line(eye_r_pos + Vector2(3, 2), eye_r_pos + Vector2(-3, 0), eye_color, 2.2)
	elif current_eye_ry < 1.4:
		# Mid-blink eye slit
		_face_layer.draw_line(eye_l_pos - Vector2(eye_rx, 0), eye_l_pos + Vector2(eye_rx, 0), eye_color, 2.2)
		_face_layer.draw_line(eye_r_pos - Vector2(eye_rx, 0), eye_r_pos + Vector2(eye_rx, 0), eye_color, 2.2)
	else:
		# Large glossy eyes with pupil gaze steering
		_draw_ellipse_node(_face_layer, eye_l_pos, eye_rx, current_eye_ry, eye_color)
		_draw_ellipse_node(_face_layer, eye_r_pos, eye_rx, current_eye_ry, eye_color)

		# Steered pupil reflection center
		var p_left := eye_l_pos + _gaze_offset * 0.45
		var p_right := eye_r_pos + _gaze_offset * 0.45

		# Glossy Specular Glints: Primary bobbing highlight (upper right)
		var glint_bob := Vector2(sin(_anim_time * 3.2) * 0.35, cos(_anim_time * 2.8) * 0.25)
		var glint_offset := Vector2(1.6 * scale_x, -1.8 * blink_factor) + glint_bob
		_draw_ellipse_node(_face_layer, p_left + glint_offset, eye_rx * 0.36, current_eye_ry * 0.36, Color.WHITE)
		_draw_ellipse_node(_face_layer, p_right + glint_offset, eye_rx * 0.36, current_eye_ry * 0.36, Color.WHITE)

		# Secondary glint: tiny sharp glint (lower left)
		var glint_sec := Vector2(-1.3 * scale_x, 1.4 * blink_factor)
		_draw_ellipse_node(_face_layer, p_left + glint_sec, eye_rx * 0.18, current_eye_ry * 0.18, Color.WHITE)
		_draw_ellipse_node(_face_layer, p_right + glint_sec, eye_rx * 0.18, current_eye_ry * 0.18, Color.WHITE)

	# 5. Mouth: Tucked right between the eyes
	var mouth_pos := h_center + Vector2(0.0, 5.8 * head_scale * scale_y)
	if current_action_verb == "eat":
		var chew: float = absf(sin(_anim_time * 16.0)) * 2.5 + 1.2
		_draw_ellipse_node(_face_layer, mouth_pos, 3.2 * scale_x, chew, eye_color)
		for p in _munch_particles:
			var p_col: Color = p["color"]
			p_col.a = clampf(p["life"] / p["max_life"], 0.0, 1.0)
			_face_layer.draw_circle(mouth_pos + p["pos"], 2.0, p_col)
	elif _recoil_timer > 0.0:
		_face_layer.draw_line(mouth_pos + Vector2(-3, 0), mouth_pos + Vector2(-1, 2), eye_color, 1.8)
		_face_layer.draw_line(mouth_pos + Vector2(-1, 2), mouth_pos + Vector2(1, -1), eye_color, 1.8)
		_face_layer.draw_line(mouth_pos + Vector2(1, -1), mouth_pos + Vector2(3, 1), eye_color, 1.8)
	else:
		# Tiny cute cat mouth (w shape)
		_face_layer.draw_line(mouth_pos + Vector2(-2.5, 0), mouth_pos + Vector2(-1.0, 1.2), eye_color, 1.5)
		_face_layer.draw_line(mouth_pos + Vector2(-1.0, 1.2), mouth_pos, eye_color, 1.5)
		_face_layer.draw_line(mouth_pos, mouth_pos + Vector2(1.0, 1.2), eye_color, 1.5)
		_face_layer.draw_line(mouth_pos + Vector2(1.0, 1.2), mouth_pos + Vector2(2.5, 0), eye_color, 1.5)

	# 6. Render Floating Sparkles (memory retrieval / touch)
	for spk in _sparkle_particles:
		var spk_col: Color = spk["color"]
		spk_col.a = clampf(spk["life"] / spk["max_life"], 0.0, 1.0)
		_draw_sparkle_node(_face_layer, h_center + spk["pos"], spk["size"], spk_col)

	# 7. Diegetic Feedback & Thought Bubbles
	_draw_diegetic_feedback(h_center)


func _draw_diegetic_feedback(head_center: Vector2) -> void:
	# Priority 1: Spoken dialogue utterance
	if last_utterance != "":
		_draw_speech_bubble(last_utterance, head_center)
		return

	# Priority 2: Caretaker touch happiness
	if is_touching:
		var touch_bounce: float = sin(_anim_time * 4.0) * 2.5
		var heart_pos := head_center + Vector2(0.0, -32.0 - touch_bounce)
		_draw_heart_icon(_face_layer, heart_pos, 7.0, Color("#FF85A1"))
		return

	# Priority 3: Displeasure / recoil sweat drop
	if _recoil_timer > 0.0:
		var sweat_pos := head_center + Vector2(16.0, -18.0)
		_face_layer.draw_circle(sweat_pos, 3.5, Color("#48CAE4"))
		_face_layer.draw_colored_polygon(PackedVector2Array([
			sweat_pos + Vector2(-3.5, 0),
			sweat_pos + Vector2(0, -6.0),
			sweat_pos + Vector2(3.5, 0),
		]), Color("#48CAE4"))
		return

	# Priority 4: Sleepy / fatigue ("z Z z")
	if fatigue_level > 0.70 or _check_is_nesting():
		var z_time := fmod(_anim_time * 0.8, 1.0)
		var z_pos := head_center + Vector2(14.0 + sin(_anim_time * 2.0) * 4.0, -26.0 - z_time * 18.0)
		var z_col := Color(0.7, 0.8, 0.95, 1.0 - z_time)
		var font: Font = ThemeDB.fallback_font
		_face_layer.draw_string(font, z_pos, "zZz", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, z_col)
		return

	# Priority 5: Hungry thought bubble (soft red berry icon)
	if hunger_level > 0.60 or current_action_verb == "eat":
		var tb_pos := head_center + Vector2(0.0, -34.0 + sin(_anim_time * 3.0) * 2.0)
		_draw_thought_bubble_frame(_face_layer, tb_pos, Vector2(20.0, 16.0))
		# Draw mini sweet berry inside thought bubble
		_face_layer.draw_circle(tb_pos, 4.5, Color("#E63946"))
		_face_layer.draw_circle(tb_pos + Vector2(-1.2, -1.2), 1.6, Color.WHITE)
		_face_layer.draw_line(tb_pos + Vector2(0, -4.5), tb_pos + Vector2(1.5, -7.0), Color("#588157"), 1.5)
		return

	# Priority 6: Looking / novelty question mark
	if current_action_verb == "look" or curiosity_level > 0.75:
		var q_pos := head_center + Vector2(0.0, -34.0 + sin(_anim_time * 3.5) * 2.0)
		_draw_thought_bubble_frame(_face_layer, q_pos, Vector2(18.0, 16.0))
		var font: Font = ThemeDB.fallback_font
		_face_layer.draw_string(font, q_pos + Vector2(-3.5, 4.0), "?", HORIZONTAL_ALIGNMENT_CENTER, -1, 13, Color("#2B2D42"))


func _draw_thought_bubble_frame(target: Node2D, center: Vector2, size: Vector2) -> void:
	# Thought bubble body and little trailing puff circles
	var rect := Rect2(center - size * 0.5, size)
	target.draw_rect(rect.grow(1.2), Color(0, 0, 0, 0.22), true)
	target.draw_rect(rect, Color("#FFFDF5"), true)
	target.draw_rect(rect, Color("#EE9B00"), false, 1.4)

	# Drifting thought stems
	var p1 := center + Vector2(-size.x * 0.2, size.y * 0.5 + 4.0)
	var p2 := center + Vector2(-size.x * 0.35, size.y * 0.5 + 8.0)
	target.draw_circle(p1, 2.5, Color("#FFFDF5"))
	target.draw_circle(p1, 2.5, Color("#EE9B00"), false, 1.2)
	target.draw_circle(p2, 1.6, Color("#FFFDF5"))
	target.draw_circle(p2, 1.6, Color("#EE9B00"), false, 1.2)


func _draw_heart_icon(target: Node2D, center: Vector2, size: float, color: Color) -> void:
	var r := size * 0.45
	target.draw_circle(center + Vector2(-r * 0.8, -r * 0.3), r, color)
	target.draw_circle(center + Vector2(r * 0.8, -r * 0.3), r, color)
	var tri := PackedVector2Array([
		center + Vector2(-r * 1.5, -r * 0.1),
		center + Vector2(r * 1.5, -r * 0.1),
		center + Vector2(0.0, size * 0.9),
	])
	target.draw_colored_polygon(tri, color)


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


func _draw_sparkle_node(node: Node2D, center: Vector2, size: float, color: Color) -> void:
	var poly := PackedVector2Array([
		center + Vector2(0, -size),
		center + Vector2(size * 0.3, -size * 0.3),
		center + Vector2(size, 0),
		center + Vector2(size * 0.3, size * 0.3),
		center + Vector2(0, size),
		center + Vector2(-size * 0.3, size * 0.3),
		center + Vector2(-size, 0),
		center + Vector2(-size * 0.3, -size * 0.3),
	])
	node.draw_colored_polygon(poly, color)
