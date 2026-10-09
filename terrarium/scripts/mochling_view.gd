extends Node2D

# Visual rendering and animation node for the Mochling organism

# Coordinate transform is unified in TerrariumView; MochlingView maintains no separate scale or origin
var target_sim_pos := Vector2(3.5, 3.5)
var current_pos := Vector2.ZERO
var target_heading: float = 0.0
var current_heading: float = 0.0
var current_velocity := Vector2.ZERO
var motor_mode: String = "stopped"

# Phenotype parameters from protocol
var body_scale: float = 1.0
var head_scale: float = 1.25
var eye_scale: float = 1.15
var ear_shape: String = "tuft"
var ear_size: float = 0.90
var tail_shape: String = "puff"
var base_color := Color("#FFDFD3")
var accent_color := Color("#FF9AA2")
var eye_color := Color("#2B2D42")

# Internal state
var current_action_verb: String = "wait"
var action_status: String = "success"
var is_touching: bool = false
var fatigue_level: float = 0.0
var hunger_level: float = 0.0
var last_utterance: String = ""

# Animation timers and state
var _anim_time: float = 0.0
var _blink_timer: float = 0.0
var _is_blinking: bool = false
var _waddle_phase: float = 0.0
var _is_moving: bool = false
var _head_tilt: float = 0.0
var _recoil_timer: float = 0.0
var _munch_particles: Array = []


func _ready() -> void:
	var terrarium_view = get_parent()
	if terrarium_view and terrarium_view.has_method("sim_to_screen"):
		current_pos = terrarium_view.sim_to_screen(target_sim_pos)
		position = current_pos


func set_touching(touching: bool) -> void:
	is_touching = touching
	queue_redraw()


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

	# Smooth continuous trajectory: combination of proportional lerp and minimum linear tracking
	var follow_factor := clampf(delta * 10.0, 0.0, 1.0)
	current_pos = current_pos.lerp(dest_pixels, follow_factor)
	current_pos = current_pos.move_toward(dest_pixels, delta * 30.0)
	position = current_pos

	# Smoothly interpolate heading
	current_heading = lerp_angle(current_heading, target_heading, clampf(delta * 9.0, 0.0, 1.0))

	# Velocity-driven waddle animation
	if _is_moving:
		var speed_rate := 12.0 if vel_mag <= 0.05 else clampf(vel_mag * 15.0, 8.0, 20.0)
		_waddle_phase += delta * speed_rate
	else:
		_waddle_phase = move_toward(_waddle_phase, 0.0, delta * 8.0)

	# Head stabilization: head counter-rotates body waddle tilt to keep gaze steady
	var waddle_tilt := sin(_waddle_phase) * 0.12 if _is_moving else 0.0
	_head_tilt = lerp_angle(_head_tilt, -waddle_tilt * 0.65, clampf(delta * 8.0, 0.0, 1.0))

	# Update munch particles if eating
	if current_action_verb == "eat":
		if randf() < delta * 12.0:
			_munch_particles.append({
				"pos": Vector2(randf_range(-6.0, 6.0), 2.0),
				"vel": Vector2(randf_range(-15.0, 15.0), randf_range(-20.0, 5.0)),
				"life": 0.45,
				"max_life": 0.45,
				"color": Color("#FFE066").lerp(Color("#FF9AA2"), randf()),
			})
	
	# Age munch particles
	var surviving_particles: Array = []
	for p in _munch_particles:
		p["life"] -= delta
		p["pos"] += p["vel"] * delta
		p["vel"].y += 40.0 * delta # gentle gravity
		if p["life"] > 0.0:
			surviving_particles.append(p)
	_munch_particles = surviving_particles

	# Blinking logic (blink every 3.5 - 5 seconds)
	_blink_timer += delta
	if not _is_blinking and _blink_timer >= 4.0:
		_is_blinking = true
		_blink_timer = 0.0
	elif _is_blinking and _blink_timer >= 0.15:
		_is_blinking = false
		_blink_timer = 0.0

	queue_redraw()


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
		current_action_verb = str(moch_data["action"].get("verb", "wait"))

	if moch_data.has("action_status"):
		var new_status := str(moch_data["action_status"])
		if new_status in ["rejected", "illegal"] and action_status != new_status:
			_recoil_timer = 0.55
		action_status = new_status

	if moch_data.has("body"):
		var b: Dictionary = moch_data["body"]
		fatigue_level = float(b.get("fatigue", 0.0))
		hunger_level = float(b.get("hunger", 0.0))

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


func _draw() -> void:
	var is_nesting: bool = false
	var terrarium_view = get_parent()
	if terrarium_view and "nest_center" in terrarium_view and "nest_radius" in terrarium_view:
		if target_sim_pos.distance_to(terrarium_view.nest_center) <= (terrarium_view.nest_radius * 1.1) and motor_mode == "stopped":
			is_nesting = true

	# Calculate breathing squish, waddle tilt, and recoil offset
	var breath_speed := 1.5 if is_nesting else 2.8
	var breath: float = sin(_anim_time * breath_speed) * (0.05 if is_nesting else 0.03)
	var waddle_tilt: float = sin(_waddle_phase) * 0.12
	var waddle_hop: float = absf(sin(_waddle_phase)) * 4.0

	var recoil_offset := Vector2.ZERO
	if _recoil_timer > 0.0:
		var recoil_norm := _recoil_timer / 0.55
		recoil_offset = Vector2(-sin(current_heading) * 6.0, -cos(current_heading) * 6.0) * recoil_norm
	elif current_action_verb == "push":
		# Physical effort forward nudge
		var push_phase: float = sin(_anim_time * 12.0) * 3.5
		recoil_offset = Vector2(cos(current_heading), sin(current_heading)) * push_phase

	var nest_dip: float = 3.5 if is_nesting else 0.0
	var root_offset := Vector2(0, -waddle_hop + nest_dip) + recoil_offset

	# 1. Soft Shadow under creature
	_draw_ellipse(Vector2(0, 18 + nest_dip), 24.0 * body_scale, 8.0 * body_scale, Color(0.0, 0.0, 0.0, 0.20))

	# 2. Tail (rendered behind body)
	var tail_wiggle: float = sin(_anim_time * 4.0) * 4.0
	if _is_moving:
		tail_wiggle += sin(_waddle_phase) * 6.0
	var tail_pos := root_offset + Vector2(-18.0 * body_scale, 2.0 + tail_wiggle)
	if tail_shape == "curled":
		_draw_ellipse(tail_pos, 7.0, 10.0, accent_color)
	else: # puff
		_draw_circle_shape(tail_pos, 8.0 * body_scale, accent_color)
		_draw_circle_shape(tail_pos + Vector2(2, 0), 5.0 * body_scale, base_color)

	# 3. Waddling Feet
	var foot_l_y: float = 14.0 + sin(_waddle_phase) * 4.0
	var foot_r_y: float = 14.0 - sin(_waddle_phase) * 4.0
	_draw_ellipse(root_offset + Vector2(-10.0, foot_l_y), 7.0, 5.0, accent_color)
	_draw_ellipse(root_offset + Vector2(10.0, foot_r_y), 7.0, 5.0, accent_color)

	# 4. Main Body (Plump round pill)
	var body_w := 26.0 * body_scale * (1.0 - breath)
	var body_h := 22.0 * body_scale * (1.0 + breath)
	_draw_ellipse(root_offset + Vector2(0, 4), body_w, body_h, base_color)
	# Subtle bottom belly shading
	_draw_ellipse(root_offset + Vector2(0, 8), body_w * 0.8, body_h * 0.5, accent_color.lerp(base_color, 0.65))

	# 5. Chibi Head (With stabilized posture)
	var head_center := root_offset + Vector2(0, -12.0)
	var head_radius := 20.0 * head_scale
	var head_w := head_radius * (1.0 - breath * 0.5)
	var head_h := head_radius * (1.0 + breath * 0.5)
	_draw_ellipse(head_center, head_w, head_h, base_color)

	# 6. Ears / Tufts on top of head (perk forward when LOOK)
	var ear_dist: float = 12.0 * head_scale
	var ear_perk: float = -3.0 if current_action_verb == "look" else 0.0
	var ear_l_pos := head_center + Vector2(-ear_dist, -head_h * 0.8 + ear_perk)
	var ear_r_pos := head_center + Vector2(ear_dist, -head_h * 0.8 + ear_perk)
	var ear_twitch: float = sin(_anim_time * 5.0) * 1.5 if is_touching else 0.0

	if ear_shape == "round":
		_draw_circle_shape(ear_l_pos + Vector2(0, ear_twitch), 8.0 * ear_size, accent_color)
		_draw_circle_shape(ear_r_pos - Vector2(0, ear_twitch), 8.0 * ear_size, accent_color)
	elif ear_shape == "floppy":
		_draw_ellipse(ear_l_pos + Vector2(-3, 6 + ear_twitch), 6.0 * ear_size, 10.0 * ear_size, accent_color)
		_draw_ellipse(ear_r_pos + Vector2(3, 6 - ear_twitch), 6.0 * ear_size, 10.0 * ear_size, accent_color)
	else: # tuft
		var tuft_l := PackedVector2Array([
			ear_l_pos + Vector2(-5, 4),
			ear_l_pos + Vector2(0, -10 * ear_size + ear_twitch),
			ear_l_pos + Vector2(5, 4),
		])
		var tuft_r := PackedVector2Array([
			ear_r_pos + Vector2(-5, 4),
			ear_r_pos + Vector2(0, -10 * ear_size - ear_twitch),
			ear_r_pos + Vector2(5, 4),
		])
		draw_colored_polygon(tuft_l, accent_color)
		draw_colored_polygon(tuft_r, accent_color)

	# 7. Cheeks (Soft blush ellipses)
	var cheek_l := head_center + Vector2(-12.0 * head_scale, 3.0)
	var cheek_r := head_center + Vector2(12.0 * head_scale, 3.0)
	var blush_alpha := 0.65 if is_touching else 0.40
	var cheek_color := Color(accent_color.r, accent_color.g, accent_color.b, blush_alpha)
	_draw_ellipse(cheek_l, 6.0, 4.0, cheek_color)
	_draw_ellipse(cheek_r, 6.0, 4.0, cheek_color)

	# 8. Eyes (Expressive, blinking, state-dependent)
	var eye_offset_x := 8.0 * head_scale
	var eye_l_pos := head_center + Vector2(-eye_offset_x, -3.0)
	var eye_r_pos := head_center + Vector2(eye_offset_x, -3.0)
	var eye_rad := 4.8 * eye_scale

	if _is_blinking or fatigue_level > 0.85 or is_nesting:
		# Sleepy / resting arc
		draw_arc(eye_l_pos, eye_rad, 0.1, PI - 0.1, 8, eye_color, 2.0)
		draw_arc(eye_r_pos, eye_rad, 0.1, PI - 0.1, 8, eye_color, 2.0)
	elif _recoil_timer > 0.0:
		# Displeased / recoil squint (angled lines > <)
		draw_line(eye_l_pos + Vector2(-3, -2), eye_l_pos + Vector2(3, 0), eye_color, 2.0)
		draw_line(eye_l_pos + Vector2(-3, 2), eye_l_pos + Vector2(3, 0), eye_color, 2.0)
		draw_line(eye_r_pos + Vector2(3, -2), eye_r_pos + Vector2(-3, 0), eye_color, 2.0)
		draw_line(eye_r_pos + Vector2(3, 2), eye_r_pos + Vector2(-3, 0), eye_color, 2.0)
	else:
		# Open expressive eyes
		_draw_circle_shape(eye_l_pos, eye_rad, eye_color)
		_draw_circle_shape(eye_r_pos, eye_rad, eye_color)
		# Sparkle highlight (top-right of pupil)
		_draw_circle_shape(eye_l_pos + Vector2(1.5, -1.5), eye_rad * 0.38, Color.WHITE)
		_draw_circle_shape(eye_r_pos + Vector2(1.5, -1.5), eye_rad * 0.38, Color.WHITE)
		# Secondary tiny sparkle (bottom-left)
		_draw_circle_shape(eye_l_pos + Vector2(-1.2, 1.2), eye_rad * 0.18, Color.WHITE)
		_draw_circle_shape(eye_r_pos + Vector2(-1.2, 1.2), eye_rad * 0.18, Color.WHITE)

	# 9. Mouth (Chewing animation during EAT)
	var mouth_pos := head_center + Vector2(0, 4.0)
	if current_action_verb == "eat":
		var chew: float = absf(sin(_anim_time * 16.0)) * 2.5 + 1.5
		_draw_ellipse(mouth_pos, 3.0, chew, eye_color)
		# Draw active munch crumb particles
		for p in _munch_particles:
			var p_col: Color = p["color"]
			p_col.a = clampf(p["life"] / p["max_life"], 0.0, 1.0)
			draw_circle(mouth_pos + p["pos"], 2.0, p_col)
	elif _recoil_timer > 0.0:
		# Wobbly wavy line for rejection
		draw_line(mouth_pos + Vector2(-3, 0), mouth_pos + Vector2(-1, 2), eye_color, 1.5)
		draw_line(mouth_pos + Vector2(-1, 2), mouth_pos + Vector2(1, -1), eye_color, 1.5)
		draw_line(mouth_pos + Vector2(1, -1), mouth_pos + Vector2(3, 1), eye_color, 1.5)
	else:
		# Tiny dot nose / soft cat mouth
		draw_line(mouth_pos + Vector2(-2, 0), mouth_pos, eye_color, 1.5)
		draw_line(mouth_pos, mouth_pos + Vector2(2, 0), eye_color, 1.5)

	# 10. Emotes & Feedback
	if _recoil_timer > 0.0:
		# Displeased sweat drop
		var sweat_pos := head_center + Vector2(16.0, -18.0)
		draw_circle(sweat_pos, 3.5, Color("#48CAE4"))
		draw_colored_polygon(PackedVector2Array([
			sweat_pos + Vector2(-3.5, 0),
			sweat_pos + Vector2(0, -6.0),
			sweat_pos + Vector2(3.5, 0),
		]), Color("#48CAE4"))
	elif is_touching:
		var touch_bounce: float = sin(_anim_time * 4.0) * 2.0
		var touch_pos := head_center + Vector2(0.0, -30.0 - touch_bounce)
		_draw_touch_glow(touch_pos, 6.0, Color("#FFEAA7"))
	elif current_action_verb == "eat":
		var spk := head_center + Vector2(16.0, -20.0)
		_draw_sparkle(spk, 5.0, Color("#FFE066"))
	elif current_action_verb == "look":
		var bubble := head_center + Vector2(0, -28.0)
		_draw_circle_shape(bubble, 4.0, Color("#90E0EF"))
		_draw_circle_shape(bubble + Vector2(-1.5, -1.5), 1.5, Color.WHITE)

	if last_utterance != "":
		_draw_speech_bubble(last_utterance)


func _draw_speech_bubble(text: String) -> void:
	var font: Font = ThemeDB.fallback_font
	var font_size := 12
	var text_size := font.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size)
	var pad := Vector2(10.0, 6.0)
	var bubble_size := text_size + pad * 2.0
	var bubble_pos := Vector2(-bubble_size.x * 0.5, -60.0 - bubble_size.y)
	var rect := Rect2(bubble_pos, bubble_size)

	# Bubble shadow and body
	draw_rect(rect.grow(1.5), Color(0, 0, 0, 0.25), true)
	draw_rect(rect, Color("#FFFDF5"), true)
	draw_rect(rect, Color("#EE9B00"), false, 1.5)

	# Tail pointing down
	var tail_pts := PackedVector2Array([
		Vector2(-4.0, bubble_pos.y + bubble_size.y),
		Vector2(0.0, bubble_pos.y + bubble_size.y + 6.0),
		Vector2(4.0, bubble_pos.y + bubble_size.y),
	])
	draw_colored_polygon(tail_pts, Color("#FFFDF5"))
	draw_polyline(tail_pts, Color("#EE9B00"), 1.5)

	# Text
	draw_string(font, bubble_pos + Vector2(pad.x, pad.y + text_size.y * 0.8), text, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, Color("#2B2D42"))


func _draw_circle_shape(center: Vector2, radius: float, color: Color) -> void:
	draw_circle(center, radius, color)


func _draw_ellipse(center: Vector2, rx: float, ry: float, color: Color) -> void:
	var points := PackedVector2Array()
	var segs := 24
	for i in range(segs):
		var theta := i * TAU / segs
		points.append(center + Vector2(cos(theta) * rx, sin(theta) * ry))
	draw_colored_polygon(points, color)


func _draw_touch_glow(center: Vector2, size: float, color: Color) -> void:
	draw_arc(center, size, 0.0, TAU, 16, Color(color.r, color.g, color.b, 0.45), 1.5)
	draw_circle(center, size * 0.4, color)


func _draw_sparkle(center: Vector2, size: float, color: Color) -> void:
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
	draw_colored_polygon(poly, color)
