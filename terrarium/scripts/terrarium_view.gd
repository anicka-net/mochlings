extends Control

signal command_requested(cmd: Dictionary)
signal daughter_pavilion_clicked()
signal conch_resonated()

const BrambleArt = preload("res://scripts/bramble_art.gd")
const ConservatoryArt = preload("res://scripts/conservatory_art.gd")
var _moon_pavilion_rect := Rect2()
var _daughter_installed: bool = false
var _daughter_mood: String = "moon_calm"
var _daughter_last_seq: int = 0
var _pavilion_verse_timer: float = 0.0
var _pavilion_verse_line: String = ""
var _pavilion_verse_gloss: String = ""
var _pavilion_card_open: bool = false
var _conch_resonance_timer: float = 0.0
var _conch_sound_cooldown: float = 0.0
var _bramble: Dictionary = {}
var _bramble_coats: Dictionary = {}
var _push_age := 1.0
var observation_mode: bool = false
var botanical_ui_active: bool = false
const _BotanicalTheme = preload("res://scripts/ui/botanical_theme.gd")
var lighting_override: String = "auto" # "auto", "day", "dusk", "night"
var seasonal_override: String = "" # "", "christmas", "losar", "easter", "none"

@export var meter_to_pixels: float = 58.0
@export var terrarium_origin: Vector2 = Vector2(80.0, 70.0)

var world_bounds := Vector2(16.0, 12.0)
var nest_center := Vector2(2.5, 2.5)
var nest_radius := 1.8
var habitat_profile: String = "flat_debug"
var topology_data: Dictionary = {}

# Layered side-view habitats. `layered_habitat` is the 36 m greenhouse world;
# `multi_biome` is the 60 m four-biome world. Both share the same side-view
# camera, topology surfaces, ramps and lighting pipeline; only the backdrop
# dressing differs (see _draw_biome_backdrops / _draw_biome_foreground).
const LAYERED_PROFILES := ["layered_habitat", "multi_biome"]

# Biome quick-jump strip (multi_biome worlds): labels and per-biome sim x ranges.
const BIOME_STRIP_LABELS := ["Nest", "Meadow", "Forest", "Beach"]
const BIOME_ZONE_IDS := ["greenhouse", "meadow", "forest", "beach"]
var _biome_zone_ranges: Array = [] # of [x_start, x_end] sim pairs, one per biome
var _biome_zone_ids: Array = [] # zone ids as received, when present
var _biome_strip_rect := Rect2()
var _biome_strip_hover_idx: int = -1


func _is_layered_profile() -> bool:
	return habitat_profile in LAYERED_PROFILES


# Worlds that get the four-biome backdrop dressing and bookend walls: the
# explicit multi_biome profile, or any layered world wide enough (>= 50 m)
# that it reads as a multi-biome habitat. The 36 m layered greenhouse keeps
# its original look untouched.
func _is_biome_dressed_world() -> bool:
	return _is_layered_profile() and (habitat_profile == "multi_biome" or world_bounds.x >= 50.0)


# The quick-jump strip is shown for multi_biome worlds, or for layered worlds
# whose zones carry the four biome ids.
func is_biome_strip_active() -> bool:
	if habitat_profile == "multi_biome":
		return true
	if not _is_layered_profile():
		return false
	var found := 0
	for zid in _biome_zone_ids:
		if str(zid) in BIOME_ZONE_IDS:
			found += 1
	return found >= BIOME_ZONE_IDS.size()


func get_biome_strip_rect() -> Rect2:
	return _biome_strip_rect


func get_biome_labels() -> Array:
	return BIOME_STRIP_LABELS.duplicate()


func _default_biome_ranges() -> Array:
	var w := maxf(1.0, world_bounds.x)
	var ranges: Array = []
	for i in range(BIOME_STRIP_LABELS.size()):
		ranges.append([w * float(i) / 4.0, w * float(i + 1) / 4.0])
	return ranges


func _load_biome_zones(zones_raw) -> void:
	var ranges: Array = []
	var ids: Array = []
	if zones_raw is Array:
		for z in zones_raw:
			if not (z is Dictionary):
				continue
			var x0 := float(z.get("x_start", z.get("x_min", -1.0)))
			var x1 := float(z.get("x_end", z.get("x_max", -1.0)))
			if x1 <= x0:
				continue
			ranges.append([x0, x1])
			ids.append(str(z.get("id", z.get("zone_id", ""))))
	if ranges.size() == BIOME_STRIP_LABELS.size():
		_biome_zone_ranges = ranges
		_biome_zone_ids = ids
	else:
		_biome_zone_ranges = []
		_biome_zone_ids = []

# Day/night cycle presentation state (world-level visual phenomenon)
var day_illumination: float = 1.0
var is_night_state: bool = false
var nest_glow: float = 0.0

# Atmospheric weather presentation state (world-level visual phenomenon).
# The authoritative weather lives in the backend world frame; the view only renders it.
var weather_kind: String = "clear"
var weather_intensity: float = 0.0

# Camera scrolling for side-view layered habitat
var camera_mode: String = "follow" # "follow" (default, player view), "overview", or "manual"
var camera_scroll_x: float = 0.0
var target_camera_scroll_x: float = 0.0
var camera_scroll_y: float = 0.0
var target_camera_scroll_y: float = 0.0
var _snap_camera: bool = true
var _prev_habitat_profile: String = ""
var _prev_camera_mode: String = ""
var is_panning_camera: bool = false
var _pan_mouse_button: int = 0
var pan_drag_start_mouse := Vector2.ZERO
var pan_drag_start_scroll := Vector2.ZERO

# Pairing ritual ceremony presentation state (presentation only, authoritative family sync)
var ceremony_active: bool = false
var ceremony_parents: Array[String] = []
var ceremony_progress: float = 0.0
var ceremony_duration: float = 8.0
var ceremony_seconds_remaining: float = 0.0
var birth_cue_active: bool = false
var birth_cue_child_id: String = ""
var birth_cue_timer: float = 0.0
var _last_seen_birth_event_id: String = ""
var _last_sim_time: float = 0.0
var _is_world_paused: bool = false

# WS-3 playful presentation state. Strictly client-side cues derived from the
# authoritative world frame (observable action + entity cues only); nothing
# here is fed back into the simulation except the one-time family-demo ball
# spawn below, which goes through the ordinary validated spawn command.
var _demo_play_ball_sent: bool = false
var _pending_tart_spawn_seq: int = -1
var _tart_pod_ids: Dictionary = {}
var chime_pulse_sim: Vector2 = Vector2(-999.0, -999.0)
var chime_pulse_age: float = 99.0
var _chime_pulse_seen_key: String = ""
var taste_wiggle_sim: Vector2 = Vector2(-999.0, -999.0)
var taste_wiggle_time: float = 0.0
var _taste_wiggle_seen_key: String = ""
var _firefly_first_seen: Dictionary = {}
var _entity_bounce: Dictionary = {} # eid -> {y: float, vy: float} (presentation-only bounce for moving/dropped blue circles)
var _entity_prev_sim_pos: Dictionary = {}
var _pending_ball_spawn_seq: int = -1

const CHIME_PULSE_DURATION_S := 1.0
const TASTE_WIGGLE_DURATION_S := 1.2

var entities_data: Array = []
var held_entity_id: String = ""
var is_dragging: bool = false
var drag_offset := Vector2.ZERO
var pending_reconcile_entity_id: String = ""
var pending_reconcile_seq: int = 0

# Flick-throw: smoothed horizontal mouse velocity in sim units while dragging.
# Decays toward zero between motion events, so pausing before release yields
# vx = 0.0 and a plain drop instead of a throw.
var _drag_sim_vx: float = 0.0
var _drag_last_sim_x: float = 0.0
var _drag_last_motion_time: float = -1.0

const DRAG_VX_DECAY_PER_S := 6.0
const DRAG_VX_MIN_EVENT_DT := 0.004
const DRAG_VX_SMOOTH := 0.6
const DRAG_VX_THROW_THRESHOLD := 0.35

# Caretaker presence
var caretaker_cursor := Vector2(8.0, 6.0) # Local mouse in sim coords
var is_caretaker_touching: bool = false
var pointed_entity_id: String = ""
var _pointer_seen: bool = false

# Backend acknowledged caretaker state
var backend_hand_pos := Vector2(8.0, 6.0)
var backend_gesture: String = "none"
var backend_touch_contact: bool = false
var backend_last_applied_seq: int = 0

# Command sequencing and confirmation
var player_seq: int = 0
var last_sent_player_seq: int = 0
var last_confirmed_player_seq: int = 0

# Caretaker Object Shelf
# Panel height follows the item count: 6px padding, one 52px slot per item,
# 6px gaps between slots, 6px bottom padding (8 items -> 470px).
var shelf_size := Vector2(64.0, 470.0)
var shelf_origin := Vector2(1280.0 - 64.0 - 8.0, 36.0)
var _shelf_overlay: Node2D = null
var hovered_shelf_idx: int = -1
var is_dragging_shelf_item: bool = false
var dragged_shelf_idx: int = -1
var shelf_drag_mouse_pos := Vector2.ZERO

const SHELF_ITEMS = [
	{
		"title": "Sweet Berry",
		"kind": "food",
		"shape": "circle",
		"color": "red",
	},
	{
		"title": "Mint Herb",
		"kind": "food",
		"shape": "triangle",
		"color": "green",
	},
	{
		"title": "Tart Yellow Pod",
		"kind": "food",
		"shape": "square",
		"color": "yellow",
	},
	{
		"title": "Bouncy Ball",
		"kind": "toy",
		"shape": "circle",
		"color": "blue",
	},
	{
		"title": "Wind Chime",
		"kind": "toy",
		"shape": "star",
		"color": "blue",
	},
	{
		"title": "Cozy Cushion",
		"kind": "toy",
		"shape": "square",
		"color": "green",
	},
	{
		"title": "Wood Block",
		"kind": "obstacle",
		"shape": "square",
		"color": "yellow",
	},
]

func _shelf_panel_size() -> Vector2:
	var n := SHELF_ITEMS.size()
	if botanical_ui_active:
		return Vector2(10.0 + float(n) * 48.0 + float(n - 1) * 6.0 + 10.0, 58.0)
	return Vector2(64.0, 6.0 + float(n) * 52.0 + float(n - 1) * 6.0 + 6.0)


func get_night_factor() -> float:
	if lighting_override == "night":
		return 1.0
	if lighting_override == "day":
		return 0.0
	if lighting_override == "dusk":
		return 0.55
	return clampf(1.0 - day_illumination, 0.0, 1.0)


func get_active_biome_index() -> int:
	return _active_biome_index()

# Deterministic Floor Decor (moss, pebbles)
const MOSS_PATCHES = [
	{"sim": Vector2(1.8, 8.5), "rx": 34.0, "ry": 22.0, "rot": 0.3},
	{"sim": Vector2(6.2, 10.8), "rx": 48.0, "ry": 26.0, "rot": -0.2},
	{"sim": Vector2(14.2, 1.8), "rx": 38.0, "ry": 28.0, "rot": 0.5},
	{"sim": Vector2(11.5, 10.5), "rx": 42.0, "ry": 24.0, "rot": 0.1},
	{"sim": Vector2(8.0, 1.5), "rx": 36.0, "ry": 20.0, "rot": -0.4},
	{"sim": Vector2(14.5, 8.2), "rx": 30.0, "ry": 24.0, "rot": 0.6},
]

const FLOOR_PEBBLES = [
	{"sim": Vector2(5.2, 2.8), "r": 4.5, "tone": 0.85},
	{"sim": Vector2(7.8, 8.2), "r": 3.5, "tone": 0.70},
	{"sim": Vector2(13.2, 5.5), "r": 5.0, "tone": 0.80},
	{"sim": Vector2(3.8, 6.2), "r": 3.0, "tone": 0.90},
	{"sim": Vector2(9.8, 4.0), "r": 4.0, "tone": 0.75},
	{"sim": Vector2(12.0, 2.2), "r": 3.5, "tone": 0.82},
	{"sim": Vector2(1.5, 10.5), "r": 4.2, "tone": 0.68},
	{"sim": Vector2(14.8, 10.8), "r": 4.8, "tone": 0.78},
]

# References
@onready var mochling_node: Node2D = $MochlingView
@onready var input_telemetry_label: Label = $InputTelemetryLabel if has_node("InputTelemetryLabel") else null

# Multi-Mochling Population State
var _mochling_views_by_id: Dictionary = {}
var _selected_mochling_id: String = ""
var _last_touch_mochling_id: String = ""

# Science mode & animation state
var is_science_mode: bool = false
var science_gaze_arc_drawn: bool = false
var _anim_time: float = 0.0

# Network throttling
var last_sent_pointer_pos := Vector2(-999.0, -999.0)
var last_pointer_send_time: float = 0.0
var last_sent_drag_pos := Vector2(-999.0, -999.0)
var last_drag_send_time: float = 0.0
const SEND_INTERVAL: float = 0.05

# Visual color palette
const COLOR_BG_FLOOR := Color("#353F36")
const COLOR_BORDER_WOOD := Color("#5C4033")
const COLOR_BORDER_INNER := Color("#232924")

# Entity visual colors
const COLOR_ENT_RED := Color("#E63946")
const COLOR_ENT_BLUE := Color("#457B9D")
const COLOR_ENT_GREEN := Color("#2A9D8F")
const COLOR_ENT_YELLOW := Color("#E9C46A")

# Persistent garden presentation state (authoritative from WorldState.garden and EntityView.plant)
var _has_garden: bool = false
var _garden_observation_mode: String = ""
var _garden_can_perceive_ripeness: bool = false
var _prev_garden_mode: String = ""
var _last_garden_epoch: int = -1
var _prev_plant_portions: Dictionary = {}
var _plant_visual_states: Dictionary = {}
var _plant_state_history: Dictionary = {}
var _plant_render_records: Dictionary = {}
var _entity_draw_records: Array = []
var _disabled_art_keys: Dictionary = {}
var garden_panel: Control = null

# Living Lab explanation presentation (Mode 1 ambient pin + Mode 2 ExplanationCard).
# The event is an assembled ExplanationEvent delivered by the backend inside
# world_state (top-level `explanation`, or the selected actor envelope's
# `explanation` in population frames). The client renders the assembled record
# only; it never derives causal claims or authors claim text.
const InspectorStyle = preload("res://scripts/inspector_panel_style.gd")
const ExplanationCardScript = preload("res://scripts/explanation_card.gd")
const AMBIENT_PIN_SIZE := Vector2(18.0, 18.0)
const AMBIENT_PIN_HEAD_OFFSET := Vector2(0.0, -68.0)
const COLOR_PIN_PAPER := Color(0.06, 0.09, 0.11, 0.94)
const COLOR_PIN_WOOD := Color("#2A9D8F")
const COLOR_PIN_ACCENT := Color("#E9C46A")
var _explanation_event: Dictionary = {}
var _explanation_card: Control = null
var _ambient_pin_rect := Rect2()
var _ambient_pin_hovered: bool = false
var _ambient_pin_title: String = ""


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	texture_repeat = CanvasItem.TEXTURE_REPEAT_ENABLED
	texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	var vp_w := get_viewport_rect().size.x
	shelf_origin = Vector2(vp_w - 64.0 - 8.0, 36.0)
	shelf_size = _shelf_panel_size()
	if input_telemetry_label:
		input_telemetry_label.visible = false
	_update_debug_hud()

	var fg: Node2D = load("res://scripts/foreground_layer.gd").new()
	fg.name = "ForegroundLayer"
	fg.z_index = 1
	add_child(fg)

	var shelf_script = load("res://scripts/shelf_overlay.gd")
	if shelf_script:
		_shelf_overlay = shelf_script.new()
		_shelf_overlay.name = "ShelfOverlay"
		_shelf_overlay.z_index = 2
		add_child(_shelf_overlay)

	var gp_script = load("res://scripts/garden_panel.gd")
	if gp_script:
		garden_panel = gp_script.new()
		garden_panel.visible = false
		garden_panel.z_index = 2
		add_child(garden_panel)
		# Dock below the caretaker shelf: right edge clear of the supplies shelf
		# (shelf_origin.x), left edge clear of the left HUD column (x >= 320), and
		# below the top-right greenhouse glass arch.
		garden_panel.position = Vector2(
			shelf_origin.x - garden_panel.custom_minimum_size.x - 12.0,
			36.0 + shelf_size.y + 12.0
		)

	_explanation_card = ExplanationCardScript.new()
	_explanation_card.z_index = 10
	add_child(_explanation_card)
	_explanation_card.load_key_registry_from_file()


func set_science_mode(active: bool) -> void:
	is_science_mode = active
	if garden_panel and is_instance_valid(garden_panel):
		garden_panel.visible = _has_garden and not is_science_mode
	queue_redraw()


func get_selected_mochling_id() -> String:
	return _selected_mochling_id


func set_selected_mochling_id(id: String) -> void:
	if _selected_mochling_id == id:
		return
	if is_caretaker_touching:
		# Explicit release old touch when changing selection if necessary
		is_caretaker_touching = false
		for v in _mochling_views_by_id.values():
			if is_instance_valid(v) and v.has_method("set_touching"):
				v.set_touching(false)
		if mochling_node and is_instance_valid(mochling_node):
			mochling_node.set_touching(false)
		player_seq += 1
		last_sent_player_seq = player_seq
		var rel_cmd := {
			"command": "release_touch",
			"player_seq": player_seq,
		}
		if not _last_touch_mochling_id.is_empty():
			rel_cmd["mochling_id"] = _last_touch_mochling_id
		command_requested.emit(rel_cmd)
	_selected_mochling_id = id
	focus_camera_on_mochling(id)
	queue_redraw()
	_update_debug_hud()


func focus_camera_on_mochling(id: String) -> void:
	if camera_mode == "overview" or observation_mode:
		return
	var rig: Node2D = null
	if _mochling_views_by_id.has(id):
		rig = _mochling_views_by_id[id]
	elif mochling_node and is_instance_valid(mochling_node):
		rig = mochling_node
	if rig == null or not is_instance_valid(rig):
		return
	var vp := get_viewport_rect().size
	if vp.x <= 0.0 or vp.y <= 0.0:
		return
	var moch_sim: Vector2 = rig.presented_sim_pos
	var center_x := vp.x * 0.5
	var center_y := 28.0 + (vp.y - 28.0) * 0.5
	var max_scroll_x := maxf(0.0, terrarium_origin.x + world_bounds.x * meter_to_pixels - vp.x + _camera_right_clearance())
	var max_scroll_y := maxf(0.0, world_bounds.y * meter_to_pixels - (vp.y - 28.0))
	target_camera_scroll_x = clampf(terrarium_origin.x + moch_sim.x * meter_to_pixels - center_x, 0.0, max_scroll_x)
	target_camera_scroll_y = clampf(terrarium_origin.y + moch_sim.y * meter_to_pixels - center_y, 0.0, max_scroll_y)


func get_active_mochling_view() -> Node2D:
	if not _selected_mochling_id.is_empty() and _mochling_views_by_id.has(_selected_mochling_id):
		var target = _mochling_views_by_id[_selected_mochling_id]
		if is_instance_valid(target):
			return target
	if mochling_node and is_instance_valid(mochling_node):
		return mochling_node
	return null


func _get_actor_under_cursor(sim_p: Vector2, max_dist: float = 1.0) -> Dictionary:
	# Returns {"id": String, "view": Node2D} or {}
	if not _mochling_views_by_id.is_empty():
		# Check selected rig first if within range
		if not _selected_mochling_id.is_empty() and _mochling_views_by_id.has(_selected_mochling_id):
			var sel_view = _mochling_views_by_id[_selected_mochling_id]
			if is_instance_valid(sel_view) and sel_view.visible:
				var sel_p: Vector2 = sel_view.target_sim_pos
				if sim_p.distance_to(sel_p) <= max_dist:
					return {"id": _selected_mochling_id, "view": sel_view}
		# Then check nearest among all views
		var closest_id: String = ""
		var closest_dist: float = max_dist
		var closest_view: Node2D = null
		for aid in _mochling_views_by_id.keys():
			var v = _mochling_views_by_id[aid]
			if is_instance_valid(v) and v.visible:
				var d: float = sim_p.distance_to(v.target_sim_pos)
				if d <= closest_dist:
					closest_dist = d
					closest_id = aid
					closest_view = v
		if closest_view != null:
			return {"id": closest_id, "view": closest_view}
	elif mochling_node and is_instance_valid(mochling_node) and mochling_node.visible:
		if sim_p.distance_to(mochling_node.target_sim_pos) <= max_dist:
			return {"id": _selected_mochling_id, "view": mochling_node}
	return {}


func _process(delta: float) -> void:
	_anim_time += delta

	# Smoothed drag velocity decays toward zero whenever the mouse pauses.
	if is_dragging:
		_drag_sim_vx *= exp(-DRAG_VX_DECAY_PER_S * delta)

	# WS-3 play presentation clocks (client-side cues only)
	_push_age += delta
	chime_pulse_age += delta
	taste_wiggle_time = maxf(0.0, taste_wiggle_time - delta)
	if _pavilion_verse_timer > 0.0:
		_pavilion_verse_timer = maxf(0.0, _pavilion_verse_timer - delta)
	if _conch_resonance_timer > 0.0:
		_conch_resonance_timer = maxf(0.0, _conch_resonance_timer - delta)
	if _conch_sound_cooldown > 0.0:
		_conch_sound_cooldown = maxf(0.0, _conch_sound_cooldown - delta)
	_step_entity_bounces(delta)

	# Smooth the warm nest glow toward its night-time target (presentation-only easing)
	var glow_target: float = clampf((1.0 - day_illumination) * 1.25, 0.0, 1.0) if is_night_state else 0.0
	nest_glow = lerpf(nest_glow, glow_target, 1.0 - exp(-3.0 * delta))

	if _is_layered_profile():
		if _prev_habitat_profile != habitat_profile or camera_mode != _prev_camera_mode:
			if camera_mode != "manual":
				_snap_camera = true
		_prev_habitat_profile = habitat_profile
		_prev_camera_mode = camera_mode

		var vp_size := get_viewport_rect().size
		var vp_w := vp_size.x
		var vp_h := vp_size.y

		if camera_mode == "overview":
			meter_to_pixels = 50.0
			terrarium_origin = Vector2(40.0, 52.0)
			shelf_origin = Vector2(vp_w - 64.0 - 8.0, 36.0)
			shelf_size = _shelf_panel_size()

			# Camera follow Mochling horizontally
			var visible_w := vp_w - 250.0
			var moch_x: float = 4.5
			var active_rig: Node2D = get_active_mochling_view()
			if active_rig and is_instance_valid(active_rig):
				moch_x = active_rig.target_sim_pos.x
			var moch_px := terrarium_origin.x + moch_x * meter_to_pixels
			var desired_scroll := moch_px - (visible_w * 0.5)
			var max_scroll := maxf(0.0, (world_bounds.x * meter_to_pixels) - visible_w + 50.0 + _camera_right_clearance())
			target_camera_scroll_x = clampf(desired_scroll, 0.0, max_scroll)
			target_camera_scroll_y = 0.0

			if _snap_camera:
				camera_scroll_x = target_camera_scroll_x
				camera_scroll_y = 0.0
				_snap_camera = false
			else:
				camera_scroll_x = lerpf(camera_scroll_x, target_camera_scroll_x, clampf(delta * 4.0, 0.0, 1.0))
				camera_scroll_y = 0.0
		elif camera_mode == "manual":
			meter_to_pixels = 85.0
			terrarium_origin = Vector2.ZERO if (observation_mode or botanical_ui_active) else Vector2(320.0, 28.0)
			shelf_size = _shelf_panel_size()
			shelf_origin = Vector2(vp_w * 0.5 - shelf_size.x * 0.5, vp_h - shelf_size.y - 12.0) if botanical_ui_active else Vector2(vp_w - 64.0 - 8.0, 36.0)

			var max_scroll_x := maxf(0.0, terrarium_origin.x + world_bounds.x * meter_to_pixels - vp_w + _camera_right_clearance())
			var max_scroll_y := maxf(0.0, world_bounds.y * meter_to_pixels - (vp_h - 28.0))
			target_camera_scroll_x = clampf(target_camera_scroll_x, 0.0, max_scroll_x)
			target_camera_scroll_y = clampf(target_camera_scroll_y, 0.0, max_scroll_y)

			if _snap_camera:
				camera_scroll_x = target_camera_scroll_x
				camera_scroll_y = target_camera_scroll_y
				_snap_camera = false
			else:
				camera_scroll_x = lerpf(camera_scroll_x, target_camera_scroll_x, clampf(delta * 10.0, 0.0, 1.0))
				camera_scroll_y = lerpf(camera_scroll_y, target_camera_scroll_y, clampf(delta * 10.0, 0.0, 1.0))
			camera_scroll_x = clampf(camera_scroll_x, 0.0, max_scroll_x)
			camera_scroll_y = clampf(camera_scroll_y, 0.0, max_scroll_y)
		else: # "follow" mode
			meter_to_pixels = 85.0
			terrarium_origin = Vector2.ZERO if (observation_mode or botanical_ui_active) else Vector2(320.0, 28.0)
			shelf_size = _shelf_panel_size()
			shelf_origin = Vector2(vp_w * 0.5 - shelf_size.x * 0.5, vp_h - shelf_size.y - 12.0) if botanical_ui_active else Vector2(vp_w - 64.0 - 8.0, 36.0)

			var moch_sim := Vector2(world_bounds.x * 0.5, world_bounds.y * 0.5)
			if observation_mode and _mochling_views_by_id.size() > 0:
				# Quiet observation framing: slow gentle centroid across all living creatures.
				var sum := Vector2.ZERO
				var cnt := 0
				for mv in _mochling_views_by_id.values():
					if mv != null and is_instance_valid(mv):
						sum += mv.presented_sim_pos
						cnt += 1
				if cnt > 0:
					moch_sim = sum / float(cnt)
			else:
				var active_rig: Node2D = get_active_mochling_view()
				if active_rig and is_instance_valid(active_rig):
					moch_sim = active_rig.presented_sim_pos

			# Visible rect = viewport size minus 28 px top strip
			var center_x := vp_w * 0.5
			var center_y := 28.0 + (vp_h - 28.0) * 0.5
			var box_min_x := center_x - 160.0
			var box_max_x := center_x + 160.0
			var box_min_y := center_y - 90.0
			var box_max_y := center_y + 90.0

			var max_scroll_x := maxf(0.0, terrarium_origin.x + world_bounds.x * meter_to_pixels - vp_w + _camera_right_clearance())
			var max_scroll_y := maxf(0.0, world_bounds.y * meter_to_pixels - (vp_h - 28.0))

			if _snap_camera:
				target_camera_scroll_x = terrarium_origin.x + moch_sim.x * meter_to_pixels - center_x
				target_camera_scroll_y = terrarium_origin.y + moch_sim.y * meter_to_pixels - center_y
				target_camera_scroll_x = clampf(target_camera_scroll_x, 0.0, max_scroll_x)
				target_camera_scroll_y = clampf(target_camera_scroll_y, 0.0, max_scroll_y)
				camera_scroll_x = target_camera_scroll_x
				camera_scroll_y = target_camera_scroll_y
				_snap_camera = false
			else:
				var screen_x := terrarium_origin.x + moch_sim.x * meter_to_pixels - target_camera_scroll_x
				var screen_y := terrarium_origin.y + moch_sim.y * meter_to_pixels - target_camera_scroll_y

				if screen_x < box_min_x:
					target_camera_scroll_x = terrarium_origin.x + moch_sim.x * meter_to_pixels - box_min_x
				elif screen_x > box_max_x:
					target_camera_scroll_x = terrarium_origin.x + moch_sim.x * meter_to_pixels - box_max_x

				if screen_y < box_min_y:
					target_camera_scroll_y = terrarium_origin.y + moch_sim.y * meter_to_pixels - box_min_y
				elif screen_y > box_max_y:
					target_camera_scroll_y = terrarium_origin.y + moch_sim.y * meter_to_pixels - box_max_y

				target_camera_scroll_x = clampf(target_camera_scroll_x, 0.0, max_scroll_x)
				target_camera_scroll_y = clampf(target_camera_scroll_y, 0.0, max_scroll_y)

				camera_scroll_x = lerpf(camera_scroll_x, target_camera_scroll_x, clampf(delta * 3.0, 0.0, 1.0))
				camera_scroll_y = lerpf(camera_scroll_y, target_camera_scroll_y, clampf(delta * 3.0, 0.0, 1.0))
				camera_scroll_x = clampf(camera_scroll_x, 0.0, max_scroll_x)
				camera_scroll_y = clampf(camera_scroll_y, 0.0, max_scroll_y)
	else:
		_prev_habitat_profile = habitat_profile
		meter_to_pixels = 58.0
		terrarium_origin = Vector2(80.0, 70.0)
		var vp_w := get_viewport_rect().size.x
		shelf_origin = Vector2(vp_w - 64.0 - 8.0, 36.0)
		shelf_size = _shelf_panel_size()
		camera_scroll_x = 0.0
		target_camera_scroll_x = 0.0
		camera_scroll_y = 0.0
		target_camera_scroll_y = 0.0
		_snap_camera = true

	# Creature scale: all mochling nodes scale = Vector2.ONE * (meter_to_pixels / 58.0) every frame (layered and flat). In flat_debug this is 1.0.
	var rig_scale := Vector2.ONE * (meter_to_pixels / 58.0)
	if mochling_node and is_instance_valid(mochling_node):
		mochling_node.scale = rig_scale
	for v in _mochling_views_by_id.values():
		if is_instance_valid(v):
			v.scale = rig_scale

	queue_redraw()
	var fg: Node2D = get_node_or_null("ForegroundLayer") as Node2D
	if fg:
		fg.queue_redraw()


func toggle_input_telemetry() -> void:
	if input_telemetry_label:
		input_telemetry_label.visible = not input_telemetry_label.visible


func _input(event: InputEvent) -> void:
	# The caretaker's arrow-key pan is a world control, not UI focus navigation.
	# Godot's GUI pass consumes ui_left/ui_right for focus navigation when any
	# Control holds focus, and BaseButton grabs that focus on click. So after the
	# player clicked Pause/Step/a creature chip, every arrow press silently moved
	# toolbar focus instead of panning and the documented control looked broken.
	# Handling the arrows here (before the GUI pass) keeps them on the camera; the
	# text-field guard still lets LineEdit/TextEdit keep arrows for the caret.
	if _apply_arrow_pan(event):
		var viewport := get_viewport()
		if viewport:
			viewport.set_input_as_handled()


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_G and not event.ctrl_pressed and not event.alt_pressed:
			var focus := get_viewport().gui_get_focus_owner()
			if focus is LineEdit or focus is TextEdit or is_dragging or is_dragging_shelf_item or _is_build_tool_active():
				return
			var pos := get_local_mouse_position()
			if not _is_point_over_blocking_panel(pos):
				_place_bramble(null if event.shift_pressed else screen_to_sim(pos).x)
				get_viewport().set_input_as_handled()
			return
		if event.keycode == KEY_F4:
			toggle_input_telemetry()
			return
		elif event.keycode == KEY_E and not event.ctrl_pressed and not event.alt_pressed:
			# E toggles the ExplanationCard (Mode 2). Text fields keep the key.
			var focus_owner = get_viewport().gui_get_focus_owner() if get_viewport() else null
			if not (focus_owner is LineEdit) and not (focus_owner is TextEdit):
				if is_explanation_card_open():
					close_explanation_card()
				else:
					open_explanation_card()
				queue_redraw()
				return
		elif event.keycode == KEY_Z:
			if camera_mode == "manual":
				camera_mode = "follow"
				_snap_camera = true
			else:
				camera_mode = "overview" if camera_mode == "follow" else "follow"
			queue_redraw()
			return
		elif _apply_arrow_pan(event):
			var viewport := get_viewport()
			if viewport:
				viewport.set_input_as_handled()
			return
	_handle_input_event(event)


func _apply_arrow_pan(event: InputEvent) -> bool:
	# Shared arrow-pan rule. Returns true only when the camera actually moved, so
	# callers know whether the event belongs to the world or to whatever consumed
	# it (text caret movement, dragging, or no arrow key at all).
	# Key-repeat echoes are handled the same way as the initial press: a held arrow
	# keeps panning, and (because _input consumes it) it can never fall through to
	# Godot's GUI focus navigation.
	if not (event is InputEventKey) or not event.pressed:
		return false
	if event.ctrl_pressed or event.alt_pressed or event.meta_pressed:
		return false
	if not _is_arrow_key(event.keycode):
		return false
	if is_dragging or is_dragging_shelf_item or is_caretaker_touching:
		return false
	# Text editing keeps the arrow/WASD keys for typing/caret movement, and an
	# active Lab Notebook keeps arrows for scrolling/navigating its controls.
	var focus_owner = get_viewport().gui_get_focus_owner() if get_viewport() else null
	if focus_owner is LineEdit or focus_owner is TextEdit or _is_focus_in_blocking_panel():
		return false
	var pan_step := 40.0
	if event.keycode == KEY_LEFT or event.keycode == KEY_A:
		_switch_to_manual_pan()
		target_camera_scroll_x -= pan_step
		_clamp_manual_scroll()
		return true
	if event.keycode == KEY_RIGHT or event.keycode == KEY_D:
		_switch_to_manual_pan()
		target_camera_scroll_x += pan_step
		_clamp_manual_scroll()
		return true
	if event.keycode == KEY_UP or event.keycode == KEY_W:
		_switch_to_manual_pan()
		target_camera_scroll_y -= pan_step
		_clamp_manual_scroll()
		return true
	if event.keycode == KEY_DOWN or event.keycode == KEY_S:
		_switch_to_manual_pan()
		target_camera_scroll_y += pan_step
		_clamp_manual_scroll()
		return true
	return false


func _is_focus_in_blocking_panel() -> bool:
	# Lab Notebook and Control Lab keep their own keyboard focus (scrolling,
	# slider dragging, chip navigation) without leaking arrows/hotkeys to the world.
	return InspectorStyle.is_focus_in_panel(get_viewport(), "LabNotebookPanel") \
		or InspectorStyle.is_focus_in_panel(get_viewport(), "ControlLabPanel")


func _is_point_over_blocking_panel(screen_pos: Vector2) -> bool:
	var parent_node := get_parent()
	if parent_node == null:
		return false
	for sibling in parent_node.get_children():
		if sibling is Control and sibling != self:
			var ctrl := sibling as Control
			if ctrl.visible and ctrl.name in ["LabNotebookPanel", "ControlLabPanel", "DebugOverlay", "MemoryViewer", "LearningPlanePanel", "DeviceToolbar", "SaveSlotsPanel", "BirthRevealCard", "FamilyTreePanel"]:
				if ctrl.get_global_rect().has_point(screen_pos):
					return true
	return false


func _is_build_tool_active() -> bool:
	var ov := get_node_or_null("DeviceOverlay")
	if ov == null:
		return false
	return bool(ov.get("build_mode_active")) and not str(ov.get("active_tool")).is_empty()


func _gui_input(event: InputEvent) -> void:
	_handle_input_event(event)


func _is_arrow_key(code: int) -> bool:
	return code in [KEY_LEFT, KEY_RIGHT, KEY_UP, KEY_DOWN, KEY_A, KEY_D, KEY_W, KEY_S]


func _switch_to_manual_pan() -> void:
	if camera_mode != "manual":
		var vp := get_viewport_rect().size
		var center := Vector2(vp.x * 0.5, 28.0 + (vp.y - 28.0) * 0.5)
		var world_center := screen_to_sim(center)
		camera_mode = "manual"
		meter_to_pixels = 85.0
		terrarium_origin = Vector2(320.0, 28.0)
		var scroll := terrarium_origin + world_center * meter_to_pixels - center
		target_camera_scroll_x = scroll.x
		target_camera_scroll_y = scroll.y
		_clamp_manual_scroll()
		camera_scroll_x = target_camera_scroll_x
		camera_scroll_y = target_camera_scroll_y


func _clamp_manual_scroll() -> void:
	var vp_size := get_viewport_rect().size
	var vp_w := vp_size.x if vp_size.x >= 200.0 else 1280.0
	var vp_h := vp_size.y if vp_size.y >= 200.0 else 720.0
	var max_scroll_x := maxf(0.0, terrarium_origin.x + world_bounds.x * meter_to_pixels - vp_w + _camera_right_clearance())
	var max_scroll_y := maxf(0.0, world_bounds.y * meter_to_pixels - (vp_h - 28.0))
	target_camera_scroll_x = clampf(target_camera_scroll_x, 0.0, max_scroll_x)
	target_camera_scroll_y = clampf(target_camera_scroll_y, 0.0, max_scroll_y)


# Right-hand camera breathing room: the supplies shelf hangs at the viewport's
# right edge, so the eastern end of the habitat must be able to scroll fully
# clear of it. Every horizontal scroll clamp reserves the shelf width plus a
# 24 px margin on the right-hand side of max_scroll_x.
func _camera_right_clearance() -> float:
	if botanical_ui_active:
		return 0.0
	return shelf_size.x + 24.0


func _handle_input_event(event: InputEvent) -> void:
	# Two-finger trackpad pan gesture (macOS / Wayland / laptop touchpads).
	if event is InputEventPanGesture:
		var gesture := event as InputEventPanGesture
		if _is_point_over_blocking_panel(gesture.position) or gesture.position.y < 28.0:
			return
		if is_dragging or is_dragging_shelf_item or is_caretaker_touching or is_panning_camera:
			return
		_switch_to_manual_pan()
		target_camera_scroll_x += gesture.delta.x * 48.0
		target_camera_scroll_y += gesture.delta.y * 48.0
		_clamp_manual_scroll()
		queue_redraw()
		return

	if not (event is InputEventMouse):
		return

	var mouse_event := event as InputEventMouse
	if _is_point_over_blocking_panel(mouse_event.position) and not is_dragging and not is_caretaker_touching and not is_dragging_shelf_item and not is_panning_camera:
		return

	if event is InputEventMouseButton and (event as InputEventMouseButton).pressed:
		if _is_focus_in_blocking_panel():
			var vp_focus = get_viewport().gui_get_focus_owner()
			if vp_focus:
				vp_focus.release_focus()

	# Biome quick-jump strip: hovering highlights a segment, clicking pans the
	# manual camera to that biome. While the pointer is over the strip it is HUD,
	# not world, so no caretaker hand command is emitted for it.
	if _moon_pavilion_rect.has_area() and event is InputEventMouseButton:
		var pav_btn := event as InputEventMouseButton
		if pav_btn.pressed and pav_btn.button_index == MOUSE_BUTTON_LEFT and not _is_build_tool_active() and not _is_point_over_blocking_panel(pav_btn.position):
			var over_pin := _ambient_pin_rect.has_area() and _ambient_pin_rect.grow(6.0).has_point(pav_btn.position)
			var over_moch := false
			var click_sim := screen_to_sim(pav_btn.position)
			for mv in _mochling_views_by_id.values():
				if mv != null and is_instance_valid(mv) and "presented_sim_pos" in mv:
					if click_sim.distance_to(mv.presented_sim_pos) <= 0.95:
						over_moch = true
						break
			if not over_pin and not over_moch and _moon_pavilion_rect.has_point(pav_btn.position) and _find_entity_at(click_sim, 0.7) == {}:
				daughter_pavilion_clicked.emit()
				return
	if is_biome_strip_active():
		var strip_bar := _compute_biome_strip_rect()
		if strip_bar.has_area() and strip_bar.has_point(mouse_event.position):
			if event is InputEventMouseButton:
				var strip_btn := event as InputEventMouseButton
				if strip_btn.button_index == MOUSE_BUTTON_LEFT and strip_btn.pressed:
					var strip_idx := _biome_strip_index_at(mouse_event.position)
					if strip_idx >= 0:
						jump_to_biome_index(strip_idx)
						return
			var new_hover := _biome_strip_index_at(mouse_event.position)
			if new_hover != _biome_strip_hover_idx:
				_biome_strip_hover_idx = new_hover
				queue_redraw()
			return
		if _biome_strip_hover_idx != -1:
			_biome_strip_hover_idx = -1
			queue_redraw()

	# Mouse wheel scrolling & manual drag panning (middle mouse, or left-drag on empty background)
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.pressed and mb.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN, MOUSE_BUTTON_WHEEL_LEFT, MOUSE_BUTTON_WHEEL_RIGHT]:
			if not is_dragging and not is_dragging_shelf_item and not is_caretaker_touching and not is_panning_camera:
				if mb.position.y >= 28.0 and _get_shelf_slot_at(mb.position) < 0:
					var wheel_factor: float = mb.factor if mb.factor > 0.0 else 1.0
					var wheel_step_x := 110.0 * wheel_factor
					var wheel_step_y := 90.0 * wheel_factor
					_switch_to_manual_pan()
					if mb.button_index == MOUSE_BUTTON_WHEEL_LEFT:
						target_camera_scroll_x -= wheel_step_x
					elif mb.button_index == MOUSE_BUTTON_WHEEL_RIGHT:
						target_camera_scroll_x += wheel_step_x
					elif mb.button_index == MOUSE_BUTTON_WHEEL_UP:
						if mb.shift_pressed:
							target_camera_scroll_y -= wheel_step_y
						else:
							target_camera_scroll_x -= wheel_step_x
					elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
						if mb.shift_pressed:
							target_camera_scroll_y += wheel_step_y
						else:
							target_camera_scroll_x += wheel_step_x
					_clamp_manual_scroll()
					queue_redraw()
					return
		if mb.button_index == MOUSE_BUTTON_MIDDLE:
			if mb.pressed:
				# Do not start panning if currently dragging an object or shelf
				if not is_dragging and not is_dragging_shelf_item and not is_caretaker_touching:
					is_panning_camera = true
					_pan_mouse_button = MOUSE_BUTTON_MIDDLE
					_switch_to_manual_pan()
					pan_drag_start_mouse = mb.position
					pan_drag_start_scroll = Vector2(camera_scroll_x, camera_scroll_y)
					return
			else:
				if is_panning_camera and _pan_mouse_button in [0, MOUSE_BUTTON_MIDDLE]:
					is_panning_camera = false
					_pan_mouse_button = 0
					return
		elif mb.button_index == MOUSE_BUTTON_LEFT and not mb.pressed:
			if is_panning_camera and _pan_mouse_button == MOUSE_BUTTON_LEFT:
				is_panning_camera = false
				_pan_mouse_button = 0
				return

	if event is InputEventMouseMotion:
		if is_panning_camera:
			var mm := event as InputEventMouseMotion
			var delta_mouse := mm.position - pan_drag_start_mouse
			target_camera_scroll_x = pan_drag_start_scroll.x - delta_mouse.x
			target_camera_scroll_y = pan_drag_start_scroll.y - delta_mouse.y
			_clamp_manual_scroll()
			camera_scroll_x = target_camera_scroll_x
			camera_scroll_y = target_camera_scroll_y
			queue_redraw()
			# Epistemic & Interaction Safety: Never emit pointer/hand commands while panning!
			return

	_pointer_seen = true
	if mouse_event.position.y < 28.0 and not is_dragging and not is_caretaker_touching and not is_dragging_shelf_item:
		return

	# Ambient notebook pin hover (Mode 1): hovering only highlights the pin and
	# shows its rendered title; it never emits caretaker pointer commands.
	var pin_hovered := _ambient_pin_rect.has_area() and _ambient_pin_rect.has_point(mouse_event.position)
	if pin_hovered != _ambient_pin_hovered:
		_ambient_pin_hovered = pin_hovered
		queue_redraw()
	if pin_hovered:
		queue_redraw()
		return

	if event is InputEventMouseMotion:
		shelf_drag_mouse_pos = mouse_event.position
		hovered_shelf_idx = _get_shelf_slot_at(mouse_event.position)

		var sim_pos := screen_to_sim(mouse_event.position)
		sim_pos.x = clampf(sim_pos.x, 0.0, world_bounds.x)
		sim_pos.y = clampf(sim_pos.y, 0.0, world_bounds.y)
		caretaker_cursor = sim_pos
		queue_redraw()

		var current_time := Time.get_ticks_msec() / 1000.0

		if is_dragging and held_entity_id != "":
			var target_pos := sim_pos + drag_offset
			target_pos.x = clampf(target_pos.x, 0.5, world_bounds.x - 0.5)
			target_pos.y = clampf(target_pos.y, 0.5, world_bounds.y - 0.5)

			# Flick-throw: blend this motion event's instantaneous horizontal
			# sim velocity into the smoothed value (presentation-only; the
			# backend receives the release velocity only in end_grab).
			if _drag_last_motion_time >= 0.0:
				var event_dt := current_time - _drag_last_motion_time
				if event_dt >= DRAG_VX_MIN_EVENT_DT:
					var inst_vx := (sim_pos.x - _drag_last_sim_x) / event_dt
					_drag_sim_vx = lerpf(_drag_sim_vx, clampf(inst_vx, -12.0, 12.0), DRAG_VX_SMOOTH)
			_drag_last_sim_x = sim_pos.x
			_drag_last_motion_time = current_time

			for ent in entities_data:
				if str(ent.get("id", "")) == held_entity_id:
					var p_dict: Dictionary = ent.get("position", {})
					p_dict["x"] = target_pos.x
					p_dict["y"] = target_pos.y
					ent["position"] = p_dict
					break

			if target_pos.distance_to(last_sent_drag_pos) >= 0.05 or (current_time - last_drag_send_time) >= SEND_INTERVAL:
				last_sent_drag_pos = target_pos
				last_drag_send_time = current_time
				player_seq += 1
				last_sent_player_seq = player_seq
				command_requested.emit({
					"command": "move_grabbed",
					"entity_id": held_entity_id,
					"x": snapped(target_pos.x, 0.05),
					"y": snapped(target_pos.y, 0.05),
					"player_seq": player_seq,
				})
		elif not is_dragging_shelf_item:
			if sim_pos.distance_to(last_sent_pointer_pos) >= 0.05 or (current_time - last_pointer_send_time) >= SEND_INTERVAL:
				last_sent_pointer_pos = sim_pos
				last_pointer_send_time = current_time
				player_seq += 1
				last_sent_player_seq = player_seq
				command_requested.emit({
					"command": "move_hand",
					"x": snapped(sim_pos.x, 0.05),
					"y": snapped(sim_pos.y, 0.05),
					"player_seq": player_seq,
				})

		_update_debug_hud()

	elif event is InputEventMouseButton:
		var btn_event := event as InputEventMouseButton
		var sim_pos := screen_to_sim(btn_event.position)

		if btn_event.button_index == MOUSE_BUTTON_LEFT:
			if btn_event.pressed:
				# Ambient notebook pin click (Mode 1 -> Mode 2): opens the
				# ExplanationCard; never starts a grab or a caretaker touch.
				if _ambient_pin_rect.has_area() and _ambient_pin_rect.has_point(btn_event.position):
					if open_explanation_card():
						queue_redraw()
					return

				var shelf_idx := _get_shelf_slot_at(btn_event.position)
				if shelf_idx >= 0:
					is_dragging_shelf_item = true
					dragged_shelf_idx = shelf_idx
					shelf_drag_mouse_pos = btn_event.position
					queue_redraw()
					return

				var clicked_ent := _find_entity_at(sim_pos, 0.9)
				var hit_actor := _get_actor_under_cursor(sim_pos, 1.0)
				var actor_view: Node2D = hit_actor.get("view", null)
				var actor_id: String = hit_actor.get("id", "")
				var moch_sim: Vector2 = actor_view.target_sim_pos if actor_view else Vector2(-999, -999)
				var dist_to_moch := sim_pos.distance_to(moch_sim)

				if clicked_ent != {}:
					var ent_p := _get_ent_pos(clicked_ent)
					var dist_to_ent := sim_pos.distance_to(ent_p)
					if dist_to_ent < dist_to_moch or dist_to_moch > 1.0:
						held_entity_id = str(clicked_ent.get("id", ""))
						is_dragging = true
						_drag_sim_vx = 0.0
						_drag_last_sim_x = sim_pos.x
						_drag_last_motion_time = Time.get_ticks_msec() / 1000.0
						drag_offset = ent_p - sim_pos
						player_seq += 1
						last_sent_player_seq = player_seq
						command_requested.emit({
							"command": "begin_grab",
							"entity_id": held_entity_id,
							"x": snapped(ent_p.x, 0.05),
							"y": snapped(ent_p.y, 0.05),
							"player_seq": player_seq,
						})
						queue_redraw()
						_update_debug_hud()
						return

				if actor_view and dist_to_moch <= 1.0:
					is_caretaker_touching = true
					_last_touch_mochling_id = actor_id
					if actor_view.has_method("set_touching"):
						actor_view.set_touching(true)
					player_seq += 1
					last_sent_player_seq = player_seq
					var touch_cmd := {
						"command": "touch",
						"player_seq": player_seq,
					}
					if not actor_id.is_empty():
						touch_cmd["mochling_id"] = actor_id
					command_requested.emit(touch_cmd)
					queue_redraw()
					_update_debug_hud()
					return

				# Empty-background left-click drag pans the camera freely when
				# no build tool is active (never interferes with grabs/pets/build).
				if not _is_build_tool_active():
					is_panning_camera = true
					_pan_mouse_button = MOUSE_BUTTON_LEFT
					_switch_to_manual_pan()
					pan_drag_start_mouse = btn_event.position
					pan_drag_start_scroll = Vector2(camera_scroll_x, camera_scroll_y)
					queue_redraw()
					return
			else:
				if is_dragging_shelf_item and dragged_shelf_idx >= 0 and dragged_shelf_idx < SHELF_ITEMS.size():
					var dropped_sim := screen_to_sim(btn_event.position)
					if SHELF_ITEMS[dragged_shelf_idx]["kind"] == "marker":
						if _get_shelf_slot_at(btn_event.position) < 0 and dropped_sim.y >= 0 and dropped_sim.y <= world_bounds.y:
							_place_bramble(dropped_sim.x)
					elif dropped_sim.x >= 0.5 and dropped_sim.x <= world_bounds.x - 0.5 and dropped_sim.y >= 0.5 and dropped_sim.y <= world_bounds.y - 0.5:
						var item_to_spawn: Dictionary = SHELF_ITEMS[dragged_shelf_idx]
						player_seq += 1
						last_sent_player_seq = player_seq
						command_requested.emit({
							"command": "spawn_entity",
							"kind": item_to_spawn["kind"],
							"shape": item_to_spawn["shape"],
							"color": item_to_spawn["color"],
							"x": snapped(dropped_sim.x, 0.1),
							"y": snapped(dropped_sim.y, 0.1),
							"player_seq": player_seq,
						})
						# Remember which placed item is a tart pod, so the
						# playful "yuck" reaction can key off the eat event.
						if item_to_spawn["kind"] == "food" and item_to_spawn["shape"] == "square" and item_to_spawn["color"] == "yellow":
							_pending_tart_spawn_seq = player_seq
						if item_to_spawn["shape"] == "circle" and item_to_spawn["color"] == "blue":
							_pending_ball_spawn_seq = player_seq
					is_dragging_shelf_item = false
					dragged_shelf_idx = -1
					queue_redraw()
					return

				if is_dragging and held_entity_id != "":
					var target_pos := sim_pos + drag_offset
					target_pos.x = clampf(target_pos.x, 0.5, world_bounds.x - 0.5)
					target_pos.y = clampf(target_pos.y, 0.5, world_bounds.y - 0.5)
					player_seq += 1
					last_sent_player_seq = player_seq
					pending_reconcile_entity_id = held_entity_id
					pending_reconcile_seq = player_seq
					var release_cmd := {
						"command": "end_grab",
						"entity_id": held_entity_id,
						"x": snapped(target_pos.x, 0.05),
						"y": snapped(target_pos.y, 0.05),
						"player_seq": player_seq,
					}
					# Flick-throw: a fast horizontal release hands the backend the
					# throw velocity so the ball rolls across the floor there.
					if absf(_drag_sim_vx) > DRAG_VX_THROW_THRESHOLD:
						release_cmd["vx"] = snapped(clampf(_drag_sim_vx, -4.0, 4.0), 0.1)
					command_requested.emit(release_cmd)
					var released_id := held_entity_id
					var release_vx := absf(_drag_sim_vx)
					is_dragging = false
					held_entity_id = ""
					_drag_sim_vx = 0.0
					_drag_last_motion_time = -1.0
					for ent in entities_data:
						if ent is Dictionary and str(ent.get("id", "")) == released_id:
							if str(ent.get("shape", "")) == "circle" and str(ent.get("color", "")) == "blue":
								if release_vx > DRAG_VX_THROW_THRESHOLD:
									_trigger_ball_bounce(released_id, -18.0, -clampf(release_vx * 55.0, 135.0, 230.0))
								else:
									_trigger_ball_bounce(released_id, -16.0, -135.0)
							break
					queue_redraw()
					_update_debug_hud()

				if is_caretaker_touching:
					is_caretaker_touching = false
					for v in _mochling_views_by_id.values():
						if is_instance_valid(v) and v.has_method("set_touching"):
							v.set_touching(false)
					if mochling_node and is_instance_valid(mochling_node):
						mochling_node.set_touching(false)
					player_seq += 1
					last_sent_player_seq = player_seq
					var rel_cmd := {
						"command": "release_touch",
						"player_seq": player_seq,
					}
					if not _last_touch_mochling_id.is_empty():
						rel_cmd["mochling_id"] = _last_touch_mochling_id
					command_requested.emit(rel_cmd)
					queue_redraw()
					_update_debug_hud()

		elif btn_event.button_index == MOUSE_BUTTON_RIGHT and btn_event.pressed:
			var rclick_slot := _get_shelf_slot_at(btn_event.position)
			if rclick_slot >= 0 and rclick_slot < SHELF_ITEMS.size() and str(SHELF_ITEMS[rclick_slot].get("kind", "")) == "marker":
				_place_bramble(null)
				return
			var target_ent := _find_entity_at(sim_pos, 1.2)
			if target_ent != {}:
				var target_id: String = str(target_ent.get("id", ""))
				if pointed_entity_id == target_id:
					pointed_entity_id = ""
					player_seq += 1
					last_sent_player_seq = player_seq
					command_requested.emit({
						"command": "point",
						"entity_id": null,
						"player_seq": player_seq,
					})
				else:
					pointed_entity_id = target_id
					player_seq += 1
					last_sent_player_seq = player_seq
					command_requested.emit({
						"command": "point",
						"entity_id": target_id,
						"player_seq": player_seq,
					})
			else:
				if pointed_entity_id != "":
					pointed_entity_id = ""
					player_seq += 1
					last_sent_player_seq = player_seq
					command_requested.emit({
						"command": "point",
						"entity_id": null,
						"player_seq": player_seq,
					})
			queue_redraw()
			_update_debug_hud()


func get_shelf_slot_rect(i: int) -> Rect2:
	if botanical_ui_active:
		var sx := shelf_origin.x + 10.0 + float(i) * (48.0 + 6.0)
		var sy := shelf_origin.y + 5.0
		return Rect2(sx, sy, 48.0, 48.0)
	var slot_x := shelf_origin.x + 6.0
	var slot_y := shelf_origin.y + 6.0 + float(i) * (52.0 + 6.0)
	return Rect2(slot_x, slot_y, 52.0, 52.0)


func _get_shelf_slot_at(mouse_pos: Vector2) -> int:
	for i in range(SHELF_ITEMS.size()):
		var rect := get_shelf_slot_rect(i)
		if rect.has_point(mouse_pos):
			return i
	return -1


func receive_player_ack(ack: Dictionary) -> void:
	if str(ack.get("status", "")) == "error":
		clear_local_interactions()
	# A placed tart pod was acknowledged: remember its real entity id so the
	# playful "yuck" reaction can key off the authoritative eat event.
	if (_pending_tart_spawn_seq > 0
			and str(ack.get("command", "")) in ["spawn_object", "spawn_entity"]
			and int(ack.get("last_applied_player_seq", 0)) >= _pending_tart_spawn_seq):
		var tart_id := str(ack.get("entity_id", ""))
		if not tart_id.is_empty():
			_tart_pod_ids[tart_id] = true
		_pending_tart_spawn_seq = -1
	if (_pending_ball_spawn_seq > 0
			and str(ack.get("command", "")) in ["spawn_object", "spawn_entity"]
			and int(ack.get("last_applied_player_seq", 0)) >= _pending_ball_spawn_seq):
		var ball_id := str(ack.get("entity_id", ""))
		if not ball_id.is_empty():
			_trigger_ball_bounce(ball_id, -22.0, -120.0)
		_pending_ball_spawn_seq = -1
	var ack_seq: int = int(ack.get("last_applied_player_seq", 0))
	if ack_seq > last_confirmed_player_seq:
		last_confirmed_player_seq = ack_seq
	_update_debug_hud()


func clear_local_interactions() -> void:
	is_panning_camera = false
	_pan_mouse_button = 0
	held_entity_id = ""
	is_dragging = false
	_drag_sim_vx = 0.0
	_drag_last_motion_time = -1.0
	is_dragging_shelf_item = false
	dragged_shelf_idx = -1
	pending_reconcile_entity_id = ""
	pending_reconcile_seq = 0
	is_caretaker_touching = false
	_last_touch_mochling_id = ""
	if mochling_node and is_instance_valid(mochling_node):
		mochling_node.set_touching(false)
	for rig in _mochling_views_by_id.values():
		if is_instance_valid(rig):
			rig.set_touching(false)
	pointed_entity_id = ""
	last_sent_player_seq = 0
	last_confirmed_player_seq = 0
	backend_last_applied_seq = 0
	queue_redraw()


func reset_presentation_sync() -> void:
	is_panning_camera = false
	_pan_mouse_button = 0
	_snap_camera = true
	ceremony_active = false
	ceremony_parents.clear()
	ceremony_progress = 0.0
	birth_cue_active = false
	birth_cue_child_id = ""
	birth_cue_timer = 0.0
	_last_seen_birth_event_id = ""
	# A fresh world may legitimately contain no play ball yet, so the one-time
	# family-demo spawn is rearmed; presentation cues all clear.
	_demo_play_ball_sent = false
	_tart_pod_ids.clear()
	_entity_bounce.clear()
	_entity_prev_sim_pos.clear()
	_pending_ball_spawn_seq = -1
	chime_pulse_sim = Vector2(-999.0, -999.0)
	chime_pulse_age = 99.0
	_chime_pulse_seen_key = ""
	taste_wiggle_sim = Vector2(-999.0, -999.0)
	taste_wiggle_time = 0.0
	_taste_wiggle_seen_key = ""
	_firefly_first_seen.clear()
	_clear_garden_presentation()
	if mochling_node and mochling_node.has_method("reset_presentation_sync"):
		mochling_node.reset_presentation_sync()
	for rig in _mochling_views_by_id.values():
		if rig != mochling_node and is_instance_valid(rig):
			rig.reset_presentation_sync()


func _clear_garden_presentation() -> void:
	_has_garden = false
	_garden_observation_mode = ""
	_garden_can_perceive_ripeness = false
	_prev_garden_mode = ""
	_last_garden_epoch = -1
	_prev_plant_portions.clear()
	_plant_visual_states.clear()
	_plant_state_history.clear()
	_plant_render_records.clear()
	if garden_panel and is_instance_valid(garden_panel) and garden_panel.has_method("clear_panel"):
		garden_panel.clear_panel()


func _update_garden_state(state: Dictionary) -> void:
	if state.has("timeline_epoch"):
		var epoch: int = int(state.get("timeline_epoch", _last_garden_epoch))
		if _last_garden_epoch != -1 and epoch != _last_garden_epoch:
			_prev_plant_portions.clear()
			_plant_visual_states.clear()
			_plant_state_history.clear()
		_last_garden_epoch = epoch
	if bool(state.get("presentation_sync", false)):
		_prev_plant_portions.clear()
		_plant_visual_states.clear()
		_plant_state_history.clear()

	var garden_val = state.get("garden", null)
	if not (garden_val is Dictionary) or garden_val.is_empty():
		_clear_garden_presentation()
		_rebuild_entity_render_records()
		return

	var garden: Dictionary = garden_val
	_has_garden = true
	_garden_observation_mode = str(garden.get("observation_mode", ""))
	_garden_can_perceive_ripeness = bool(garden.get("organism_can_perceive_ripeness", false))

	if _prev_garden_mode != _garden_observation_mode:
		_prev_garden_mode = _garden_observation_mode
		_prev_plant_portions.clear()
		_plant_visual_states.clear()
		_plant_state_history.clear()

	var plant_map: Dictionary = {}
	var plants_list = garden.get("plants", [])
	if plants_list is Array:
		for p_entry in plants_list:
			if p_entry is Dictionary:
				var pid: String = str(p_entry.get("entity_id", ""))
				if not pid.is_empty():
					plant_map[pid] = p_entry
	for ent in entities_data:
		if ent is Dictionary and ent.get("plant", null) is Dictionary:
			var eid: String = str(ent.get("id", ""))
			if not eid.is_empty():
				plant_map[eid] = ent["plant"]

	for eid in plant_map.keys():
		var p: Dictionary = plant_map[eid]
		var portions: int = int(p.get("portions", 0))
		var is_ripe: bool = bool(p.get("ripe", portions >= 1))
		var regrow_rem: float = float(p.get("regrow_remaining", 0.0))
		var regrow_sec_raw = p.get("regrowth_seconds", null)
		var has_regrow_sec: bool = regrow_sec_raw != null
		var regrow_sec: float = float(regrow_sec_raw) if has_regrow_sec else 0.0

		var vstate := "ripe"
		if _garden_can_perceive_ripeness:
			var had_prev: bool = _prev_plant_portions.has(eid)
			var prev_p: int = int(_prev_plant_portions.get(eid, portions))
			var prev_vstate: String = str(_plant_visual_states.get(eid, ""))

			if had_prev and portions < prev_p and prev_vstate != "depleting":
				vstate = "depleting"
			elif portions >= 1 or is_ripe:
				if had_prev and prev_p == 0:
					vstate = "ready"
				else:
					vstate = "ripe"
			else:
				if prev_vstate == "depleting":
					vstate = "depleted"
				elif has_regrow_sec and regrow_sec > 0.0 and regrow_rem > 0.0 and regrow_rem < regrow_sec:
					vstate = "regrowing"
				else:
					vstate = "depleted"
		else:
			vstate = "ripe"

		_prev_plant_portions[eid] = portions
		_plant_visual_states[eid] = vstate
		if not _plant_state_history.has(eid):
			_plant_state_history[eid] = []
		var hist: Array = _plant_state_history[eid]
		if hist.is_empty() or hist.back() != vstate:
			hist.append(vstate)

	if garden_panel and is_instance_valid(garden_panel) and garden_panel.has_method("update_garden"):
		garden_panel.update_garden(state)
		garden_panel.visible = _has_garden and not is_science_mode

	_rebuild_entity_render_records()


# --- Living Lab explanation presentation (Modes 1 and 2) ---

# Reads the optional assembled ExplanationEvent from the frame. Population frames
# carry it on the actor envelope; legacy 1.4 frames carry it at the top level.
# The top-level fallback is used only when the selected envelope is the frame's
# first envelope (the primary actor), so a wrong-actor join is impossible.
func _extract_explanation_event(state: Dictionary) -> Dictionary:
	var raw_list = state.get("mochlings", null)
	if raw_list is Array and not (raw_list as Array).is_empty():
		var chosen: Dictionary = {}
		var chosen_is_primary := false
		for item in raw_list:
			if item is Dictionary:
				var item_id := str(item.get("id", ""))
				if not _selected_mochling_id.is_empty() and item_id == _selected_mochling_id:
					chosen = item
					chosen_is_primary = item == (raw_list as Array)[0]
					break
		if chosen.is_empty():
			for item2 in raw_list:
				if item2 is Dictionary:
					chosen = item2
					chosen_is_primary = true
					break
		if not chosen.is_empty():
			var env_ev = chosen.get("explanation", null)
			if env_ev is Dictionary and not (env_ev as Dictionary).is_empty():
				return env_ev
			if chosen_is_primary:
				var top_ev = state.get("explanation", null)
				if top_ev is Dictionary and not (top_ev as Dictionary).is_empty():
					return top_ev
			return {}
	var top_ev2 = state.get("explanation", null)
	if top_ev2 is Dictionary and not (top_ev2 as Dictionary).is_empty():
		return top_ev2
	return {}


func _update_explanation_state(state: Dictionary) -> void:
	_explanation_event = _extract_explanation_event(state)
	# Quiet ticks (severity "quiet") draw no ambient pin, so they carry no hover
	# title either — same rule as ExplanationCardScript.get_uniform_ambient_glyph_for_event.
	if str(_explanation_event.get("severity", "")) == "quiet":
		_ambient_pin_title = ""
	else:
		_ambient_pin_title = _render_explanation_title(_explanation_event)


# Renders the ambient one-liner strictly from the runtime `keys` registry loaded
# from explanation_events.json. No GDScript copy of claim text exists here.
func _render_explanation_title(event: Dictionary) -> String:
	if event.is_empty():
		return ""
	var title_key := str(event.get("title_key", ""))
	if title_key.is_empty():
		return ""
	var keys: Dictionary = _explanation_card.get_key_registry() if _explanation_card else {}
	if keys.is_empty():
		return ""
	var params = event.get("parameters", {})
	if not (params is Dictionary):
		params = {}
	return str(ExplanationCardScript.format_from_keys(keys, title_key, params))


func has_explanation_event() -> bool:
	return not _explanation_event.is_empty()


func get_explanation_event() -> Dictionary:
	return _explanation_event.duplicate(true)


func get_explanation_card() -> Control:
	return _explanation_card


func is_explanation_card_open() -> bool:
	return _explanation_card != null and is_instance_valid(_explanation_card) and _explanation_card.visible


# The ambient pin is drawn only for events whose severity is not "quiet", and it
# is always the single uniform notebook_pin glyph (never entity-type specific).
func is_ambient_pin_visible() -> bool:
	return _ambient_pin_rect.has_area()


func get_ambient_pin_rect() -> Rect2:
	return _ambient_pin_rect


func get_ambient_pin_glyph() -> String:
	if _explanation_event.is_empty():
		return ""
	return str(ExplanationCardScript.get_uniform_ambient_glyph_for_event(_explanation_event))


func get_ambient_pin_title() -> String:
	return _ambient_pin_title


func _ambient_pin_center() -> Vector2:
	var rig: Node2D = get_active_mochling_view()
	if rig == null:
		return Vector2(-9999.0, -9999.0)
	var scale_f: float = meter_to_pixels / 58.0
	return sim_to_screen(rig.presented_sim_pos) + AMBIENT_PIN_HEAD_OFFSET * scale_f


func open_explanation_card() -> bool:
	if _explanation_event.is_empty() or _explanation_card == null or not is_instance_valid(_explanation_card):
		return false
	var anchor := _ambient_pin_center()
	if anchor.x < -1000.0:
		anchor = sim_to_screen(Vector2(world_bounds.x * 0.5, world_bounds.y * 0.5))
	_explanation_card.render_event(_explanation_event)
	_explanation_card.place_card_avoiding(anchor, _creature_screen_rect(), get_viewport_rect(), _collect_ui_avoid_rects())
	_explanation_card.show_card()
	return true


func close_explanation_card() -> void:
	if _explanation_card != null and is_instance_valid(_explanation_card):
		_explanation_card.dismiss_card()


func _creature_screen_rect() -> Rect2:
	var rig: Node2D = get_active_mochling_view()
	var center := Vector2(400.0, 400.0)
	if rig != null:
		center = sim_to_screen(rig.presented_sim_pos)
	var half := 46.0 * (meter_to_pixels / 58.0)
	return Rect2(center - Vector2(half, half * 1.3), Vector2(half * 2.0, half * 2.6))


# Rects of visible HUD controls the card must not overlap: main's panels, the
# UIController's bars, the garden panel, and the drawn supplies shelf.
func _collect_ui_avoid_rects() -> Array:
	var rects: Array = []
	var vp := get_viewport_rect()
	var max_area := vp.size.x * vp.size.y * 0.45
	var parent_node := get_parent()
	if parent_node:
		for child in parent_node.get_children():
			_collect_avoid_from_control(child, rects, max_area)
	rects.append(Rect2(shelf_origin, shelf_size))
	return rects


func _collect_avoid_from_control(node: Node, rects: Array, max_area: float) -> void:
	if not (node is Control) or node == self or node == _explanation_card:
		return
	var ctrl := node as Control
	if not ctrl.visible:
		return
	var r := ctrl.get_global_rect()
	if r.size.x <= 1.0 or r.size.y <= 1.0:
		return
	if r.get_area() <= max_area:
		rects.append(r)
		return
	# Full-rect containers (UIController, TerrariumView) are walked, not avoided
	# wholesale; their visible children are collected individually.
	for child in ctrl.get_children():
		_collect_avoid_from_control(child, rects, max_area)


# Mode 1 ambient pin: a single uniform notebook_pin glyph floating above the
# selected creature's head. Quiet ticks (severity "quiet") draw nothing. When
# hovered, the rendered title (strictly from the runtime key registry) is shown
# in a small paper bubble next to the pin.
func _draw_ambient_pin() -> void:
	if _explanation_event.is_empty() or get_ambient_pin_glyph() != "notebook_pin":
		_ambient_pin_rect = Rect2()
		return
	var center := _ambient_pin_center()
	if center.x < -1000.0:
		_ambient_pin_rect = Rect2()
		return
	var half := AMBIENT_PIN_SIZE * 0.5
	_ambient_pin_rect = Rect2(center - half, AMBIENT_PIN_SIZE).grow(3.0)

	if botanical_ui_active:
		var nf := get_night_factor()
		var tok := _BotanicalTheme.tokens(nf)
		# Delicate, low-opacity botanical stem down toward the creature
		var rig_b: Node2D = get_active_mochling_view()
		if rig_b != null:
			var head_b := sim_to_screen(rig_b.presented_sim_pos)
			var stem_col: Color = tok["border"]
			stem_col.a = 0.42
			draw_line(center + Vector2(0.0, half.y + 1.0), head_b - Vector2(0.0, 26.0), stem_col, 1.2, true)

		# Soft drop shadow + warm vellum / lantern-slate botanical seal
		var r := half.x + 1.0
		draw_circle(center + Vector2(0.0, 1.5), r + 0.5, tok["shadow"])
		draw_circle(center, r, tok["bg_card"])
		var rim_col: Color = tok["border_accent"] if _ambient_pin_hovered else tok["border"]
		draw_arc(center, r, 0.0, TAU, 28, rim_col, 1.8 if _ambient_pin_hovered else 1.2, true)

		# Crisp miniature journal vector icon inside the seal
		var icon_tex := _BotanicalTheme.make_svg_icon("journal", tok["accent_amber"] if _ambient_pin_hovered else tok["text_secondary"], 13)
		if icon_tex != null:
			draw_texture_rect(icon_tex, Rect2(center - Vector2(6.5, 6.5), Vector2(13.0, 13.0)), false)

		# Hover title pill in matching Day/Night botanical card style
		if _ambient_pin_hovered and not _ambient_pin_title.is_empty():
			var bfont: Font = ThemeDB.fallback_font
			var bfsz := 11
			var btsize := bfont.get_string_size(_ambient_pin_title, HORIZONTAL_ALIGNMENT_LEFT, -1, bfsz)
			var bpad := Vector2(10.0, 5.0)
			var bsize := btsize + bpad * 2.0
			var bpos := Vector2(
				clampf(_ambient_pin_rect.end.x + 8.0, 10.0, maxf(10.0, get_viewport_rect().size.x - bsize.x - 10.0)),
				clampf(center.y - bsize.y * 0.5, 52.0, maxf(52.0, get_viewport_rect().size.y - bsize.y - 10.0))
			)
			var bsb := _BotanicalTheme.make_card_box(nf, 10, 0, 0)
			draw_style_box(bsb, Rect2(bpos, bsize))
			draw_string(bfont, bpos + bpad + Vector2(0.0, btsize.y * 0.8), _ambient_pin_title,
				HORIZONTAL_ALIGNMENT_LEFT, -1, bfsz, tok["text_primary"])
		return

	# Stem down toward the creature head so the pin reads as attached to it.
	var rig: Node2D = get_active_mochling_view()
	if rig != null:
		var head := sim_to_screen(rig.presented_sim_pos)
		draw_line(center + Vector2(0.0, half.y), head, Color(0.05, 0.05, 0.04, 0.55), 1.5)

	# Paper disc with a wood ring; the accent ring appears on hover.
	draw_circle(center + Vector2(0.0, 1.5), half.x * 1.05, Color(0.0, 0.0, 0.0, 0.30))
	draw_circle(center, half.x, COLOR_PIN_PAPER)
	draw_arc(center, half.x - 1.0, 0.0, TAU, 24, COLOR_PIN_WOOD, 2.0, true)
	if _ambient_pin_hovered:
		draw_arc(center, half.x + 2.5, 0.0, TAU, 24, COLOR_PIN_ACCENT, 1.5, true)

	# Miniature notebook glyph inside the pin (paper page + wood spine).
	var page := Rect2(center - Vector2(4.5, 5.5), Vector2(9.0, 11.0))
	draw_rect(page, COLOR_PIN_PAPER, true)
	draw_rect(page, COLOR_PIN_WOOD, false, 1.0)
	draw_line(center + Vector2(-4.5, -1.5), center + Vector2(4.5, -1.5), COLOR_PIN_WOOD, 1.0)
	draw_line(center + Vector2(-4.5, 1.5), center + Vector2(4.5, 1.5), COLOR_PIN_WOOD, 1.0)

	# Hover title bubble (rendered strictly from the runtime key registry).
	if _ambient_pin_hovered and not _ambient_pin_title.is_empty():
		var font: Font = ThemeDB.fallback_font
		var fsz := 11
		var text_size := font.get_string_size(_ambient_pin_title, HORIZONTAL_ALIGNMENT_LEFT, -1, fsz)
		var pad := Vector2(7.0, 4.0)
		var bubble_size := text_size + pad * 2.0
		var bubble_pos := Vector2(
			clampf(_ambient_pin_rect.end.x + 6.0, 8.0, maxf(8.0, get_viewport_rect().size.x - bubble_size.x - 8.0)),
			clampf(center.y - bubble_size.y * 0.5, 30.0, maxf(30.0, get_viewport_rect().size.y - bubble_size.y - 8.0))
		)
		var bubble := Rect2(bubble_pos, bubble_size)
		draw_rect(bubble, COLOR_PIN_PAPER, true)
		draw_rect(bubble, COLOR_PIN_WOOD, false, 1.0)
		draw_string(font, bubble_pos + pad + Vector2(0.0, text_size.y * 0.8), _ambient_pin_title,
			HORIZONTAL_ALIGNMENT_LEFT, -1, fsz, InspectorStyle.TEXT_MAIN)


func _place_bramble(x) -> void:
	if x != null and (x < 0.5 or x > world_bounds.x - 0.5):
		return
	player_seq += 1
	last_sent_player_seq = player_seq
	command_requested.emit({"command": "place_bramble", "x": x, "player_seq": player_seq})


func _update_bramble(state: Dictionary) -> void:
	var incoming = state.get("bramblebounce")
	_bramble_coats.clear()
	if not incoming is Dictionary:
		_bramble = {}
		_push_age = 1.0
		return
	if int(incoming.get("push_seq", 0)) > int(_bramble.get("push_seq", 0)):
		_push_age = 0.0
	_bramble = incoming
	var family = state.get("mochlings")
	if family is Array:
		for actor in family:
			var look: Dictionary = actor.get("state", {}).get("appearance", {})
			_bramble_coats[actor.get("id", "")] = Color.from_string(str(look.get("accent_color", "")), BrambleArt.ROSE)


func _draw_bramble() -> void:
	if not _bramble.get("active", false):
		return
	var x := float(_bramble["x"])
	var foot := sim_to_screen(Vector2(x, _ground_y_at(x)))
	var radius := maxf(20, meter_to_pixels * 0.47)
	var coats := []
	for id in _bramble.get("contributors", []):
		coats.append(_bramble_coats.get(id, BrambleArt.ROSE))
	var edge := Vector2.RIGHT * float(_bramble["half_width"]) * meter_to_pixels
	draw_line(foot - edge, foot + edge, Color("#ffe4a3"), 3, true)
	BrambleArt.arch(self, foot, radius, _bramble, coats, _anim_time)
	if _push_age < 0.7 and (_shelf_overlay == null or _shelf_overlay.visible):
		var pos := sim_to_screen(Vector2(_bramble["push_x"], _bramble["push_y"]))
		var hue: Color = _bramble_coats.get(_bramble["push_actor"], BrambleArt.CREAM)
		hue.a = 1.0 - _push_age / 0.7
		draw_arc(pos, radius * (0.45 + _push_age * 2.4), 0, TAU, 40, hue, 3, true)


func update_world_state(state: Dictionary) -> void:
	_update_bramble(state)
	if state.has("is_paused"):
		_is_world_paused = bool(state.get("is_paused", false))

	var current_sim_time: float = float(state.get("sim_time", 0.0))
	_last_sim_time = current_sim_time

	# Authoritative family pairing ceremony and birth cue
	var family_val = state.get("family", null)
	if family_val is Dictionary:
		var pending = family_val.get("pending_birth", null)
		if pending is Dictionary and not pending.is_empty():
			# Backend adds duration_seconds:8, progress:0..1, ceremony:bool (new requests true; old saves false)
			var is_ceremony = bool(pending.get("ceremony", false))
			var p_ids_raw = pending.get("parent_ids", [])
			ceremony_parents.clear()
			if p_ids_raw is Array:
				for pid in p_ids_raw:
					ceremony_parents.append(str(pid))
			ceremony_duration = float(pending.get("duration_seconds", 8.0))
			ceremony_seconds_remaining = float(pending.get("seconds_remaining", 0.0))
			if pending.has("progress"):
				ceremony_progress = clampf(float(pending.get("progress", 0.0)), 0.0, 1.0)
			else:
				var elapsed = ceremony_duration - ceremony_seconds_remaining
				ceremony_progress = clampf(elapsed / maxf(0.1, ceremony_duration), 0.0, 1.0)
			ceremony_active = is_ceremony
		else:
			ceremony_active = false
			ceremony_parents.clear()
			ceremony_progress = 0.0

		# Authoritative birth event cue
		var events_raw = family_val.get("events", [])
		var found_recent_birth: bool = false
		if events_raw is Array:
			for ev in events_raw:
				if ev is Dictionary and str(ev.get("kind", "")) == "birth":
					var ev_id = str(ev.get("id", str(ev.get("sim_time", "")) + "_" + str(ev.get("child_id", ""))))
					var ev_time = float(ev.get("sim_time", 0.0))
					var time_diff = current_sim_time - ev_time
					# Birth cue should only use actual recent authoritative event and elapsed sim_time (bounded e.g. 2.0s)
					# World snapshots round time to 0.01s; event receipts retain the exact float.
					if time_diff >= -0.005001 and time_diff <= 2.5:
						birth_cue_active = true
						birth_cue_child_id = str(ev.get("child_id", "mochling"))
						birth_cue_timer = 2.5 - maxf(0.0, time_diff)
						_last_seen_birth_event_id = ev_id
						found_recent_birth = true
						break
		if not found_recent_birth:
			birth_cue_active = false
			birth_cue_child_id = ""
			birth_cue_timer = 0.0
	else:
		# Missing/legacy family clears all ritual overlays
		ceremony_active = false
		ceremony_parents.clear()
		ceremony_progress = 0.0
		birth_cue_active = false
		birth_cue_child_id = ""

	if state.has("habitat_profile"):
		habitat_profile = str(state.get("habitat_profile", "flat_debug"))
	if state.has("topology") and state["topology"] != null:
		topology_data = state["topology"]
	if state.has("zones"):
		_load_biome_zones(state["zones"])
	else:
		# A frame without zone data belongs to a different world: drop stale
		# ranges/ids so the strip and dressing reflect the current profile.
		# _biome_range() falls back to bounds-derived defaults when empty.
		_biome_zone_ranges = []
		_biome_zone_ids = []

	if state.has("bounds"):
		world_bounds = Vector2(float(state["bounds"].get("width", 16.0)), float(state["bounds"].get("height", 12.0)))

	if state.has("nest"):
		nest_center = Vector2(float(state["nest"].get("x", 2.5)), float(state["nest"].get("y", 2.5)))
		nest_radius = float(state["nest"].get("radius", 1.8))

	if state.has("day_cycle") and state["day_cycle"] != null and lighting_override == "auto":
		var day_cycle: Dictionary = state["day_cycle"]
		day_illumination = float(day_cycle.get("illumination", 1.0))
		is_night_state = bool(day_cycle.get("is_night", false))

	# Atmospheric weather: absent or malformed weather means clear stillness.
	var weather_val = state.get("weather", null)
	if weather_val is Dictionary:
		weather_kind = str(weather_val.get("kind", "clear"))
		weather_intensity = clampf(float(weather_val.get("intensity", 0.0)), 0.0, 1.0)
	else:
		weather_kind = "clear"
		weather_intensity = 0.0

	var incoming_seq: int = int(state.get("last_applied_player_seq", 0))
	if incoming_seq > backend_last_applied_seq:
		backend_last_applied_seq = incoming_seq

	if state.has("entities"):
		var incoming: Array = state["entities"].duplicate(true)
		for i in range(incoming.size()):
			var eid: String = str(incoming[i].get("id", ""))
			if is_dragging and eid == held_entity_id:
				for local_ent in entities_data:
					if str(local_ent.get("id", "")) == eid:
						incoming[i]["position"] = local_ent["position"]
						break
			elif eid == pending_reconcile_entity_id:
				if incoming_seq < pending_reconcile_seq:
					for local_ent in entities_data:
						if str(local_ent.get("id", "")) == eid:
							incoming[i]["position"] = local_ent["position"]
							break
				else:
					pending_reconcile_entity_id = ""
		entities_data = incoming

	if state.has("player"):
		var p: Dictionary = state["player"]
		if p.has("cursor_pos"):
			backend_hand_pos = Vector2(float(p["cursor_pos"].get("x", 8.0)), float(p["cursor_pos"].get("y", 6.0)))
		backend_touch_contact = bool(p.get("touch_contact", p.get("is_touching", false)))
		backend_gesture = str(p.get("gesture", "none"))

		if incoming_seq >= last_sent_player_seq:
			var raw_pointed = p.get("pointed_entity_id")
			if raw_pointed == null or str(raw_pointed) == "<null>" or str(raw_pointed) == "":
				pointed_entity_id = ""
			else:
				pointed_entity_id = str(raw_pointed)

	if state.has("mochlings"):
		var raw_list = state.get("mochlings")
		if raw_list is Array:
			var active_ids: Array[String] = []
			for m_env in raw_list:
				if m_env is Dictionary:
					var m_id: String = str(m_env.get("id", "")).strip_edges()
					if not m_id.is_empty():
						active_ids.append(m_id)
						var v: Node2D = null
						if _mochling_views_by_id.has(m_id):
							v = _mochling_views_by_id[m_id]
						else:
							if active_ids.size() == 1 and mochling_node and is_instance_valid(mochling_node) and (_mochling_views_by_id.is_empty() or not _mochling_views_by_id.values().has(mochling_node)):
								# Reuse primary scene rig for first actor
								v = mochling_node
							else:
								var moch_script = load("res://scripts/mochling_view.gd")
								v = moch_script.new()
								add_child(v)
							_mochling_views_by_id[m_id] = v
						v.visible = true
						if "suppress_legacy_speech_bubble" in v:
							v.suppress_legacy_speech_bubble = botanical_ui_active
						var m_state: Dictionary = m_env.get("state", {}).duplicate(true)
						if m_env.has("stage") and not m_state.has("stage"):
							m_state["stage"] = m_env["stage"]
						elif m_env.has("life_stage") and not m_state.has("stage"):
							m_state["stage"] = m_env["life_stage"]
						if state.has("timeline_epoch") and not m_state.has("timeline_epoch"):
							m_state["timeline_epoch"] = state["timeline_epoch"]
						if state.has("presentation_sync") and not m_state.has("presentation_sync"):
							m_state["presentation_sync"] = state["presentation_sync"]
						var is_this_touching := (is_caretaker_touching and (_last_touch_mochling_id == m_id or (_last_touch_mochling_id.is_empty() and _selected_mochling_id == m_id)))
						v.update_from_state(m_state, is_this_touching)

			# Reconcile removed actors
			var to_remove: Array = []
			for existing_id in _mochling_views_by_id.keys():
				if existing_id not in active_ids:
					to_remove.append(existing_id)
			for rem_id in to_remove:
				var rem_v = _mochling_views_by_id[rem_id]
				_mochling_views_by_id.erase(rem_id)
				if rem_v == mochling_node:
					rem_v.visible = false
				elif is_instance_valid(rem_v):
					rem_v.queue_free()

			if active_ids.is_empty():
				# Empty array clears all rigs
				if mochling_node and is_instance_valid(mochling_node):
					mochling_node.visible = false
	elif state.has("mochling") and mochling_node:
		# Legacy 1.4 compatibility: render existing single rig
		if not _mochling_views_by_id.is_empty():
			for v in _mochling_views_by_id.values():
				if v != mochling_node and is_instance_valid(v):
					v.queue_free()
			_mochling_views_by_id.clear()
		mochling_node.visible = true
		var moch_dict: Dictionary = state["mochling"].duplicate(true)
		if state.has("timeline_epoch") and not moch_dict.has("timeline_epoch"):
			moch_dict["timeline_epoch"] = state["timeline_epoch"]
		if state.has("presentation_sync") and not moch_dict.has("presentation_sync"):
			moch_dict["presentation_sync"] = state["presentation_sync"]
		mochling_node.update_from_state(moch_dict, is_caretaker_touching)

	_update_play_presentation(state)
	_update_entity_bounces_from_state(bool(state.get("presentation_sync", false)))
	_update_garden_state(state)
	_update_explanation_state(state)
	queue_redraw()
	_update_debug_hud()


# WS-3 play presentation: the family-demo play ball, the wind chime ripple cue,
# the benign tart reaction and the firefly fade-in bookkeeping. Everything is
# derived from the authoritative frame using observable cues only (actions and
# entity shape/colour); the only outgoing effect is the one-time demo ball
# spawn, sent through the ordinary validated caretaker spawn command.
func _update_play_presentation(state: Dictionary) -> void:
	var family_block = state.get("family", null)
	var family_present: bool = family_block is Dictionary and not (family_block as Dictionary).is_empty()

	# 1. One Bouncy Ball in the open play area of a --family-demo world, so the
	#    player immediately sees the play potential. Sent exactly once.
	if family_present and habitat_profile == "layered_habitat" and not _demo_play_ball_sent:
		var has_ball := false
		for ent in entities_data:
			if str(ent.get("shape", "")) == "circle" and str(ent.get("color", "")) == "blue" \
					and bool(ent.get("is_movable", true)):
				has_ball = true
				break
		if not has_ball:
			player_seq += 1
			last_sent_player_seq = player_seq
			command_requested.emit({
				"command": "spawn_object",
				"kind": "toy",
				"shape": "circle",
				"color": "blue",
				"x": 12.5,
				"y": 8.0,
				"player_seq": player_seq,
			})
		_demo_play_ball_sent = true

	# 2. Firefly fade-in bookkeeping (the backend owns spawn/despawn and drift).
	var present_ids := {}
	for ent in entities_data:
		var eid := str(ent.get("id", ""))
		if eid.begins_with("firefly_mote_"):
			if not _firefly_first_seen.has(eid):
				_firefly_first_seen[eid] = _anim_time
			present_ids[eid] = true
	for seen_id in _firefly_first_seen.keys():
		if not present_ids.has(seen_id):
			_firefly_first_seen.erase(seen_id)

	# 3. Wind chime ripple (push on a blue star) and tart taste reaction (eat).
	var actor_states: Array = []
	var mochlings_raw = state.get("mochlings", null)
	if mochlings_raw is Array and (mochlings_raw as Array).size() > 0:
		for m_env in mochlings_raw:
			if m_env is Dictionary and m_env.get("state", null) is Dictionary:
				actor_states.append([str(m_env.get("id", "")), m_env["state"]])
	elif state.get("mochling", null) is Dictionary:
		actor_states.append(["mochi-1", state["mochling"]])
	for entry in actor_states:
		var actor_id: String = entry[0]
		var m_state: Dictionary = entry[1]
		var action: Dictionary = m_state.get("action", {})
		var verb := str(action.get("verb", ""))
		var target_id := str(action.get("target_id", ""))
		var event_key := actor_id + "_" + str(int(m_state.get("action_event_seq", 0))) + "_" + verb + "_" + target_id
		if event_key.is_empty() or event_key == _chime_pulse_seen_key or event_key == _taste_wiggle_seen_key:
			continue
		if verb == "push" and not target_id.is_empty():
			var target_ent: Dictionary = {}
			for ent in entities_data:
				if str(ent.get("id", "")) == target_id:
					target_ent = ent
					break
			if not target_ent.is_empty() and str(target_ent.get("shape", "")) == "star" \
					and str(target_ent.get("color", "")) == "blue":
				_chime_pulse_seen_key = event_key
				chime_pulse_sim = _get_ent_pos(target_ent)
				chime_pulse_age = 0.0
		elif verb == "eat" and not target_id.is_empty():
			var taste_outcome := str(m_state.get("taste_outcome", ""))
			if taste_outcome == "tart" or _tart_pod_ids.has(target_id):
				_taste_wiggle_seen_key = event_key
				var pos: Dictionary = m_state.get("position", {})
				taste_wiggle_sim = Vector2(float(pos.get("x", 0.0)), float(pos.get("y", 0.0)))
				taste_wiggle_time = TASTE_WIGGLE_DURATION_S


# Expanding ripple ring when a wind chime (blue star toy) is pushed.
func _trigger_ball_bounce(eid: String, start_y: float = -12.0, start_vy: float = -140.0) -> void:
	if eid.is_empty():
		return
	_entity_bounce[eid] = {"y": start_y, "vy": start_vy}


func _step_entity_bounces(delta: float) -> void:
	if _entity_bounce.is_empty():
		return
	var dt := minf(delta, 0.05)
	var done_ids: Array = []
	for eid in _entity_bounce.keys():
		var st: Dictionary = _entity_bounce[eid]
		var y: float = float(st.get("y", 0.0))
		var vy: float = float(st.get("vy", 0.0))
		vy += 880.0 * dt
		y += vy * dt
		if y >= 0.0:
			y = 0.0
			vy = -vy * 0.62
			if absf(vy) < 24.0:
				done_ids.append(eid)
				continue
		st["y"] = y
		st["vy"] = vy
		_entity_bounce[eid] = st
	for eid in done_ids:
		_entity_bounce.erase(eid)
	queue_redraw()


func _update_entity_bounces_from_state(is_sync: bool) -> void:
	var live_ids: Dictionary = {}
	for ent in entities_data:
		if not (ent is Dictionary):
			continue
		var eid: String = str(ent.get("id", ""))
		if eid.is_empty():
			continue
		live_ids[eid] = true
		var cur_pos := _get_ent_pos(ent)
		var is_blue_circle := (str(ent.get("shape", "")) == "circle" and str(ent.get("color", "")) == "blue")
		if is_blue_circle and not is_sync and eid != held_entity_id and _entity_prev_sim_pos.has(eid):
			var prev_pos: Vector2 = _entity_prev_sim_pos[eid]
			var dx := absf(cur_pos.x - prev_pos.x)
			if dx > 0.015:
				var cur_b: Dictionary = _entity_bounce.get(eid, {})
				if cur_b.is_empty() or float(cur_b.get("y", 0.0)) >= -2.0:
					_trigger_ball_bounce(eid, 0.0, -clampf(dx * 850.0, 120.0, 230.0))
		_entity_prev_sim_pos[eid] = cur_pos
	for old_id in _entity_prev_sim_pos.keys():
		if not live_ids.has(old_id):
			_entity_prev_sim_pos.erase(old_id)
			_entity_bounce.erase(old_id)


func _draw_chime_pulse() -> void:
	if chime_pulse_age >= CHIME_PULSE_DURATION_S:
		return
	var t := clampf(chime_pulse_age / CHIME_PULSE_DURATION_S, 0.0, 1.0)
	var center := sim_to_screen(chime_pulse_sim)
	var alpha := (1.0 - t) * 0.55
	draw_arc(center, (0.3 + 1.3 * t) * meter_to_pixels, 0.0, TAU, 40,
		Color(0.78, 0.9, 1.0, alpha), 2.5, true)
	draw_arc(center, (0.2 + 0.8 * t) * meter_to_pixels, 0.0, TAU, 32,
		Color(0.92, 0.97, 1.0, alpha * 0.7), 1.5, true)


# Brief playful "yuck" wiggle cue above a Mochling that just ate a tart pod.
func _draw_taste_wiggle() -> void:
	if taste_wiggle_time <= 0.0:
		return
	var t := 1.0 - taste_wiggle_time / TASTE_WIGGLE_DURATION_S
	var center := sim_to_screen(taste_wiggle_sim) + Vector2(0.0, -1.25 * meter_to_pixels)
	var sway := sin(t * TAU * 4.0) * 5.0 * (1.0 - t)
	var col := Color(0.98, 0.85, 0.35, 0.9 * (1.0 - t * 0.5))
	for i in range(3):
		var yy := center.y + float(i) * 4.0
		draw_line(Vector2(center.x - 7.0 + sway, yy), Vector2(center.x + 7.0 - sway, yy), col, 2.0)


# Soft warm glow halo for a drifting firefly / sun-mote ambient event.
func on_daughter_state(d: Dictionary) -> void:
	var seq := int(d.get("seq", 0))
	if seq > _daughter_last_seq and seq > 0:
		_daughter_last_seq = seq
		var sp := str(d.get("speaker", "小花兒")).strip_edges()
		var p := str(d.get("poem", "")).strip_edges()
		var g := str(d.get("poem_gloss", "")).strip_edges()
		if not p.is_empty():
			var short_p := p.split("\n")[0]
			if short_p.length() > 26:
				short_p = short_p.substr(0, 25) + "…"
			_pavilion_verse_line = "%s: %s" % [sp, short_p]
			var short_g := g
			if short_g.length() > 54:
				short_g = short_g.substr(0, 53) + "…"
			_pavilion_verse_gloss = short_g
			_pavilion_verse_timer = 12.0
			queue_redraw()


func _draw_firefly_glow(screen_pos: Vector2, eid: String) -> void:
	var first_seen: float = float(_firefly_first_seen.get(eid, _anim_time - 1.5))
	var fade_in := clampf((_anim_time - first_seen) / 1.2, 0.0, 1.0)
	if fade_in <= 0.0:
		return
	var is_tide := eid.begins_with("tide_mote_")
	var phase := _anim_time * 5.0 + float(eid.hash() % 17)
	var pulse := 0.55 + 0.45 * sin(phase)
	var bob := Vector2(cos(phase * 0.45) * 2.5, sin(phase * 0.8) * 3.5)
	var pos := screen_pos + bob
	var radius := (0.42 + 0.14 * pulse) * meter_to_pixels
	if is_tide:
		# Iridescent seafoam-pearl tide-mote released from the Nautilus Conch
		draw_circle(pos, radius, Color(0.55, 0.96, 0.88, 0.16 * fade_in))
		draw_circle(pos, radius * 0.54, Color(0.72, 0.99, 0.94, 0.34 * fade_in * pulse))
		draw_circle(pos, radius * 0.24, Color(0.88, 1.0, 0.98, 0.72 * fade_in * pulse))
		draw_circle(pos, 3.6, Color(0.92, 1.0, 0.98, 0.95 * fade_in))
		draw_circle(pos + Vector2(-1.2, -1.2), 1.4, Color(1.0, 1.0, 1.0, fade_in))
		return
	# Soft luminous lantern-spore halo
	draw_circle(pos, radius, Color(1.0, 0.88, 0.48, 0.14 * fade_in))
	draw_circle(pos, radius * 0.52, Color(1.0, 0.94, 0.62, 0.28 * fade_in * pulse))
	draw_circle(pos, radius * 0.22, Color(1.0, 0.98, 0.78, 0.62 * fade_in * pulse))
	# Delicate fluttering translucent wings + glowing core
	var wing_flap := sin(_anim_time * 24.0 + float(eid.hash() % 11)) * 2.4
	var wing_col := Color(0.98, 0.96, 0.86, 0.42 * fade_in)
	_draw_ellipse(pos + Vector2(-4.5, -2.5 + wing_flap * 0.4), 4.2, 2.0, wing_col)
	_draw_ellipse(pos + Vector2(4.5, -2.5 - wing_flap * 0.4), 4.2, 2.0, wing_col)
	draw_circle(pos, 3.2, Color(1.0, 0.97, 0.76, 0.95 * fade_in))
	draw_circle(pos, 1.6, Color(1.0, 1.0, 0.94, fade_in))


# Unified world <-> screen coordinate transforms (single source of truth)
func sim_to_screen(p: Vector2) -> Vector2:
	return terrarium_origin + p * meter_to_pixels - Vector2(camera_scroll_x, camera_scroll_y)


func screen_to_sim(p: Vector2) -> Vector2:
	return (p + Vector2(camera_scroll_x, camera_scroll_y) - terrarium_origin) / meter_to_pixels


func _sim_to_screen(p: Vector2) -> Vector2:
	return sim_to_screen(p)


func _screen_to_sim(p: Vector2) -> Vector2:
	return screen_to_sim(p)


func get_visible_sim_rect() -> Rect2:
	var top_left_screen := Vector2(0.0, 28.0) if (_is_layered_profile() and camera_mode == "follow") else Vector2.ZERO
	var bot_right_screen := get_viewport_rect().size
	var p1 := screen_to_sim(top_left_screen)
	var p2 := screen_to_sim(bot_right_screen)
	return Rect2(p1, p2 - p1)


func _get_ent_pos(ent: Dictionary) -> Vector2:
	var p: Dictionary = ent.get("position", {})
	return Vector2(float(p.get("x", 0.0)), float(p.get("y", 0.0)))


func _find_entity_at(sim_pos: Vector2, radius_thresh: float = 0.9) -> Dictionary:
	var best_ent: Dictionary = {}
	var best_dist: float = radius_thresh
	for ent in entities_data:
		var eid: String = str(ent.get("id", ""))
		if eid == "nest" or eid == "wandering_mote":
			continue
		var p := _get_ent_pos(ent)
		var d := sim_pos.distance_to(p)
		if d < best_dist:
			best_dist = d
			best_ent = ent
	return best_ent


func _update_debug_hud() -> void:
	if not input_telemetry_label:
		return
	var drag_text := held_entity_id if (is_dragging and held_entity_id != "") else "none"
	var touch_text := "ON" if is_caretaker_touching else "OFF"
	var point_text := pointed_entity_id if (pointed_entity_id != "" and pointed_entity_id != "<null>") else "none"
	var cam_info := "Cam: %s (scroll: %.0f, %.0f)%s" % [
		camera_mode, camera_scroll_x, camera_scroll_y,
		" [Z: resume follow]" if camera_mode == "manual" else ""
	]
	input_telemetry_label.text = "Local: (%.2f, %.2f)m | Backend: (%.2f, %.2f)m | Seq: sent=%d ack=%d | Drag: %s | %s [F4 toggle]" % [
		caretaker_cursor.x, caretaker_cursor.y,
		backend_hand_pos.x, backend_hand_pos.y,
		last_sent_player_seq, last_confirmed_player_seq,
		drag_text, cam_info
	]


var _art_cache: Dictionary = {}


func _art(name: String) -> Texture2D:
	# TODO(export): switch to imported resources when an export preset exists.
	if _disabled_art_keys.get(name, false):
		return null
	if _art_cache.has(name):
		return _art_cache[name]
	var res_path := "res://art/" + name
	var global_path := ProjectSettings.globalize_path(res_path)
	if not FileAccess.file_exists(res_path) and not FileAccess.file_exists(global_path):
		_art_cache[name] = null
		return null
	var img: Image = null
	if name.ends_with(".svg"):
		var svg_text := FileAccess.get_file_as_string(res_path if FileAccess.file_exists(res_path) else global_path)
		if not svg_text.is_empty():
			img = Image.new()
			if img.load_svg_from_string(svg_text, 1.0) != OK:
				img = null
	else:
		img = Image.load_from_file(global_path)
	if img == null:
		_art_cache[name] = null
		return null
	var tex := ImageTexture.create_from_image(img)
	_art_cache[name] = tex
	return tex


func set_speech_pending_for_actor(actor_id: String, pending: bool) -> void:
	for mid in _mochling_views_by_id.keys():
		var v = _mochling_views_by_id[mid]
		if v != null and is_instance_valid(v):
			var want: bool = pending and (mid == actor_id or actor_id.is_empty())
			if v.is_speech_pending != want:
				v.is_speech_pending = want
				v._redraw_all()
	if _mochling_views_by_id.is_empty() and mochling_node != null and is_instance_valid(mochling_node):
		if mochling_node.is_speech_pending != pending:
			mochling_node.is_speech_pending = pending
			mochling_node._redraw_all()


func trigger_hand_feed_feedback_for_actor(actor_id: String, energy_gain: float = 0.0) -> void:
	if not _mochling_views_by_id.is_empty():
		var v = _mochling_views_by_id.get(actor_id, null)
		if v != null and is_instance_valid(v) and v.has_method("trigger_hand_feed_feedback"):
			v.trigger_hand_feed_feedback(energy_gain)
			return
	if mochling_node != null and is_instance_valid(mochling_node) and mochling_node.has_method("trigger_hand_feed_feedback"):
		mochling_node.trigger_hand_feed_feedback(energy_gain)


func set_missing_art_simulation(tex_name: String, is_missing: bool) -> void:
	if is_missing:
		_disabled_art_keys[tex_name] = true
	else:
		_disabled_art_keys.erase(tex_name)
	_rebuild_entity_render_records()
	queue_redraw()


# Horizontal-to-vertical aspect of non-square tileable textures, so world-anchored UVs keep the painted proportions.
const TEX_ASPECT := {"tex_wood.png": 1.8, "tex_root.png": 2.0}


func _tex_poly(sim_pts: PackedVector2Array, tex_name: String, tile_m: float, modulate: Color, fallback: Color) -> void:
	var screen_pts := PackedVector2Array()
	var uvs := PackedVector2Array()
	var tile_scale := maxf(0.001, tile_m)
	for p in sim_pts:
		screen_pts.append(sim_to_screen(p))
		var aspect: float = float(TEX_ASPECT.get(tex_name, 1.0))
		uvs.append(Vector2(p.x / (tile_scale * aspect), p.y / tile_scale))
	var tex := _art(tex_name)
	if tex != null:
		draw_colored_polygon(screen_pts, modulate, uvs, tex)
	else:
		draw_colored_polygon(screen_pts, fallback)


func _sprite(tex_name: String, sim_rect: Rect2, modulate := Color.WHITE, region_frac := Rect2(0, 0, 1, 1)) -> void:
	var tex := _art(tex_name)
	if tex == null:
		return
	var screen_pos := sim_to_screen(sim_rect.position)
	var screen_size := sim_rect.size * meter_to_pixels
	var screen_rect := Rect2(screen_pos, screen_size)
	var tex_sz := tex.get_size()
	var src_rect := Rect2(
		region_frac.position.x * tex_sz.x,
		region_frac.position.y * tex_sz.y,
		region_frac.size.x * tex_sz.x,
		region_frac.size.y * tex_sz.y
	)
	draw_texture_rect_region(tex, screen_rect, src_rect, modulate)


# Inner shadow along a closed sim-space outline: a ring fading from `col` at the edge to clear at `width_m` inward.
func _draw_soft_rim(outline_sim: PackedVector2Array, center_sim: Vector2, width_m: float, col: Color) -> void:
	var clear := Color(col.r, col.g, col.b, 0.0)
	var n := outline_sim.size()
	for i in range(n):
		var a := outline_sim[i]
		var b := outline_sim[(i + 1) % n]
		var a_in := a + (center_sim - a).normalized() * width_m
		var b_in := b + (center_sim - b).normalized() * width_m
		draw_polygon(
			PackedVector2Array([sim_to_screen(a), sim_to_screen(b), sim_to_screen(b_in), sim_to_screen(a_in)]),
			PackedColorArray([col, col, clear, clear])
		)


# Pillar x near `start_x`, stepping inward (`dir`), whose 0.55 m column between y0 and y1 crosses no ramp.
# Returns NAN if no clear position exists within 3 m (or before `limit_x`).
func _clear_pillar_x(surfaces: Array, start_x: float, dir: float, y0: float, y1: float, limit_x: float) -> float:
	var x := start_x
	for _i in range(13):
		if (dir > 0.0 and x > limit_x - 0.3) or (dir < 0.0 and x < limit_x + 0.3):
			return NAN
		var blocked := false
		for r in surfaces:
			if not bool(r.get("is_ramp", false)):
				continue
			var rxs: float = float(r.get("x_start", 0.0))
			var rxe: float = float(r.get("x_end", 0.0))
			if x + 0.4 < rxs or x - 0.4 > rxe:
				continue
			var rys: float = float(r.get("y_start", 0.0))
			var rye: float = float(r.get("y_end", 0.0))
			var lo := minf(rys, rye)
			var hi := maxf(rys, rye)
			if hi > y0 + 0.05 and lo < y1 - 0.05:
				blocked = true
				break
		if not blocked:
			return x
		x += dir * 0.25
	return NAN


func _get_surface_material(zone_id: String) -> Dictionary:
	match zone_id:
		"nest_nook":
			return {"tex": "tex_earth.png", "fallback": Color("#3B2E22")}
		"main_floor", "alcove", "garden":
			return {"tex": "tex_stone_floor.png", "fallback": Color("#4A4B45")}
		"nursery", "lookout":
			return {"tex": "tex_wood.png", "fallback": Color("#5A4030")}
		"bridge":
			return {"tex": "tex_root.png", "fallback": Color("#4A3A28")}
		_:
			return {"tex": "tex_earth.png", "fallback": Color("#3B2E22")}


func _draw() -> void:
	_plant_render_records.clear()
	_entity_draw_records.clear()

	if _is_layered_profile():
		_draw_layered_habitat()
	else:
		_draw_flat_habitat()

	# Day/night dusk tint + warm nest glow (world-level visual phenomenon)
	_draw_day_night()

	if camera_mode == "manual" and not observation_mode and not botanical_ui_active:
		var hint := "Free camera · Z to follow"
		var hint_pos := Vector2(get_viewport_rect().size.x * 0.5 - 95.0, 50.0)
		draw_string_outline(ThemeDB.fallback_font, hint_pos, hint, HORIZONTAL_ALIGNMENT_LEFT, -1, 14, 5, Color(0.05, 0.08, 0.09, 0.9))
		draw_string(ThemeDB.fallback_font, hint_pos, hint, HORIZONTAL_ALIGNMENT_LEFT, -1, 14, Color(0.95, 0.93, 0.78))

	# Pairing ritual ceremony: soft shared glow, ribbons/pollen, seed light forming over nest
	_draw_pairing_ceremony()

	# Emergence cue upon actual birth
	_draw_birth_cue()

	# WS-3 play presentation: wind chime ripple and tart taste wiggle
	_draw_bramble()
	_draw_chime_pulse()
	_draw_taste_wiggle()

	if not observation_mode:
		# Science Mode Gaze Bezier Arc
		_draw_science_gaze_arcs()

		# Living Lab Mode 1: uniform ambient notebook pin (notable events only)
		_draw_ambient_pin()

		# WS-C biome quick-jump strip (multi_biome worlds only)
		_draw_biome_strip()

	# WS-B atmospheric weather overlay (layered worlds with active weather only)
	_draw_weather()

	# Symbiotic Conservatory ambient drifting spores & night pearl-spore glow
	if _is_layered_profile() and ConservatoryArt.has_assets():
		ConservatoryArt.draw_ambient_spores_and_glow(self, 0.0, ConservatoryArt.slice_end_x(self), world_bounds.y)

	# Caretaker Supplies Shelf + dragged shelf ghost render on ShelfOverlay (z_index = 2)
	# so Mochlings climbing near the top-right never draw on top of the supplies panel.
	if not observation_mode:
		if _shelf_overlay != null:
			_shelf_overlay.queue_redraw()
		else:
			_draw_shelf()
			if is_dragging_shelf_item and dragged_shelf_idx >= 0 and dragged_shelf_idx < SHELF_ITEMS.size():
				var dragged_item: Dictionary = SHELF_ITEMS[dragged_shelf_idx]
				_draw_shelf_item_shape(shelf_drag_mouse_pos, dragged_item["shape"], dragged_item["color"], 22.0, self, str(dragged_item.get("kind", "")))

		# Caretaker Hand Cursor / Pointing Beam
		if _pointer_seen or is_dragging or is_caretaker_touching:
			var cursor_screen := _sim_to_screen(caretaker_cursor)
			_draw_caretaker_cursor(cursor_screen)


# Day/night presentation: dusk tint over the habitat plus a warm nest glow.
# Purely visual; the authoritative cycle lives in the backend simulation.
# Pairing ritual presentation: soft shared glow, subtle ribbons/pollen,
# and a soft seed of light forming over the nest. Presentation-only, uses actual rig positions.
func _draw_pairing_ceremony() -> void:
	if not ceremony_active:
		return

	var nest_screen := sim_to_screen(nest_center) - Vector2(0, 0.8 * meter_to_pixels)
	var prog := ceremony_progress

	# 1. Soft glow around ACTUAL parent rigs
	for pid in ceremony_parents:
		var rig_node = _mochling_views_by_id.get(pid, null)
		if rig_node == null and pid == _selected_mochling_id:
			rig_node = mochling_node
		if rig_node and is_instance_valid(rig_node) and rig_node.visible:
			var rig_screen := sim_to_screen(rig_node.target_sim_pos)
			var glow_pulse := 0.7 + 0.3 * sin(_last_sim_time * 2.5)
			var glow_r := (36.0 + 10.0 * prog) * (meter_to_pixels / 58.0)
			draw_circle(rig_screen, glow_r, Color(0.95, 0.88, 0.65, 0.12 * glow_pulse))
			draw_circle(rig_screen, glow_r * 0.6, Color(1.0, 0.95, 0.80, 0.18 * glow_pulse))

	# 2. Subtle pollen / ribbons between parents and nest
	var parent_positions: Array[Vector2] = []
	for pid in ceremony_parents:
		var p_pos = target_sim_position(pid)
		if p_pos != null:
			parent_positions.append(sim_to_screen(p_pos))

	for p_screen in parent_positions:
		var mid := (p_screen + nest_screen) * 0.5 + Vector2(0, -25.0 * sin(prog * PI))
		var ribbon_pts := PackedVector2Array()
		var segs := 16
		for i in range(segs + 1):
			var t := float(i) / float(segs)
			var pt := (1.0 - t) * (1.0 - t) * p_screen + 2.0 * (1.0 - t) * t * mid + t * t * nest_screen
			ribbon_pts.append(pt)
		draw_polyline(ribbon_pts, Color(0.92, 0.85, 0.65, 0.25 * (0.5 + 0.5 * prog)), 2.0)

		# Pollen sparkles drifting along path
		for k in range(3):
			var sparkle_t := fmod(_last_sim_time * 0.4 + float(k) * 0.33, 1.0)
			var spark_pt := (1.0 - sparkle_t) * (1.0 - sparkle_t) * p_screen + 2.0 * (1.0 - sparkle_t) * sparkle_t * mid + sparkle_t * sparkle_t * nest_screen
			var spark_offset := Vector2(sin(_last_sim_time * 4.0 + float(k)) * 6.0, cos(_last_sim_time * 3.0 + float(k)) * 4.0)
			draw_circle(spark_pt + spark_offset, 2.5, Color(1.0, 0.92, 0.70, 0.6))

	# 3. Soft glowing seed forming at the nest over the eight seconds
	var seed_r := (4.0 + 14.0 * prog) * (meter_to_pixels / 58.0)
	var seed_pulse := 0.85 + 0.15 * sin(_last_sim_time * 3.5)
	# Outer soft aura
	draw_circle(nest_screen, seed_r * 2.5, Color(0.98, 0.92, 0.70, 0.15 * prog * seed_pulse))
	# Inner glowing core
	draw_circle(nest_screen, seed_r, Color(1.0, 0.96, 0.82, 0.75 * prog * seed_pulse))
	draw_circle(nest_screen, seed_r * 0.5, Color(1.0, 1.0, 0.95, 0.8 * prog))
	# A visible seed outline above the nest makes the forming life legible.
	draw_arc(nest_screen, seed_r * 1.25, 0, TAU, 32, Color(1.0, 0.92, 0.65, 0.7 * prog), 2.0)



# Brief emergence cue upon actual authoritative birth event
func _draw_birth_cue() -> void:
	if not birth_cue_active:
		return

	var nest_screen := sim_to_screen(nest_center)
	var cue_fraction := clampf(birth_cue_timer / 2.5, 0.0, 1.0) # 1.0 -> 0.0
	var burst_r := (20.0 + (1.0 - cue_fraction) * 60.0) * (meter_to_pixels / 58.0)
	var alpha := cue_fraction * 0.7

	# Expanding soft ring
	draw_arc(nest_screen, burst_r, 0, TAU, 32, Color(0.95, 0.92, 0.75, alpha), 3.0)
	draw_circle(nest_screen, burst_r * 0.4, Color(1.0, 0.98, 0.88, alpha * 0.3))


func _draw_day_night() -> void:
	if day_illumination >= 0.999 and nest_glow < 0.01:
		return

	if not (_is_layered_profile() and ConservatoryArt.has_assets()):
		var dusk_alpha: float = clampf(1.0 - day_illumination, 0.0, 1.0) * 0.34
		var dusk_tint := Color(0.08, 0.14, 0.19, dusk_alpha)
		var origin_screen := sim_to_screen(Vector2.ZERO)
		var size_px := world_bounds * meter_to_pixels
		draw_rect(Rect2(origin_screen, size_px), dusk_tint)
	else:
		ConservatoryArt.draw_night_atmosphere(self)

	if nest_glow > 0.01:
		var nest_screen := sim_to_screen(nest_center)
		var base_r := nest_radius * meter_to_pixels
		ConservatoryArt.draw_soft_glow(self, nest_screen, base_r * 2.1, Color(1.0, 0.84, 0.50, nest_glow * 0.48), 18)


# ---------------------------------------------------------------------------
# WS-B atmospheric weather overlay. Presentation only: the kind/intensity pair
# comes from the authoritative world frame's `weather` record and is rendered
# as soft screen-space atmosphere. Clear weather or a near-zero intensity
# draws nothing at all -- stillness is the default.
# ---------------------------------------------------------------------------

const WEATHER_RAIN_STREAKS := 28
const WEATHER_SUNBEAM_SHAFTS := 4
const WEATHER_BREEZE_LEAVES := 10


func _draw_weather() -> void:
	if not _is_layered_profile() or weather_kind == "clear" or weather_intensity <= 0.01:
		return
	var vp_size := get_viewport_rect().size
	if vp_size.x < 50.0 or vp_size.y < 50.0:
		vp_size = Vector2(1280.0, 720.0)
	match weather_kind:
		"light_rain":
			_draw_weather_light_rain(vp_size)
		"sunbeams":
			_draw_weather_sunbeams(vp_size)
		"warm_breeze":
			_draw_weather_warm_breeze(vp_size)


# ~28 delicate low-opacity cool-blue diagonal streaks falling deterministically
# across the visible viewport, plus 2-3 subtle expanding water rings where the
# rain meets the puddle / tidepool area.
func _draw_weather_light_rain(vp_size: Vector2) -> void:
	var col := Color(0.72, 0.84, 0.92, 0.22 * weather_intensity)
	var fall := Vector2(0.42, 1.0).normalized()
	var streak_len := 30.0
	var drop_speed := 360.0
	var span := vp_size.y + streak_len * 2.0
	for i in range(WEATHER_RAIN_STREAKS):
		var phase := fmod(_anim_time * drop_speed + float(i) * 97.31, span) - streak_len
		var x := fmod(float(i) * 131.7 + phase * 0.42 + 60.0, vp_size.x + 120.0) - 60.0
		var top := Vector2(x, phase)
		draw_line(top, top + fall * streak_len, col, 1.4)

	var ring_sims := _weather_ring_sim_points()
	if ring_sims.is_empty():
		return
	for k in range(3):
		var cycle := fmod(_anim_time * 0.42 + float(k) * 0.37, 1.0)
		var center := sim_to_screen(ring_sims[k % ring_sims.size()])
		var alpha := (1.0 - cycle) * 0.20 * weather_intensity
		var radius := (5.0 + 18.0 * cycle) * (meter_to_pixels / 58.0)
		draw_arc(center, radius, 0.0, TAU, 24, Color(0.72, 0.84, 0.92, alpha), 1.3, true)


# Sim positions of standing water where rain rings can land: the beach
# tidepool for biome-dressed worlds, else the main-floor puddle.
func _weather_ring_sim_points() -> Array:
	var pts: Array = []
	if _is_biome_dressed_world():
		var b := _biome_range(3)
		var x0: float = float(b[0])
		var x1: float = float(b[1])
		pts.append(Vector2(lerpf(x0, x1, 0.5), world_bounds.y - 0.62))
		pts.append(Vector2(lerpf(x0, x1, 0.66), world_bounds.y - 0.58))
		return pts
	for surf in topology_data.get("surfaces", []):
		if str(surf.get("zone_id", "")) == "main_floor" and not bool(surf.get("is_ramp", false)):
			var xs: float = float(surf.get("x_start", 0.0))
			var xe: float = float(surf.get("x_end", 0.0))
			var ys: float = float(surf.get("y_start", 0.0))
			pts.append(Vector2(xs + 0.62 * (xe - xs), ys + 0.05))
			pts.append(Vector2(xs + 0.52 * (xe - xs), ys + 0.05))
			break
	if pts.is_empty():
		pts.append(Vector2(world_bounds.x * 0.62, world_bounds.y * 0.5))
	return pts


# 3-4 soft warm diagonal light shafts angling gently from the top of the
# viewport, each fading to fully transparent at its bottom edge.
func _draw_weather_sunbeams(vp_size: Vector2) -> void:
	var top_col := Color(1.0, 0.94, 0.72, 0.07 * weather_intensity)
	var bot_col := Color(1.0, 0.94, 0.72, 0.0)
	for k in range(WEATHER_SUNBEAM_SHAFTS):
		var sway := 16.0 * sin(_anim_time * 0.35 + float(k) * 1.3)
		var top_w := 30.0 + 10.0 * float(k % 2)
		var bot_w := top_w * 2.6
		var drift := vp_size.y * 0.55
		var x_top := vp_size.x * (0.12 + 0.21 * float(k)) + sway
		var pts := PackedVector2Array([
			Vector2(x_top, -24.0),
			Vector2(x_top + top_w, -24.0),
			Vector2(x_top + drift + bot_w, vp_size.y + 24.0),
			Vector2(x_top + drift, vp_size.y + 24.0),
		])
		draw_polygon(pts, PackedColorArray([top_col, top_col, bot_col, bot_col]))


# ~10 tiny muted sage/ochre leaf slivers gliding gently horizontally across the
# visible viewport, tumbling slowly as the breeze carries them.
func _draw_weather_warm_breeze(vp_size: Vector2) -> void:
	for i in range(WEATHER_BREEZE_LEAVES):
		var speed := 42.0 + 14.0 * float(i % 3)
		var span := vp_size.x + 120.0
		var x := fmod(float(i) * 173.3 + _anim_time * speed, span) - 60.0
		var base_y := 46.0 + float(i) * (vp_size.y - 92.0) / float(WEATHER_BREEZE_LEAVES)
		var bob := 10.0 * sin(_anim_time * 1.3 + float(i) * 2.1)
		var pos := Vector2(x, base_y + bob)
		var rot := 0.6 * sin(_anim_time * 2.0 + float(i))
		var col := Color(0.56, 0.62, 0.42, 0.30 * weather_intensity)
		if i % 3 == 1:
			col = Color(0.72, 0.62, 0.38, 0.28 * weather_intensity)
		var dir := Vector2(cos(rot), sin(rot)) * 5.5
		var perp := Vector2(-dir.y, dir.x) * 0.35
		draw_colored_polygon(PackedVector2Array([pos - dir, pos + perp, pos + dir]), col)


func _draw_flat_habitat() -> void:
	var habitat_w := world_bounds.x * meter_to_pixels
	var habitat_h := world_bounds.y * meter_to_pixels

	# Wooden Cabinet Enclosure with Beveled Frame
	var border_rect := Rect2(terrarium_origin - Vector2(16, 16), Vector2(habitat_w + 32, habitat_h + 32))
	draw_rect(border_rect, COLOR_BORDER_WOOD, true)
	draw_rect(border_rect, Color(0, 0, 0, 0.45), false, 3.5)

	# Inner Habitat Floor
	var floor_rect := Rect2(terrarium_origin, Vector2(habitat_w, habitat_h))
	draw_rect(floor_rect, COLOR_BG_FLOOR, true)
	draw_rect(floor_rect, COLOR_BORDER_INNER, false, 2.5)

	# Organic Moss Patches
	for moss in MOSS_PATCHES:
		var moss_pos := _sim_to_screen(moss["sim"])
		_draw_ellipse(moss_pos, moss["rx"], moss["ry"], Color(0.24, 0.35, 0.22, 0.55))

	# Smooth River Pebbles with 3D Depth
	for peb in FLOOR_PEBBLES:
		var peb_pos := _sim_to_screen(peb["sim"])
		var peb_r: float = peb["r"]
		var tone: float = peb["tone"]
		draw_circle(peb_pos + Vector2(0, peb_r * 0.3), peb_r * 0.9, Color(0, 0, 0, 0.22))
		draw_circle(peb_pos, peb_r, Color(0.48 * tone, 0.45 * tone, 0.40 * tone))
		draw_circle(peb_pos + Vector2(-peb_r * 0.25, -peb_r * 0.25), peb_r * 0.35, Color(0.65 * tone, 0.62 * tone, 0.58 * tone))

	# Braided Straw Nest
	_draw_nest_hollow(nest_center, nest_radius)

	for ent in entities_data:
		_draw_entity(ent)


func _draw_layered_habitat() -> void:
	var W: float = world_bounds.x
	var H: float = world_bounds.y
	var surfaces: Array = topology_data.get("surfaces", [])
	var use_conservatory := ConservatoryArt.has_assets()
	var cons_x_end := ConservatoryArt.slice_end_x(self) if use_conservatory else 0.0

	# 1. Deep backdrop with parallax
	var world_screen_rect := Rect2(sim_to_screen(Vector2.ZERO), Vector2(W * meter_to_pixels, H * meter_to_pixels))
	var tex_backdrop := _art("backdrop_deep.png")
	if tex_backdrop != null:
		var tex_sz := tex_backdrop.get_size()
		var scale_to_tex := Vector2(
			tex_sz.x / maxf(1.0, world_screen_rect.size.x),
			tex_sz.y / maxf(1.0, world_screen_rect.size.y)
		)
		var offset := Vector2(camera_scroll_x, camera_scroll_y) * 0.35 * scale_to_tex
		draw_texture_rect_region(tex_backdrop, world_screen_rect, Rect2(offset, tex_sz), Color(0.55, 0.58, 0.55))
	else:
		draw_rect(world_screen_rect, Color("#1A1F1C"), true)

	# 2. Back wall (only outside the Conservatory vertical slice so mist shines through)
	if not use_conservatory or cons_x_end < W:
		var wall_x0 := cons_x_end if use_conservatory else 0.0
		var world_poly := PackedVector2Array([
			Vector2(wall_x0, 0),
			Vector2(W, 0),
			Vector2(W, H),
			Vector2(wall_x0, H),
		])
		_tex_poly(world_poly, "tex_stone_wall.png", 6.0, Color(0.36, 0.38, 0.35), Color("#2A2D28"))

	# 2b. Four-biome atmospheric dressing (washes, arches, hills, trunks,
	# canopy) sits on the back wall, behind every opening, mass and prop.
	if _is_biome_dressed_world():
		_draw_biome_backdrops(W, H)

	# 2c. Symbiotic Conservatory (A3) distant mist, light shafts & midground breathing flora
	if use_conservatory:
		var nest_end: float = float(_biome_range(0)[1]) if _is_biome_dressed_world() else cons_x_end
		ConservatoryArt.draw_backdrop_and_midground(self, 0.0, nest_end, H)
		ConservatoryArt.draw_other_biomes_backdrop(self, H)
		var bells_shelf_y := H * 0.55
		for s in surfaces:
			if not bool(s.get("is_ramp", false)) and int(s.get("level", 0)) == 1 and float(s.get("x_start", 99.0)) < nest_end:
				bells_shelf_y = float(s.get("y_start", bells_shelf_y))
				break
		ConservatoryArt.draw_hanging_seedbells(self, 0.0, nest_end, bells_shelf_y)

	# 3. Openings into the deep backdrop (topology-derived)
	var cons_arch_drawn := false
	var cons_bells_y := 5.5
	for surf in surfaces:
		var is_ramp: bool = bool(surf.get("is_ramp", false))
		var xs: float = float(surf.get("x_start", 0.0))
		var xe: float = float(surf.get("x_end", 0.0))
		var ys: float = float(surf.get("y_start", 0.0))
		var ye: float = float(surf.get("y_end", 0.0))
		var surf_len := xe - xs
		if not is_ramp and surf_len >= 8.0:
			var cx := (xs + xe) * 0.5
			var arch_w := minf(4.0, 0.35 * surf_len)
			if use_conservatory and cx < cons_x_end:
				# Place exactly ONE hero nautilus-pod arch on the primary elevated Nest shelf (not stacked on every floor!)
				if int(surf.get("level", 0)) >= 1 and not cons_arch_drawn:
					ConservatoryArt.draw_nautilus_arch(self, cx, ys, arch_w)
					cons_bells_y = ys
					cons_arch_drawn = true
				continue
			var arch_r := arch_w * 0.5
			var y_bot := ys - 0.2
			var top_y := maxf(0.3, y_bot - 2.6)
			var y_arc_center := top_y + arch_r
			var arch_pts := PackedVector2Array()
			arch_pts.append(Vector2(cx - arch_r, y_bot))
			if y_arc_center < y_bot:
				arch_pts.append(Vector2(cx - arch_r, y_arc_center))
			var arc_count := 16
			for i in range(arc_count):
				var ang := PI - float(i) * PI / float(arc_count - 1)
				arch_pts.append(Vector2(cx + cos(ang) * arch_r, y_arc_center - sin(ang) * arch_r))
			if y_arc_center < y_bot:
				arch_pts.append(Vector2(cx + arch_r, y_bot))

			_tex_poly(arch_pts, "backdrop_deep.png", 12.0, Color(0.62, 0.66, 0.62), Color("#1A1F1C"))

			_draw_soft_rim(arch_pts, Vector2(cx, y_bot - 1.0), 0.35, Color(0.08, 0.08, 0.07, 0.75))
			# Hand-painted mossy stone archway frame around the cavern opening
			if _art("prop_arch_frame.png") != null:
				var frame_pad_x := arch_w * 0.16
				var frame_pad_top := 0.35
				var frame_rect := Rect2(
					cx - arch_r - frame_pad_x,
					top_y - frame_pad_top,
					arch_w + frame_pad_x * 2.0,
					(y_bot - top_y) + frame_pad_top + 0.12
				)
				_sprite("prop_arch_frame.png", frame_rect, Color(0.92, 0.94, 0.90, 0.96))

	# 4. Baked light (skip heavy black shadow over Conservatory slice so sunlit mist stays luminous)
	if not use_conservatory or cons_x_end < W:
		var light_x0 := cons_x_end if use_conservatory else 0.0
		var light_screen_pts := PackedVector2Array([
			sim_to_screen(Vector2(light_x0, 0)),
			sim_to_screen(Vector2(W, 0)),
			sim_to_screen(Vector2(W, H)),
			sim_to_screen(Vector2(light_x0, H)),
		])
		var light_cols := PackedColorArray([
			Color(1.0, 0.86, 0.6, 0.04),
			Color(1.0, 0.86, 0.6, 0.16),
			Color(0.0, 0.0, 0.0, 0.25),
			Color(0.0, 0.0, 0.0, 0.25),
		])
		draw_polygon(light_screen_pts, light_cols)

	# 5. Back props (behind masses) — walkable flats only, never ramps.
	for surf in surfaces:
		if bool(surf.get("is_ramp", false)):
			continue
		var zid: String = str(surf.get("zone_id", ""))
		var xs: float = float(surf.get("x_start", 0.0))
		var xe: float = float(surf.get("x_end", 0.0))
		var ys: float = float(surf.get("y_start", 0.0))
		if use_conservatory and (xs + xe) * 0.5 < cons_x_end:
			continue
		if zid == "garden":
			var glass_w := maxf(0.0, (xe - 0.5) - (xs + 0.5))
			var glass_rect := Rect2(xs + 0.5, ys - 2.8, glass_w, 2.8)
			_sprite("prop_glass.png", glass_rect, Color(0.85, 0.9, 0.85, 0.9))
			_draw_greenhouse_frame(glass_rect)
		elif zid == "alcove":
			var pillar_rect := Rect2((xe - 2.0) - 0.55, ys - 3.6, 1.1, 3.6)
			_draw_ground_contact_shadow(Rect2((xe - 2.0) - 0.68, ys - 0.14, 1.36, 0.28))
			_sprite("prop_pillar.png", pillar_rect)

	if not use_conservatory or 0.8 * W >= cons_x_end:
		var lamp_rect := Rect2(0.8 * W - 0.8, 0.0, 1.6, 2.0)
		_sprite("prop_lamp.png", lamp_rect)

	# 5b. Atmospheric Depth Veil between distant/midground scenery and the playable foreground
	# so background mushrooms/pillars recede softly while platforms, ramps, Mochlings & toys pop.
	if use_conservatory:
		var veil_night := clampf(1.0 - day_illumination, 0.0, 1.0)
		var v_top := Color(0.86, 0.90, 0.85, 0.32).lerp(Color(0.08, 0.16, 0.21, 0.34), veil_night)
		var v_bot := Color(0.79, 0.85, 0.80, 0.22).lerp(Color(0.06, 0.12, 0.17, 0.24), veil_night)
		var v_pts := PackedVector2Array([
			sim_to_screen(Vector2(0.0, 0.0)),
			sim_to_screen(Vector2(W, 0.0)),
			sim_to_screen(Vector2(W, H)),
			sim_to_screen(Vector2(0.0, H)),
		])
		draw_polygon(v_pts, PackedColorArray([v_top, v_top, v_bot, v_bot]))

	# 6. Masses (per surface)
	var ground_y_min := H
	for g in surfaces:
		if int(g.get("level", 0)) == 0 and not bool(g.get("is_ramp", false)):
			ground_y_min = minf(ground_y_min, float(g.get("y_start", H)))
	for surf in surfaces:
		var is_ramp: bool = bool(surf.get("is_ramp", false))
		var level: int = int(surf.get("level", 0))
		var zid: String = str(surf.get("zone_id", ""))
		var xs: float = float(surf.get("x_start", 0.0))
		var xe: float = float(surf.get("x_end", 0.0))
		var ys: float = float(surf.get("y_start", 0.0))
		var ye: float = float(surf.get("y_end", 0.0))
		var in_cons := use_conservatory and xs < cons_x_end
		var mat := _get_surface_material(zid)

		var gx0_moss := xs
		var gx1_moss := xe
		if level == 0 and (not is_ramp or minf(ys, ye) >= ground_y_min - 0.5):
			# a) level 0 ground (incl. short ground-level ramps): one continuous mass, carved to the side walls.
			var gx0 := 0.0 if xs <= 3.5 else xs
			var gx1 := W if xe >= W - 3.5 else xe
			gx0_moss = gx0
			gx1_moss = gx1
			if not in_cons:
				var top_band := PackedVector2Array([
					Vector2(gx0, ys),
					Vector2(gx1, ye),
					Vector2(gx1, ye + 0.45),
					Vector2(gx0, ys + 0.45),
				])
				_tex_poly(top_band, mat.tex, 1.5, Color.WHITE, mat.fallback)

			var earth_pts := PackedVector2Array([
				Vector2(gx0, ys + (0.04 if in_cons else 0.45)),
				Vector2(gx1, ye + (0.04 if in_cons else 0.45)),
				Vector2(gx1, H),
				Vector2(gx0, H),
			])
			if in_cons:
				var night_amt := clampf(1.0 - day_illumination, 0.0, 1.0)
				var soil_tint := Color(0.95, 0.92, 0.86).lerp(Color(0.42, 0.40, 0.42), night_amt * 0.65)
				_tex_poly(earth_pts, "conservatory/tex_mycelium_soil.png", 3.2, soil_tint, Color("#3B2E22"))
			else:
				_tex_poly(earth_pts, "tex_earth.png", 2.0, Color(0.8, 0.8, 0.8), Color("#3B2E22"))

		elif not is_ramp and level >= 1:
			# b) level >= 1 non-ramp
			var sx_start := 0.0 if xs <= 3.5 else xs
			var sx_end := W if xe >= W - 3.5 else xe
			gx0_moss = sx_start
			gx1_moss = sx_end
			var slab_bottom_y := ys + (0.48 if in_cons else 0.6)
			var slab_pts := PackedVector2Array([
				Vector2(sx_start, ys),
				Vector2(sx_end, ye),
				Vector2(sx_end, slab_bottom_y),
				Vector2(sx_start, slab_bottom_y),
			])
			if in_cons:
				_tex_poly(slab_pts, "conservatory/tex_mycelium_soil.png", 2.8, Color(0.96, 0.90, 0.78), Color("#4A3B2B"))
				draw_line(sim_to_screen(Vector2(sx_start, slab_bottom_y)), sim_to_screen(Vector2(sx_end, slab_bottom_y)), Color(0.14, 0.09, 0.05, 0.58), 2.2, true)
				ConservatoryArt.draw_shelf_fungi(self, sx_start, sx_end, slab_bottom_y)
			else:
				_tex_poly(slab_pts, mat.tex, 1.5, Color.WHITE, mat.fallback)
				# Under slab: hanging-roots
				var roots_rect := Rect2(sx_start, slab_bottom_y - 0.05, sx_end - sx_start, 0.6)
				_sprite("prop_roots.png", roots_rect)

			# Support pillar if zone_id != "bridge" and slab does not touch side wall
			if zid != "bridge":
				if sx_start > 0.0:
					var target_y_left := H
					for other in surfaces:
						if not other.get("is_ramp", false):
							var oxs: float = float(other.get("x_start", 0.0))
							var oxe: float = float(other.get("x_end", 0.0))
							var oys: float = float(other.get("y_start", 0.0))
							if oxs <= sx_start and sx_start <= oxe and oys > slab_bottom_y:
								target_y_left = minf(target_y_left, oys)
					var px_l := _clear_pillar_x(surfaces, sx_start + 0.275, 1.0, slab_bottom_y, target_y_left, sx_end)
					if target_y_left > slab_bottom_y and not is_nan(px_l):
						var pil_rect_l := Rect2(px_l - (0.38 if in_cons else 0.275), slab_bottom_y, 0.76 if in_cons else 0.55, target_y_left - slab_bottom_y)
						if not (in_cons and ConservatoryArt.draw_pillar(self, pil_rect_l)):
							_sprite("prop_pillar.png", pil_rect_l)

				if sx_end < W:
					var target_y_right := H
					for other in surfaces:
						if not other.get("is_ramp", false):
							var oxs: float = float(other.get("x_start", 0.0))
							var oxe: float = float(other.get("x_end", 0.0))
							var oys: float = float(other.get("y_start", 0.0))
							if oxs <= sx_end and sx_end <= oxe and oys > slab_bottom_y:
								target_y_right = minf(target_y_right, oys)
					var px_r := _clear_pillar_x(surfaces, sx_end - 0.275, -1.0, slab_bottom_y, target_y_right, sx_start)
					if target_y_right > slab_bottom_y and not is_nan(px_r):
						var pil_rect_r := Rect2(px_r - (0.38 if in_cons else 0.275), slab_bottom_y, 0.76 if in_cons else 0.55, target_y_right - slab_bottom_y)
						if not (in_cons and ConservatoryArt.draw_pillar(self, pil_rect_r)):
							_sprite("prop_pillar.png", pil_rect_r)

			if not in_cons:
				draw_line(sim_to_screen(Vector2(sx_start, slab_bottom_y)), sim_to_screen(Vector2(sx_end, slab_bottom_y)), Color(0.0, 0.0, 0.0, 0.45), 2.0)

		elif is_ramp:
			# c) ramps between levels
			if in_cons:
				ConservatoryArt.draw_ramp_spine(self, xs, ys, xe, ye)
			else:
				var ramp_tex := "tex_root.png" if (zid == "bridge" or zid == "lookout") else "tex_earth.png"
				var ramp_fallback := Color("#4A3A28") if (zid == "bridge" or zid == "lookout") else Color("#3B2E22")
				var ramp_pts := PackedVector2Array([
					Vector2(xs, ys),
					Vector2(xe, ye),
					Vector2(xe, ye + 0.55),
					Vector2(xs, ys + 0.55),
				])
				_tex_poly(ramp_pts, ramp_tex, 1.5, Color.WHITE, ramp_fallback)
				_draw_ramp_landing_seam(surf)

		# d) moss strip on every surface (including ramps)
		if in_cons:
			ConservatoryArt.draw_moss_strip(self, gx0_moss, ys, gx1_moss, ye)
			if is_ramp:
				ConservatoryArt.draw_organic_joint(self, Vector2(xs, ys), 1.32, xs > 6.0, 0.96)
				ConservatoryArt.draw_organic_joint(self, Vector2(xe, ye), 1.38, xe < 8.0, 0.96)
			elif level >= 1:
				var end_x := gx1_moss
				if gx0_moss > 0.5:
					ConservatoryArt.draw_organic_joint(self, Vector2(gx0_moss + 0.35, ys), 1.35, false, 0.94)
				if end_x < W - 0.5:
					ConservatoryArt.draw_organic_joint(self, Vector2(end_x - 0.35, ye), 1.35, true, 0.94)
		else:
			var moss_pts := PackedVector2Array([
				sim_to_screen(Vector2(xs, ys - 0.22)),
				sim_to_screen(Vector2(xe, ye - 0.22)),
				sim_to_screen(Vector2(xe, ye + 0.06)),
				sim_to_screen(Vector2(xs, ys + 0.06)),
			])
			var moss_uvs := PackedVector2Array([
				Vector2(xs * 0.5, 0),
				Vector2(xe * 0.5, 0),
				Vector2(xe * 0.5, 1),
				Vector2(xs * 0.5, 1),
			])
			var tex_moss := _art("strip_moss.png")
			if tex_moss != null:
				draw_colored_polygon(moss_pts, Color(0.9, 0.95, 0.9), moss_uvs, tex_moss)

	# 6b. Foreground biome dressing (golden beach pebbles, animated tidepool
	# water) and the solid west/east bookend walls, above the ground masses so
	# the habitat ends read as cozy physical boundaries.
	if _is_biome_dressed_world():
		_draw_biome_foreground(W, H)

	# 7. Front props on surfaces
	if use_conservatory:
		_moon_pavilion_rect = ConservatoryArt.draw_moon_pavilion(self, get_night_factor(), _daughter_installed, _daughter_mood)
	else:
		_moon_pavilion_rect = Rect2()
	if not (use_conservatory and nest_center.x < cons_x_end and ConservatoryArt.draw_nest(self, nest_center, nest_radius)):
		var nest_w := 2.0 * nest_radius * 0.85
		var nest_h := 0.75
		var nest_rect := Rect2(nest_center.x - nest_w * 0.5, nest_center.y + 0.08 - nest_h, nest_w, nest_h)
		_draw_ground_contact_shadow(Rect2(nest_center.x - nest_w * 0.54, nest_center.y - 0.10, nest_w * 1.08, 0.28))
		if _art("prop_nest.png") != null:
			_sprite("prop_nest.png", nest_rect)
		else:
			_draw_nest_hollow(nest_center, nest_radius)

	for surf in surfaces:
		if bool(surf.get("is_ramp", false)):
			continue
		var zid: String = str(surf.get("zone_id", ""))
		var xs: float = float(surf.get("x_start", 0.0))
		var xe: float = float(surf.get("x_end", 0.0))
		var ys: float = float(surf.get("y_start", 0.0))
		if zid == "nursery" and not (use_conservatory and xs < cons_x_end):
			var pots_cx := xs + 0.25 * (xe - xs)
			var pots_rect := Rect2(pots_cx - 1.2, ys - 0.8, 2.4, 0.8)
			_draw_ground_contact_shadow(Rect2(pots_cx - 1.35, ys - 0.16, 2.7, 0.3))
			_sprite("prop_pots.png", pots_rect)
		elif zid == "main_floor":
			var puddle_cx := xs + 0.62 * (xe - xs)
			var puddle_rect := Rect2(puddle_cx - 1.5, ys + 0.05 - 0.35, 3.0, 0.35)
			_sprite("prop_puddle.png", puddle_rect)

	# Entities
	if use_conservatory:
		var se_end: float = float(_biome_range(0)[1]) if _is_biome_dressed_world() else cons_x_end
		var se_shelf_y := H * 0.55
		for s in surfaces:
			if not bool(s.get("is_ramp", false)) and int(s.get("level", 0)) == 1 and float(s.get("x_start", 99.0)) < se_end:
				se_shelf_y = float(s.get("y_start", se_shelf_y))
				break
		ConservatoryArt.draw_seasonal_easter_egg(self, 0.0, se_end, se_shelf_y)
	for ent in entities_data:
		_draw_entity(ent)


# ---------------------------------------------------------------------------
# Multi-biome dressing (WS-C). Pure presentation: every biome wash, prop and
# bookend wall is painted from world-space sim coordinates only and never
# feeds anything back into the simulation. The 36 m layered greenhouse world
# (habitat_profile "layered_habitat", bounds < 50 m) skips all of it.
# ---------------------------------------------------------------------------

const BIOME_WASHES := [
	{"top": Color(0.62, 0.58, 0.44, 0.42), "bottom": Color(0.42, 0.40, 0.32, 0.30)}, # greenhouse: warm mossy stone
	{"top": Color(0.60, 0.78, 0.90, 0.50), "bottom": Color(0.84, 0.86, 0.62, 0.34)}, # meadow: sunlit sky
	{"top": Color(0.09, 0.22, 0.15, 0.62), "bottom": Color(0.05, 0.12, 0.09, 0.46)}, # forest: deep whispering canopy
	{"top": Color(0.70, 0.85, 0.88, 0.46), "bottom": Color(0.92, 0.83, 0.62, 0.30)}, # beach: sunlit cove sky
]
const BIOME_STRIP_SEG_W := 74.0
const BIOME_STRIP_PAD := 12.0
const BIOME_STRIP_BAR_H := 28.0
const BIOME_STRIP_TOP_Y := 34.0


func _biome_range(i: int) -> Array:
	if _biome_zone_ranges.size() == BIOME_STRIP_LABELS.size():
		return _biome_zone_ranges[i]
	return _default_biome_ranges()[i]


# Ground level (sim y of the level-0 surface top) under a world x position.
func _ground_y_at(x: float) -> float:
	var surfaces: Array = topology_data.get("surfaces", [])
	var best: float = world_bounds.y - 1.0
	for s in surfaces:
		if bool(s.get("is_ramp", false)) or int(s.get("level", 0)) != 0:
			continue
		var xs: float = float(s.get("x_start", 0.0))
		var xe: float = float(s.get("x_end", 0.0))
		if x >= xs and x <= xe:
			best = minf(best, float(s.get("y_start", world_bounds.y - 1.0)))
	return best


func _draw_sim_polygon(sim_pts: PackedVector2Array, cols: PackedColorArray) -> void:
	var screen_pts := PackedVector2Array()
	for p in sim_pts:
		screen_pts.append(sim_to_screen(p))
	draw_polygon(screen_pts, cols)


# One biome's sky wash across its full height, as a vertical gradient quad.
func _draw_biome_wash_band(x0: float, x1: float, wash: Dictionary) -> void:
	var H := world_bounds.y
	_draw_sim_polygon(
		PackedVector2Array([Vector2(x0, 0.0), Vector2(x1, 0.0), Vector2(x1, H), Vector2(x0, H)]),
		PackedColorArray([wash.top, wash.top, wash.bottom, wash.bottom])
	)


# ~3 m of smooth cross-fade where two biome washes meet.
func _draw_biome_transition(xb: float, wa: Dictionary, wb: Dictionary) -> void:
	var H := world_bounds.y
	var span := 3.0
	var steps := 12
	for s in range(steps):
		var t0 := float(s) / float(steps)
		var t1 := float(s + 1) / float(steps)
		var xa := xb - span * 0.5 + span * t0
		var xc := xb - span * 0.5 + span * t1
		var tm := (t0 + t1) * 0.5
		var top: Color = wa.top.lerp(wb.top, tm)
		var bot: Color = wa.bottom.lerp(wb.bottom, tm)
		_draw_sim_polygon(
			PackedVector2Array([Vector2(xa, 0.0), Vector2(xc, 0.0), Vector2(xc, H), Vector2(xa, H)]),
			PackedColorArray([top, top, bot, bot])
		)


# Warm mossy stone greenhouse arches along the west biome's back wall.
func _draw_greenhouse_arches(x0: float, x1: float) -> void:
	var stone := Color("#6E6A5C")
	var r := 1.7
	for ax in [x0 + 3.0, x0 + 7.5, x0 + 12.0]:
		if ax + r > x1 - 0.2:
			continue
		var ground := _ground_y_at(ax)
		var spring := maxf(2.2, ground - 2.8)
		var c := Vector2(ax, spring - r)
		# Jamb stones down to the ground so the arc reads as an opening.
		for jx in [ax - r, ax + r]:
			var jamb := Rect2(jx - 0.25, spring, 0.5, ground - spring)
			var jamb_pts := PackedVector2Array([
				jamb.position,
				Vector2(jamb.end.x, jamb.position.y),
				jamb.end,
				Vector2(jamb.position.x, jamb.end.y),
			])
			_tex_poly(jamb_pts, "tex_stone_wall.png", 1.6, Color(0.72, 0.70, 0.62), stone)
		draw_arc(sim_to_screen(c), r * meter_to_pixels, PI, TAU, 28, stone, 0.42 * meter_to_pixels, true)
		draw_arc(sim_to_screen(c), (r - 0.28) * meter_to_pixels, PI, TAU, 24, Color(0.35, 0.48, 0.30, 0.55), 0.14 * meter_to_pixels, true)
		if _art("strip_moss.png") != null:
			_sprite("strip_moss.png", Rect2(ax - r, c.y - 0.22, 2.0 * r, 0.3), Color(0.85, 0.94, 0.82, 0.85))
		else:
			draw_rect(Rect2(sim_to_screen(Vector2(ax - r, c.y - 0.22)), Vector2(2.0 * r, 0.3) * meter_to_pixels), Color(0.35, 0.48, 0.30, 0.7), true)


# Soft rolling hill silhouettes plus slanted golden sunbeams for the meadow.
func _draw_meadow_hills(x0: float, x1: float) -> void:
	var H := world_bounds.y
	for layer in range(2):
		var col := Color(0.30 + 0.08 * layer, 0.45 + 0.09 * layer, 0.26 + 0.05 * layer, 0.55 - 0.16 * layer)
		var amp := 1.6 - 0.5 * layer
		var base := _ground_y_at((x0 + x1) * 0.5) - 1.2 - 1.9 * layer
		var pts := PackedVector2Array()
		var segs := 24
		for i in range(segs + 1):
			var xx := x0 + (x1 - x0) * float(i) / float(segs)
			var yy := base - sin((xx - x0) * 0.9 + layer * 1.7) * amp - cos((xx - x0) * 0.5 + layer) * amp * 0.4
			pts.append(Vector2(xx, yy))
		pts.append(Vector2(x1, H))
		pts.append(Vector2(x0, H))
		var cols := PackedColorArray()
		for _i in range(pts.size()):
			cols.append(col)
		_draw_sim_polygon(pts, cols)
	# Golden sunbeams slanting from the sky toward the ground, gently pulsing.
	for k in range(3):
		var bx := x0 + 2.6 + 4.2 * float(k)
		if bx > x1 - 1.5:
			continue
		var ground := _ground_y_at(bx + 1.0)
		var alpha := 0.09 + 0.03 * (0.5 + 0.5 * sin(_anim_time * 0.7 + float(k)))
		var beam := Color(1.0, 0.92, 0.60, alpha)
		_draw_sim_polygon(
			PackedVector2Array([Vector2(bx, 0.0), Vector2(bx + 1.2, 0.0), Vector2(bx + 3.4, ground), Vector2(bx + 2.2, ground)]),
			PackedColorArray([beam, beam, beam, beam])
		)


# Tall mossy tree trunks and a dappled emerald canopy for the forest biome.
func _draw_forest(x0: float, x1: float) -> void:
	var trunk_fallback := Color("#3A2E22")
	var trunk_xs := [x0 + 1.6, x0 + 4.4, x0 + 7.2, x0 + 10.0, x0 + 12.8]
	for tx in trunk_xs:
		if tx > x1 - 0.8:
			continue
		var ground := _ground_y_at(tx)
		var w := 0.55
		var trunk_pts := PackedVector2Array([
			Vector2(tx - w * 0.5, 0.0),
			Vector2(tx + w * 0.5, 0.0),
			Vector2(tx + w * 0.5, ground),
			Vector2(tx - w * 0.5, ground),
		])
		_tex_poly(trunk_pts, "tex_root.png", 3.0, Color(0.55, 0.52, 0.48), trunk_fallback)
		# Mossy trunk foot
		if _art("strip_moss.png") != null:
			_sprite("strip_moss.png", Rect2(tx - w * 0.5 - 0.1, ground - 0.25, w + 0.2, 0.3), Color(0.75, 0.88, 0.75, 0.8))
	# Emerald canopy blobs near the top, with lighter dapple highlights.
	var canopy_cols := [
		Color(0.13, 0.35, 0.20, 0.68), Color(0.16, 0.42, 0.24, 0.55), Color(0.10, 0.30, 0.18, 0.6),
	]
	var canopy := [x0 + 1.6, x0 + 4.4, x0 + 7.2, x0 + 10.0, x0 + 12.8, x0 + 2.8, x0 + 8.4, x0 + 11.4]
	for k in range(canopy.size()):
		var cx: float = canopy[k]
		if cx > x1 + 0.5:
			continue
		var cy := 0.9 + 0.35 * float(k % 3)
		var rad := 1.7 + 0.35 * float((k + 1) % 3)
		var c := sim_to_screen(Vector2(cx, cy))
		draw_circle(c, rad * meter_to_pixels, canopy_cols[k % canopy_cols.size()])
		draw_circle(c + Vector2(-rad * 0.2, -rad * 0.25) * meter_to_pixels, rad * 0.45 * meter_to_pixels,
			Color(0.30, 0.55, 0.34, 0.30))


# Everything the four-biome world paints on the back wall, behind the topology
# masses: sky washes with smooth transitions plus each biome's silhouettes.
func _draw_biome_backdrops(W: float, H: float) -> void:
	if ConservatoryArt.has_assets():
		return
	var use_cons := ConservatoryArt.has_assets()
	var start_i := 1 if use_cons else 0
	for i in range(start_i, BIOME_WASHES.size()):
		var r := _biome_range(i)
		_draw_biome_wash_band(r[0], r[1], BIOME_WASHES[i])
	for i in range(BIOME_WASHES.size() - 1):
		var ra := _biome_range(i)
		var rb := _biome_range(i + 1)
		_draw_biome_transition((ra[1] + rb[0]) * 0.5, BIOME_WASHES[i], BIOME_WASHES[i + 1])
	if not use_cons:
		var g := _biome_range(0)
		_draw_greenhouse_arches(g[0], g[1])
	var m := _biome_range(1)
	_draw_meadow_hills(m[0], m[1])
	var f := _biome_range(2)
	_draw_forest(f[0], f[1])


# Golden pebbles along the beach ground line.
func _draw_beach_pebbles(x0: float, x1: float) -> void:
	if ConservatoryArt.has_assets():
		return
	var tones := [Color("#D9BC84"), Color("#C7A56C"), Color("#E4CDA0")]
	var k := 0
	var xx := x0 + 0.7
	while xx < x1 - 1.8:
		var ground := _ground_y_at(xx)
		var rad := 0.10 + 0.06 * float(k % 3)
		var p := sim_to_screen(Vector2(xx, ground - 0.05))
		_draw_ellipse(p + Vector2(0.0, rad * meter_to_pixels * 0.3), rad * meter_to_pixels * 1.3, 2.5, Color(0.0, 0.0, 0.0, 0.25))
		draw_circle(p, rad * meter_to_pixels, tones[k % tones.size()])
		xx += 0.8 + 0.35 * float((k * 7) % 5)
		k += 1


# Gentle animated shimmering tidepool water along the beach's lower edge.
func _draw_tidepool(x0: float, x1: float, H: float) -> void:
	var y0 := H - 1.15
	if ConservatoryArt.has_assets():
		# Soft organic undulating silica tidepool melting smoothly into soil/moss above
		var night_amt := clampf(1.0 - day_illumination, 0.0, 1.0)
		var segs := 36
		var top_fade := PackedVector2Array()
		var top_cols := PackedColorArray()
		for i in range(segs + 1):
			var t := float(i) / float(segs)
			var xx := x0 + (x1 - x0) * t
			var wave := 0.06 * sin(_anim_time * 1.1 + xx * 1.7) + 0.03 * cos(_anim_time * 0.7 + xx * 3.1)
			var edge_a := clampf(minf(t * 7.0, (1.0 - t) * 14.0), 0.0, 1.0)
			top_fade.append(Vector2(xx, y0 - 0.25 + wave))
			top_cols.append(Color(0.32, 0.58, 0.62, 0.0))
			var _ea := edge_a
		# Soft mist-to-water body band
		for i in range(segs):
			var t0 := float(i) / float(segs)
			var t1 := float(i + 1) / float(segs)
			var xx0 := x0 + (x1 - x0) * t0
			var xx1 := x0 + (x1 - x0) * t1
			var w0 := 0.05 * sin(_anim_time * 1.1 + xx0 * 1.7)
			var w1 := 0.05 * sin(_anim_time * 1.1 + xx1 * 1.7)
			var ea0 := clampf(t0 * 6.0, 0.0, 1.0)
			var ea1 := clampf(t1 * 6.0, 0.0, 1.0)
			var c_top0 := Color(0.34, 0.62, 0.66, 0.0)
			var c_top1 := Color(0.34, 0.62, 0.66, 0.0)
			var c_mid0 := Color(0.28, 0.54, 0.60, (0.34 + 0.08 * night_amt) * ea0)
			var c_mid1 := Color(0.28, 0.54, 0.60, (0.34 + 0.08 * night_amt) * ea1)
			var c_bot0 := Color(0.11, 0.30, 0.38, (0.64 + 0.14 * night_amt) * ea0)
			var c_bot1 := Color(0.11, 0.30, 0.38, (0.64 + 0.14 * night_amt) * ea1)
			# Upper feather from earth into tidepool surface
			_draw_sim_polygon(
				PackedVector2Array([Vector2(xx0, y0 - 0.18 + w0), Vector2(xx1, y0 - 0.18 + w1), Vector2(xx1, y0 + 0.28 + w1), Vector2(xx0, y0 + 0.28 + w0)]),
				PackedColorArray([c_top0, c_top1, c_mid1, c_mid0])
			)
			# Deeper serene pool gradient
			_draw_sim_polygon(
				PackedVector2Array([Vector2(xx0, y0 + 0.28 + w0), Vector2(xx1, y0 + 0.28 + w1), Vector2(xx1, H), Vector2(xx0, H)]),
				PackedColorArray([c_mid0, c_mid1, c_bot1, c_bot0])
			)
		# Gentle pale shimmer ripples inside the pool (no hard straight line!)
		for k in range(3):
			var yy := y0 + 0.32 + 0.26 * float(k)
			var pts := PackedVector2Array()
			for i in range(segs + 1):
				var t := float(i) / float(segs)
				var xx := x0 + (x1 - x0) * t
				var wob := 0.04 * sin(_anim_time * (0.95 + 0.2 * k) + xx * (1.7 + 0.35 * k) + float(k))
				pts.append(sim_to_screen(Vector2(xx, yy + wob)))
			var r_col := Color(0.68, 0.90, 0.88, 0.18 + 0.08 * night_amt)
			draw_polyline(pts, r_col, 1.4)
		return
	var water_top := Color(0.36, 0.62, 0.66, 0.35)
	var water_bot := Color(0.14, 0.38, 0.46, 0.72)
	_draw_sim_polygon(
		PackedVector2Array([Vector2(x0, y0), Vector2(x1, y0), Vector2(x1, H), Vector2(x0, H)]),
		PackedColorArray([water_top, water_top, water_bot, water_bot])
	)
	# Foam line along the water's top edge.
	var foam := PackedVector2Array()
	var segs := 28
	for i in range(segs + 1):
		var xx := x0 + (x1 - x0) * float(i) / float(segs)
		var yy := y0 + 0.03 * sin(_anim_time * 1.4 + xx * 2.2)
		foam.append(sim_to_screen(Vector2(xx, yy)))
	draw_polyline(foam, Color(0.88, 0.95, 0.92, 0.5), 1.5)
	# Slow shimmer bands inside the water.
	for k in range(3):
		var yy := y0 + 0.28 + 0.28 * float(k)
		var pts := PackedVector2Array()
		for i in range(segs + 1):
			var xx := x0 + (x1 - x0) * float(i) / float(segs)
			var wob := 0.05 * sin(_anim_time * (1.1 + 0.25 * k) + xx * (1.8 + 0.4 * k) + float(k))
			pts.append(sim_to_screen(Vector2(xx, yy + wob)))
		draw_polyline(pts, Color(0.75, 0.92, 0.90, 0.22 + 0.06 * float(k)), 1.2)


# Solid mossy greenhouse masonry bookend wall on the west edge (x = 0 .. 1.2 m).
func _draw_west_bookend_wall(H: float) -> void:
	if ConservatoryArt.has_assets():
		ConservatoryArt.draw_west_bookend(self, H)
		return
	var x1 := 1.2
	var pts := PackedVector2Array([
		Vector2(0.0, 0.0), Vector2(x1, 0.0), Vector2(x1, H), Vector2(0.0, H),
	])
	_tex_poly(pts, "tex_stone_wall.png", 2.2, Color(0.66, 0.63, 0.52), Color("#5A5348"))
	draw_line(sim_to_screen(Vector2(x1, 0.0)), sim_to_screen(Vector2(x1, H)), Color(0.05, 0.05, 0.04, 0.55), 3.0)
	if _art("strip_moss.png") != null:
		_sprite("strip_moss.png", Rect2(0.0, -0.05, x1 + 0.12, 0.3), Color(0.85, 0.94, 0.82, 0.9))
	else:
		draw_rect(Rect2(sim_to_screen(Vector2(0.0, -0.05)), Vector2(x1 + 0.12, 0.3) * meter_to_pixels), Color(0.35, 0.48, 0.30, 0.75), true)
	# Mossy tufts down the inner edge.
	for hy in [H * 0.25, H * 0.55]:
		draw_circle(sim_to_screen(Vector2(x1 - 0.15, hy)), 0.22 * meter_to_pixels, Color(0.30, 0.44, 0.26, 0.8))


# Solid warm coastal cliff / stone abutment bookend wall on the east edge.
func _draw_east_bookend_wall(W: float, H: float) -> void:
	if ConservatoryArt.has_assets():
		ConservatoryArt.draw_east_bookend(self, W, H)
		return
	var x0 := W - 1.5
	var pts := PackedVector2Array([
		Vector2(x0, 0.0), Vector2(W, 0.0), Vector2(W, H), Vector2(x0, H),
	])
	_tex_poly(pts, "tex_stone_wall.png", 2.2, Color(0.74, 0.64, 0.48), Color("#6B5A42"))
	draw_line(sim_to_screen(Vector2(x0, 0.0)), sim_to_screen(Vector2(x0, H)), Color(0.06, 0.05, 0.04, 0.55), 3.0)
	# Sunlit top rim and a warm sandy base band so it reads as a cove abutment.
	draw_line(sim_to_screen(Vector2(x0 + 0.06, 0.05)), sim_to_screen(Vector2(W - 0.06, 0.05)), Color(0.92, 0.82, 0.60, 0.4), 2.0)
	var band := PackedVector2Array([
		Vector2(x0, H - 0.7), Vector2(W, H - 0.7), Vector2(W, H), Vector2(x0, H),
	])
	_tex_poly(band, "tex_stone_floor.png", 1.6, Color(0.88, 0.78, 0.58), Color("#B49A6C"))


func _draw_biome_foreground(W: float, H: float) -> void:
	var b := _biome_range(3)
	_draw_beach_pebbles(b[0], b[1])
	_draw_tidepool(b[0], W, H)
	_draw_west_bookend_wall(H)
	_draw_east_bookend_wall(W, H)


# ---------------------------------------------------------------------------
# Biome quick-jump strip (WS-C): a small translucent pill bar docked top-center
# for multi_biome worlds. Clicking a segment pans the manual camera to center
# that biome; Z returns to follow mode as usual.
# ---------------------------------------------------------------------------

func _compute_biome_strip_rect() -> Rect2:
	if not is_biome_strip_active():
		return Rect2()
	var vp := get_viewport_rect().size
	if vp.x < 400.0 or vp.y < 240.0:
		return Rect2()
	var total_w := BIOME_STRIP_PAD * 2.0 + BIOME_STRIP_SEG_W * float(BIOME_STRIP_LABELS.size())
	return Rect2(vp.x * 0.5 - total_w * 0.5, BIOME_STRIP_TOP_Y, total_w, BIOME_STRIP_BAR_H)


func _biome_strip_index_at(mouse_pos: Vector2) -> int:
	var bar := _compute_biome_strip_rect()
	if not bar.has_area() or not bar.has_point(mouse_pos):
		return -1
	var rel := mouse_pos.x - bar.position.x - BIOME_STRIP_PAD
	return clampi(int(floor(rel / BIOME_STRIP_SEG_W)), 0, BIOME_STRIP_LABELS.size() - 1)


func _active_biome_index() -> int:
	var vp := get_viewport_rect().size
	var center_x := screen_to_sim(Vector2(vp.x * 0.5, 0.0)).x
	for i in range(BIOME_STRIP_LABELS.size()):
		var r := _biome_range(i)
		if center_x >= float(r[0]) and center_x <= float(r[1]):
			return i
	return -1


# Pan the manual camera so the given biome's x midpoint is centered on screen.
func jump_to_biome_index(i: int) -> void:
	if not is_biome_strip_active():
		return
	if i < 0 or i >= BIOME_STRIP_LABELS.size():
		return
	var vp := get_viewport_rect().size
	if vp.x < 200.0 or vp.y < 200.0:
		return
	camera_mode = "manual"
	meter_to_pixels = 85.0
	terrarium_origin = Vector2(320.0, 28.0)
	var r := _biome_range(i)
	var mid_x := (float(r[0]) + float(r[1])) * 0.5
	target_camera_scroll_x = terrarium_origin.x + mid_x * meter_to_pixels - vp.x * 0.5
	var mid_y := world_bounds.y * 0.5
	target_camera_scroll_y = terrarium_origin.y + mid_y * meter_to_pixels - (28.0 + (vp.y - 28.0) * 0.5)
	_clamp_manual_scroll()
	queue_redraw()
	_update_debug_hud()


func _draw_biome_strip() -> void:
	if botanical_ui_active:
		_biome_strip_rect = Rect2()
		_biome_strip_hover_idx = -1
		return
	_biome_strip_rect = _compute_biome_strip_rect()
	if not _biome_strip_rect.has_area():
		_biome_strip_hover_idx = -1
		return
	var bar := _biome_strip_rect
	var pts := _get_rounded_rect_points(bar, 13.0)
	draw_colored_polygon(pts, Color(0.08, 0.11, 0.10, 0.72))
	draw_polyline(pts, Color(0.29, 0.34, 0.30, 0.9), 1.0)
	var font: Font = ThemeDB.fallback_font
	var active := _active_biome_index()
	for i in range(BIOME_STRIP_LABELS.size()):
		var seg := Rect2(
			bar.position.x + BIOME_STRIP_PAD + BIOME_STRIP_SEG_W * float(i),
			bar.position.y,
			BIOME_STRIP_SEG_W,
			BIOME_STRIP_BAR_H
		)
		var hovered := _biome_strip_hover_idx == i
		var is_active := active == i
		if hovered or is_active:
			var hi_pts := _get_rounded_rect_points(seg.grow(-2.0), 11.0)
			var hi_col := Color(0.16, 0.62, 0.56, 0.35) if is_active else Color(0.20, 0.24, 0.21, 0.75)
			draw_colored_polygon(hi_pts, hi_col)
		var label: String = BIOME_STRIP_LABELS[i]
		var fsz := 12
		var txt_size := font.get_string_size(label, HORIZONTAL_ALIGNMENT_LEFT, -1, fsz)
		var center := seg.get_center()
		var col := Color("#F4EFE2") if (hovered or is_active) else Color("#C9C4B6")
		draw_string(font, Vector2(center.x - txt_size.x * 0.5, center.y + txt_size.y * 0.35), label,
			HORIZONTAL_ALIGNMENT_LEFT, -1, fsz, col)


# Stone-and-moss frame around the greenhouse glass so the arch reads as a
# textured masonry opening in the back wall instead of a flat slab or dots. Presentation only.
func _draw_greenhouse_frame(glass_rect: Rect2) -> void:
	var frame_t := 0.22
	var outer := glass_rect.grow(frame_t)
	var stone_mod := Color(0.80, 0.78, 0.72)
	var stone_fallback := Color("#5A5348")
	var rim_col := Color(0.08, 0.08, 0.07, 0.55)

	# Textured stone lintel across the top and side jambs down to the shelf top.
	var lintel_pts := PackedVector2Array([
		Vector2(outer.position.x, outer.position.y),
		Vector2(outer.end.x, outer.position.y),
		Vector2(outer.end.x, glass_rect.position.y),
		Vector2(outer.position.x, glass_rect.position.y),
	])
	_tex_poly(lintel_pts, "tex_stone_wall.png", 1.8, stone_mod, stone_fallback)
	_draw_soft_rim(lintel_pts, lintel_pts[0] + Vector2(0.0, frame_t * 0.5), 0.10, rim_col)

	for jx in [outer.position.x, glass_rect.end.x]:
		var jamb_pts := PackedVector2Array([
			Vector2(jx, glass_rect.position.y),
			Vector2(jx + frame_t, glass_rect.position.y),
			Vector2(jx + frame_t, glass_rect.end.y),
			Vector2(jx, glass_rect.end.y),
		])
		_tex_poly(jamb_pts, "tex_stone_wall.png", 1.8, stone_mod.darkened(0.08), stone_fallback)

	# Painterly moss strip along the top edge of the lintel.
	_sprite("strip_moss.png", Rect2(outer.position.x, outer.position.y - 0.16, outer.size.x, 0.24),
		Color(0.88, 0.94, 0.86, 0.88))


# Soft seam where a ramp's high end meets its landing, so the junction reads as
# one continuous ground instead of two abutting slabs. Presentation only.
func _draw_ramp_landing_seam(surf: Dictionary) -> void:
	var xs: float = float(surf.get("x_start", 0.0))
	var xe: float = float(surf.get("x_end", 0.0))
	var ys: float = float(surf.get("y_start", 0.0))
	var ye: float = float(surf.get("y_end", 0.0))
	# The high end is whichever side is further up the screen.
	var high_x := xs if ys <= ye else xe
	var high_y := ys if ys <= ye else ye
	# Dark compression line at the joint, then a painterly moss tuft over the seam.
	draw_line(sim_to_screen(Vector2(high_x, high_y)), sim_to_screen(Vector2(high_x, high_y + 0.55)),
		Color(0.0, 0.0, 0.0, 0.35), 2.0)
	_sprite("strip_moss.png", Rect2(high_x - 0.42, high_y - 0.16, 0.84, 0.22),
		Color(0.85, 0.92, 0.84, 0.82))


# Contact shadow under a ground prop (e.g. the nursery pot shelf) so it does not
# float above the surface. Presentation only.
func _draw_ground_contact_shadow(rect_sim: Rect2) -> void:
	var c := sim_to_screen(Vector2(rect_sim.get_center().x, rect_sim.end.y))
	var rx := rect_sim.size.x * 0.5 * meter_to_pixels
	var ry := rect_sim.size.y * 0.5 * meter_to_pixels
	_draw_ellipse(c, rx, ry, Color(0.0, 0.0, 0.0, 0.35))
	_draw_ellipse(c + Vector2(0.0, -1.0), rx * 0.8, ry * 0.6, Color(0.0, 0.0, 0.0, 0.22))


func _draw_nest_hollow(center_sim: Vector2, radius_m: float) -> void:
	var p := _sim_to_screen(center_sim)
	var m := meter_to_pixels
	var half_w := radius_m * m * 0.75
	var h := 0.38 * m

	# Filled polygon bowl
	var bowl_pts := PackedVector2Array()
	var segs := 20
	for i in range(segs + 1):
		var t := float(i) * PI / float(segs)
		bowl_pts.append(Vector2(p.x + cos(t) * half_w, p.y - h * 0.35 + sin(t) * h))
	draw_colored_polygon(bowl_pts, Color("#6E5A3C"))

	# Inner darker band
	var inner_half_w := half_w * 0.82
	var inner_h := h * 0.55
	var inner_pts := PackedVector2Array()
	for i in range(segs + 1):
		var t := float(i) * PI / float(segs)
		inner_pts.append(Vector2(p.x + cos(t) * inner_half_w, p.y - inner_h * 0.35 + sin(t) * inner_h))
	draw_colored_polygon(inner_pts, Color("#4E4029"))

	# 7 straw strokes
	for i in range(7):
		var x0 := p.x - half_w * 0.8 + float(i) * (half_w * 1.6 / 6.0)
		draw_line(Vector2(x0, p.y - h * 0.30), Vector2(x0 + half_w * 0.18, p.y - h * 0.05), Color("#8A744E"), 1.5)


func _draw_shelf_overlay(canvas: CanvasItem) -> void:
	_draw_shelf(canvas)
	if is_dragging_shelf_item and dragged_shelf_idx >= 0 and dragged_shelf_idx < SHELF_ITEMS.size():
		var dragged_item: Dictionary = SHELF_ITEMS[dragged_shelf_idx]
		_draw_shelf_item_shape(shelf_drag_mouse_pos, dragged_item["shape"], dragged_item["color"], 22.0, canvas, str(dragged_item.get("kind", "")))


func _draw_shelf(canvas: CanvasItem = self) -> void:
	var frame_rect := Rect2(shelf_origin, shelf_size)
	if botanical_ui_active:
		var tok := _BotanicalTheme.tokens(get_night_factor())
		var tray_sb := _BotanicalTheme.make_card_box(get_night_factor(), 16, 0, 0)
		canvas.draw_style_box(tray_sb, frame_rect)
		for i in range(SHELF_ITEMS.size()):
			var item: Dictionary = SHELF_ITEMS[i]
			var slot_rect := get_shelf_slot_rect(i)
			var is_hovered := (hovered_shelf_idx == i and not is_dragging_shelf_item and not is_dragging)
			var slot_sb := _BotanicalTheme.make_pill_box(get_night_factor(), is_hovered, 22, 0, 0)
			canvas.draw_style_box(slot_sb, slot_rect)
			var icon_pos := slot_rect.get_center()
			_draw_shelf_item_shape(icon_pos, item["shape"], item["color"], 14.5, canvas, str(item.get("kind", "")))
		if hovered_shelf_idx >= 0 and hovered_shelf_idx < SHELF_ITEMS.size() and not is_dragging_shelf_item and not is_dragging:
			var hitem: Dictionary = SHELF_ITEMS[hovered_shelf_idx]
			var hrect := get_shelf_slot_rect(hovered_shelf_idx)
			var hfont: Font = ThemeDB.fallback_font
			var htitle: String = hitem["title"]
			var htsize := hfont.get_string_size(htitle, HORIZONTAL_ALIGNMENT_LEFT, -1, 11)
			var hpad := Vector2(10.0, 5.0)
			var htip_size := htsize + hpad * 2.0
			var htip_pos := Vector2(
				clampf(hrect.get_center().x - htip_size.x * 0.5, 12.0, maxf(12.0, get_viewport_rect().size.x - htip_size.x - 12.0)),
				hrect.position.y - htip_size.y - 8.0
			)
			var tip_sb := _BotanicalTheme.make_card_box(get_night_factor(), 10, 0, 0)
			canvas.draw_style_box(tip_sb, Rect2(htip_pos, htip_size))
			canvas.draw_string(hfont, htip_pos + Vector2(hpad.x, hpad.y + htsize.y * 0.8), htitle, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, tok["text_primary"])
		return
	# Soft drop shadow behind the right-hand terrarium supply tray
	var shadow_rect := Rect2(frame_rect.position + Vector2(2.0, 3.0), frame_rect.size).grow(2.0)
	canvas.draw_rect(shadow_rect, Color(0.0, 0.0, 0.0, 0.28), true)
	var shelf_tex := _art("ui/shelf_frame.svg")
	if shelf_tex != null:
		canvas.draw_texture_rect(shelf_tex, frame_rect, false)
	else:
		canvas.draw_rect(frame_rect, COLOR_BORDER_WOOD, true)
		canvas.draw_rect(frame_rect, Color(0, 0, 0, 0.4), false, 1.5)
		var inner_rect := Rect2(shelf_origin + Vector2(2, 2), shelf_size - Vector2(4, 4))
		canvas.draw_rect(inner_rect, Color("#1E2320"), true)

	var slot_tex := _art("ui/slot_frame.svg")
	var slot_hover_tex := _art("ui/slot_frame_hover.svg")

	for i in range(SHELF_ITEMS.size()):
		var item: Dictionary = SHELF_ITEMS[i]
		var slot_rect := get_shelf_slot_rect(i)

		var is_hovered := (hovered_shelf_idx == i and not is_dragging_shelf_item and not is_dragging)
		var use_tex: Texture2D = slot_hover_tex if is_hovered else slot_tex
		if use_tex != null:
			canvas.draw_texture_rect(use_tex, slot_rect, false)
		else:
			var bg_col := Color("#353F36") if is_hovered else Color("#262D27")
			var border_col := Color("#EE9B00") if is_hovered else Color("#414E43")
			canvas.draw_rect(slot_rect, bg_col, true)
			canvas.draw_rect(slot_rect, border_col, false, 2.0 if is_hovered else 1.0)

		var icon_pos := slot_rect.get_center()
		_draw_shelf_item_shape(icon_pos, item["shape"], item["color"], 15.0, canvas, str(item.get("kind", "")))
		# Subtle caretaker-tray category pip (UI only, never in-world): distinguishes
		# items that intentionally share observable (shape, color), e.g. Tart Yellow Pod vs Wood Block.
		var item_kind: String = str(item.get("kind", ""))
		var pip_pos := slot_rect.position + Vector2(slot_rect.size.x - 9.0, slot_rect.size.y - 9.0)
		if item_kind == "food":
			# Tiny botanical leaf pip
			var leaf_pts := PackedVector2Array([
				pip_pos + Vector2(-4.0, 2.0),
				pip_pos + Vector2(0.0, -3.5),
				pip_pos + Vector2(4.0, 0.5),
				pip_pos + Vector2(-0.5, 3.5),
			])
			canvas.draw_colored_polygon(leaf_pts, Color("#7FB069"))
		elif item_kind == "toy":
			canvas.draw_arc(pip_pos, 3.2, 0.0, TAU, 16, Color("#E9C46A"), 1.5, true)
		elif item_kind == "obstacle":
			canvas.draw_rect(Rect2(pip_pos - Vector2(3.5, 2.0), Vector2(7.0, 4.5)), Color("#9AA5A0"), true)
			canvas.draw_line(pip_pos + Vector2(-5.0, 3.0), pip_pos + Vector2(5.0, 3.0), Color("#6E7873"), 1.4)

	if hovered_shelf_idx >= 0 and hovered_shelf_idx < SHELF_ITEMS.size() and not is_dragging_shelf_item and not is_dragging:
		var item: Dictionary = SHELF_ITEMS[hovered_shelf_idx]
		var slot_rect := get_shelf_slot_rect(hovered_shelf_idx)
		var font: Font = ThemeDB.fallback_font
		var title_str: String = item["title"]
		var font_size := 11
		var text_size := font.get_string_size(title_str, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size)
		var pad := Vector2(8.0, 5.0)
		var tip_size := text_size + pad * 2.0
		var tip_pos := Vector2(slot_rect.position.x - tip_size.x - 8.0, slot_rect.get_center().y - tip_size.y * 0.5)
		var tip_rect := Rect2(tip_pos, tip_size)
		canvas.draw_rect(tip_rect, Color(0.11, 0.14, 0.12, 0.92), true)
		canvas.draw_rect(tip_rect, Color("#6C7D60"), false, 1.2)
		canvas.draw_string(font, tip_pos + Vector2(pad.x, pad.y + text_size.y * 0.8), title_str, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, Color("#EBE4D4"))


func _draw_shelf_item_shape(pos: Vector2, shape: String, color_name: String, size: float, canvas: CanvasItem = self, kind: String = "") -> void:
	if shape == "arch":
		BrambleArt.arch(canvas, pos + Vector2.DOWN * size * 0.8, size, {}, [], 0.0)
		return
	var item_tex := ConservatoryArt.get_item_texture(shape, color_name, kind)
	if item_tex != null:
		var aspect := float(item_tex.get_width()) / maxf(1.0, float(item_tex.get_height()))
		var max_dim := size * 1.78
		var spr_h := max_dim
		var spr_w := spr_h * aspect
		if spr_w > max_dim:
			spr_w = max_dim
			spr_h = spr_w / maxf(0.1, aspect)
		canvas.draw_texture_rect(item_tex, Rect2(pos.x - spr_w * 0.5, pos.y - spr_h * 0.5, spr_w, spr_h), false)
		return
	var col_idx := 0
	if color_name == "blue":
		col_idx = 1
	elif color_name == "green":
		col_idx = 2
	elif color_name == "yellow":
		col_idx = 3

	var tex := _art("obj_" + shape + ".png")
	if tex != null:
		var tex_w := float(tex.get_width())
		var tex_h := float(tex.get_height())
		var col_w := tex_w * 0.25
		var aspect := col_w / maxf(1.0, tex_h)
		var spr_h := size * 2.0
		var spr_w := spr_h * aspect
		var spr_rect := Rect2(pos.x - spr_w * 0.5, pos.y - spr_h * 0.5, spr_w, spr_h)
		canvas.draw_circle(pos + Vector2(0, size * 0.4), size * 0.7, Color(0, 0, 0, 0.3))
		var src_rect := Rect2(float(col_idx) * col_w, 0.0, col_w, tex_h)
		canvas.draw_texture_rect_region(tex, spr_rect, src_rect)
		return

	var col := COLOR_ENT_RED
	if color_name == "blue":
		col = COLOR_ENT_BLUE
	elif color_name == "green":
		col = COLOR_ENT_GREEN
	elif color_name == "yellow":
		col = COLOR_ENT_YELLOW

	canvas.draw_circle(pos + Vector2(0, size * 0.4), size * 0.7, Color(0, 0, 0, 0.3))

	if shape == "circle":
		canvas.draw_circle(pos, size * 0.75, col)
	elif shape == "square":
		canvas.draw_rect(Rect2(pos - Vector2(size * 0.65, size * 0.65), Vector2(size * 1.3, size * 1.3)), col, true)
	elif shape == "triangle":
		var pts := PackedVector2Array([
			pos + Vector2(0, -size * 0.8),
			pos + Vector2(-size * 0.7, size * 0.65),
			pos + Vector2(size * 0.7, size * 0.65),
		])
		canvas.draw_colored_polygon(pts, col)
	elif shape == "star":
		canvas.draw_circle(pos, size * 0.65, col)


func _rebuild_entity_render_records() -> void:
	_plant_render_records.clear()
	_entity_draw_records.clear()
	for ent in entities_data:
		_draw_entity(ent, false)


func _draw_entity(ent: Dictionary, emit_canvas_ops: bool = true) -> void:
	var eid: String = str(ent.get("id", ""))
	if eid == "nest":
		return

	if _has_garden and ent.get("plant", null) is Dictionary:
		_draw_garden_plant(ent, emit_canvas_ops)
		return

	var sim_pos := _get_ent_pos(ent)
	var screen_pos := _sim_to_screen(sim_pos)
	var shape: String = str(ent.get("shape", "circle"))
	var color_name: String = str(ent.get("color", "red"))
	var ent_size: float = float(ent.get("size", 0.5))
	# Drifting firefly / lantern-spore: soft warm glow halo + tiny wings, no ground shadow
	# and never falls through to the legacy clunky obj_star.png sprite.
	var is_firefly := eid.begins_with("firefly_mote_") or eid.begins_with("tide_mote_") or eid == "wandering_mote" or (shape == "star" and color_name == "yellow")
	if is_firefly:
		if emit_canvas_ops:
			_draw_firefly_glow(screen_pos, eid)
		var glow_r := 0.35 * meter_to_pixels
		_entity_draw_records.append({
			"id": eid,
			"render_path": "firefly_mote",
			"sprite": "firefly_mote",
			"spr_rect": Rect2(screen_pos.x - glow_r, screen_pos.y - glow_r, glow_r * 2.0, glow_r * 2.0),
		})
		return

	var col_idx := 0
	if color_name == "blue":
		col_idx = 1
	elif color_name == "green":
		col_idx = 2
	elif color_name == "yellow":
		col_idx = 3

	var ent_kind: String = str(ent.get("kind", ""))
	if ent_kind.is_empty() and _tart_pod_ids.has(eid):
		ent_kind = "food"
	var item_tex := ConservatoryArt.get_item_texture(shape, color_name, ent_kind)
	if item_tex != null and not is_firefly:
		var aspect := float(item_tex.get_width()) / maxf(1.0, float(item_tex.get_height()))
		var spr_h := ent_size * meter_to_pixels * 1.48
		var spr_w := spr_h * aspect
		var bounce_y: float = float(_entity_bounce.get(eid, {}).get("y", 0.0)) if eid != held_entity_id else 0.0
		var base_pos := Vector2(screen_pos.x, screen_pos.y + 3.0)
		var spr_rect := Rect2(screen_pos.x - spr_w * 0.5, base_pos.y - spr_h + bounce_y, spr_w, spr_h)
		if emit_canvas_ops:
			var air_scale := clampf(1.0 + bounce_y / 70.0, 0.45, 1.0)
			# Stronger contact shadow & soft subtle separation halo so interactive items pop cleanly
			_draw_ellipse(base_pos, 0.52 * spr_w * air_scale, 4.2 * air_scale, Color(0.10, 0.07, 0.04, 0.34 * air_scale))
			_draw_ellipse(base_pos, 0.36 * spr_w * air_scale, 2.5 * air_scale, Color(0.06, 0.04, 0.02, 0.46 * air_scale))
			if shape == "star" or (shape == "circle" and color_name == "blue"):
				var item_c := spr_rect.position + spr_rect.size * 0.5
				ConservatoryArt.draw_soft_glow(self, item_c, maxf(spr_w, spr_h) * 0.68, Color(0.98, 0.97, 0.90, 0.22 * clampf(day_illumination, 0.35, 1.0)), 10)
			if eid == pointed_entity_id:
				_draw_ground_mark(base_pos, spr_w * 0.55, 4.0, Color(0.92, 0.90, 0.82, 0.55), 1.5)
			if eid == held_entity_id:
				_draw_ground_mark(base_pos, spr_w * 0.55, 4.0, Color(0.92, 0.90, 0.82, 0.85), 2.0)
			var day_i := clampf(day_illumination, 0.0, 1.0)
			var mod := Color(1.04, 1.02, 0.98).lerp(Color(0.62, 0.74, 0.80), (1.0 - day_i) * 0.70)
			draw_texture_rect(item_tex, spr_rect, false, mod)
		_entity_draw_records.append({
			"id": eid,
			"render_path": "conservatory_item",
			"sprite": "item_" + shape + "_" + color_name,
			"spr_rect": spr_rect,
		})
		return

	var tex := _art("obj_" + shape + ".png")
	if tex != null:
		var tex_w := float(tex.get_width())
		var tex_h := float(tex.get_height())
		var col_w := tex_w * 0.25
		var aspect := col_w / maxf(1.0, tex_h)
		var spr_h := ent_size * meter_to_pixels * 1.5
		var spr_w := spr_h * aspect

		var is_movable_ent: bool = bool(ent.get("is_movable", true))
		var embed_y: float = 0.0 if is_movable_ent else 3.0
		var bounce_y: float = float(_entity_bounce.get(eid, {}).get("y", 0.0)) if eid != held_entity_id else 0.0
		var base_pos := Vector2(screen_pos.x, screen_pos.y + 2.0 + embed_y)
		var spr_rect := Rect2(screen_pos.x - spr_w * 0.5, base_pos.y - spr_h + bounce_y, spr_w, spr_h)
		var src_rect := Rect2(float(col_idx) * col_w, 0.0, col_w, tex_h)

		if emit_canvas_ops:
			# Contact shadow: flat ellipse under the base (shrinks softly while bouncing in the air)
			if not is_firefly:
				var air_scale := clampf(1.0 + bounce_y / 70.0, 0.45, 1.0)
				var shadow_rx := (0.45 if is_movable_ent else 0.56) * spr_w * air_scale
				var shadow_a := (0.35 if is_movable_ent else 0.52) * air_scale
				_draw_ellipse(base_pos, shadow_rx, 3.0 if is_movable_ent else 4.0, Color(0.0, 0.0, 0.0, shadow_a))

			# Ground marks for pointed/held at base of sprite
			if eid == pointed_entity_id:
				_draw_ground_mark(base_pos, spr_w * 0.55, 4.0, Color(0.92, 0.90, 0.82, 0.55), 1.5)
			if eid == held_entity_id:
				_draw_ground_mark(base_pos, spr_w * 0.55, 4.0, Color(0.92, 0.90, 0.82, 0.85), 2.0)

			draw_texture_rect_region(tex, spr_rect, src_rect)
		_entity_draw_records.append({
			"id": eid,
			"render_path": "legacy_sprite",
			"sprite": "obj_" + shape + ".png",
			"col_idx": col_idx,
			"spr_rect": spr_rect,
			"src_rect": src_rect,
		})
	else:
		var size: float = ent_size * meter_to_pixels * 0.85
		var col := COLOR_ENT_RED
		if color_name == "blue":
			col = COLOR_ENT_BLUE
		elif color_name == "green":
			col = COLOR_ENT_GREEN
		elif color_name == "yellow":
			col = COLOR_ENT_YELLOW

		if emit_canvas_ops:
			if not is_firefly:
				_draw_ellipse(screen_pos + Vector2(0.0, size * 0.55), size * 0.85, size * 0.35, Color(0.0, 0.0, 0.0, 0.26))

			if eid == pointed_entity_id:
				_draw_ground_mark(screen_pos + Vector2(0.0, size * 0.55), size * 1.05, size * 0.32, Color(0.92, 0.90, 0.82, 0.55), 1.5)

			if eid == held_entity_id:
				_draw_ground_mark(screen_pos + Vector2(0.0, size * 0.55), size * 1.05, size * 0.32, Color(0.92, 0.90, 0.82, 0.85), 2.0)

			if shape == "circle":
				_draw_glossy_berry(screen_pos, size, col)
			elif shape == "square":
				_draw_wooden_block(screen_pos, size, col)
			elif shape == "triangle":
				_draw_herb_sprig(screen_pos, size, col)
			elif shape == "star":
				_draw_sparkle_star(screen_pos, size, col)
		_entity_draw_records.append({
			"id": eid,
			"render_path": "legacy_polygon",
			"shape": shape,
			"color": col,
			"screen_pos": screen_pos,
			"size": size,
		})


func _draw_garden_plant(ent: Dictionary, emit_canvas_ops: bool = true) -> void:
	var eid: String = str(ent.get("id", ""))
	var plant: Dictionary = ent.get("plant", {})
	var species: String = str(plant.get("species", "berry_bush"))
	var sim_pos := _get_ent_pos(ent)
	var screen_pos := _sim_to_screen(sim_pos)
	var ent_size: float = float(ent.get("size", 0.5))

	# Epistemic invariant (g2_hidden): when organism_can_perceive_ripeness is false,
	# the renderer does NOT branch on portions, ripe, or regrow_remaining.
	var vstate := "ripe"
	var sprite_name := "garden/bush_ripe.png"
	var modulate_col := Color.WHITE
	var fallback_shape := "circle"
	var settle_offset_y := 0.0

	if _garden_can_perceive_ripeness:
		vstate = str(_plant_visual_states.get(eid, "ripe"))
		if vstate == "ready":
			sprite_name = "garden/bush_ripe.png"
			modulate_col = Color(1.06, 1.05, 0.95, 1.0)
			settle_offset_y = -1.0
		elif vstate == "ripe":
			sprite_name = "garden/bush_ripe.png"
		elif vstate == "depleting":
			sprite_name = "garden/bush_depleted.png"
			modulate_col = Color(0.91, 0.95, 0.88, 1.0)
			settle_offset_y = 2.0
		elif vstate == "depleted":
			sprite_name = "garden/bush_depleted.png"
		else:
			sprite_name = "garden/bush_regrowing.png"
		fallback_shape = str(ent.get("shape", "circle"))

	# Keep bush dimensions constant across circle (0.5) and square (0.6) sensory encodings
	# so g1 bushes never jump 20% in scale on harvest/refill, and read clearly as shrubs
	# larger than a single loose berry (64 px tall) beside a Mochling (~95 px tall).
	var spr_h := 1.05 * meter_to_pixels
	var spr_w := spr_h
	var base_pos := Vector2(screen_pos.x, screen_pos.y + 4.0)
	var spr_rect := Rect2(screen_pos.x - spr_w * 0.5, base_pos.y - spr_h + settle_offset_y, spr_w, spr_h)
	var shadow_rx := 0.45 * spr_w
	var shadow_ry := 3.0
	var shadow_col := Color(0.0, 0.0, 0.0, 0.35)

	var draw_calls: Array = []
	var tex := _art(sprite_name)
	if tex != null:
		var tex_w := float(tex.get_width())
		var tex_h := float(tex.get_height())
		var src_rect := Rect2(0.0, 0.0, tex_w, tex_h)

		if emit_canvas_ops:
			_draw_ellipse(base_pos, shadow_rx, shadow_ry, shadow_col)
		draw_calls.append({
			"op": "draw_ellipse",
			"center": base_pos,
			"rx": shadow_rx,
			"ry": shadow_ry,
			"color": shadow_col,
		})

		if eid == pointed_entity_id:
			if emit_canvas_ops:
				_draw_ground_mark(base_pos, spr_w * 0.55, 4.0, Color(0.92, 0.90, 0.82, 0.55), 1.5)
			draw_calls.append({
				"op": "draw_ground_mark",
				"center": base_pos,
				"rx": spr_w * 0.55,
				"ry": 4.0,
				"color": Color(0.92, 0.90, 0.82, 0.55),
				"width": 1.5,
			})
		if eid == held_entity_id:
			if emit_canvas_ops:
				_draw_ground_mark(base_pos, spr_w * 0.55, 4.0, Color(0.92, 0.90, 0.82, 0.85), 2.0)
			draw_calls.append({
				"op": "draw_ground_mark",
				"center": base_pos,
				"rx": spr_w * 0.55,
				"ry": 4.0,
				"color": Color(0.92, 0.90, 0.82, 0.85),
				"width": 2.0,
			})

		if emit_canvas_ops:
			draw_texture_rect_region(tex, spr_rect, src_rect, modulate_col)
		draw_calls.append({
			"op": "draw_texture_rect_region",
			"sprite": sprite_name,
			"rect": spr_rect,
			"src_rect": src_rect,
			"modulate": modulate_col,
		})
	else:
		var size: float = ent_size * meter_to_pixels * 0.85
		var col := COLOR_ENT_GREEN
		var fb_shadow_pos := screen_pos + Vector2(0.0, size * 0.55)
		if emit_canvas_ops:
			_draw_ellipse(fb_shadow_pos, size * 0.85, size * 0.35, Color(0.0, 0.0, 0.0, 0.26))
		draw_calls.append({
			"op": "draw_ellipse",
			"center": fb_shadow_pos,
			"rx": size * 0.85,
			"ry": size * 0.35,
			"color": Color(0.0, 0.0, 0.0, 0.26),
		})

		if eid == pointed_entity_id and emit_canvas_ops:
			_draw_ground_mark(fb_shadow_pos, size * 1.05, size * 0.32, Color(0.92, 0.90, 0.82, 0.55), 1.5)
		if eid == held_entity_id and emit_canvas_ops:
			_draw_ground_mark(fb_shadow_pos, size * 1.05, size * 0.32, Color(0.92, 0.90, 0.82, 0.85), 2.0)

		if emit_canvas_ops:
			if fallback_shape == "circle":
				_draw_glossy_berry(screen_pos, size, col)
			elif fallback_shape == "square":
				_draw_wooden_block(screen_pos, size, col)
			elif fallback_shape == "triangle":
				_draw_herb_sprig(screen_pos, size, col)
			elif fallback_shape == "star":
				_draw_sparkle_star(screen_pos, size, col)
		draw_calls.append({
			"op": "draw_fallback_polygon",
			"shape": fallback_shape,
			"pos": screen_pos,
			"size": size,
			"color": col,
		})

	var record := {
		"entity_id": eid,
		"species": species,
		"visual_state": vstate,
		"sprite": sprite_name if tex != null else "",
		"requested_sprite": sprite_name,
		"modulate": modulate_col,
		"used_fallback": tex == null,
		"fallback_color": COLOR_ENT_GREEN,
		"fallback_shape": fallback_shape,
		"spr_rect": spr_rect,
		"shadow_center": base_pos,
		"shadow_rx": shadow_rx,
		"shadow_ry": shadow_ry,
		"shadow_color": shadow_col,
		"draw_calls": draw_calls,
	}
	_plant_render_records[eid] = record
	_entity_draw_records.append({
		"id": eid,
		"render_path": "garden_plant",
		"record": record,
	})


func has_garden() -> bool:
	return _has_garden


func get_garden_observation_mode() -> String:
	return _garden_observation_mode


func can_organism_perceive_ripeness() -> bool:
	return _garden_can_perceive_ripeness


func get_garden_panel() -> Control:
	return garden_panel


func get_plant_visual_state(eid: String) -> String:
	return str(_plant_visual_states.get(eid, ""))


func get_plant_state_history(eid: String) -> Array:
	return _plant_state_history.get(eid, []).duplicate()


func get_plant_render_record(eid: String) -> Dictionary:
	return _plant_render_records.get(eid, {}).duplicate(true)


func get_plant_render_count() -> int:
	return _plant_render_records.size()


func get_entity_draw_records() -> Array:
	return _entity_draw_records.duplicate(true)


func render_plant_to_image(eid: String, canvas_size: int = 256) -> Image:
	var img := Image.create(canvas_size, canvas_size, false, Image.FORMAT_RGBA8)
	img.fill(Color(0, 0, 0, 0))
	if not _plant_render_records.has(eid):
		return img

	var rec: Dictionary = _plant_render_records[eid]
	var cx := float(canvas_size) * 0.5
	var base_y := float(canvas_size) - 6.0

	# 1. Rasterize contact shadow ellipse
	var s_rx := float(rec.get("shadow_rx", 20.0))
	var s_ry := float(rec.get("shadow_ry", 3.0))
	var s_col: Color = rec.get("shadow_color", Color(0, 0, 0, 0.35))
	var min_sx := maxi(0, int(floor(cx - s_rx - 1.0)))
	var max_sx := mini(canvas_size - 1, int(ceil(cx + s_rx + 1.0)))
	var min_sy := maxi(0, int(floor(base_y - s_ry - 1.0)))
	var max_sy := mini(canvas_size - 1, int(ceil(base_y + s_ry + 1.0)))
	for py in range(min_sy, max_sy + 1):
		var dy := (float(py) - base_y) / maxf(0.1, s_ry)
		for px in range(min_sx, max_sx + 1):
			var dx := (float(px) - cx) / maxf(0.1, s_rx)
			if dx * dx + dy * dy <= 1.0:
				img.set_pixel(px, py, s_col)

	# 2. Rasterize either sprite texture or fallback polygon
	if not bool(rec.get("used_fallback", false)):
		var sprite_name: String = str(rec.get("sprite", ""))
		var modulate_col: Color = rec.get("modulate", Color.WHITE)
		var res_path := "res://art/" + sprite_name
		var global_path := ProjectSettings.globalize_path(res_path)
		var src_img := Image.load_from_file(global_path)
		if src_img != null:
			if src_img.get_width() != canvas_size or src_img.get_height() != canvas_size:
				src_img.resize(canvas_size, canvas_size, Image.INTERPOLATE_BILINEAR)
			for py in range(canvas_size):
				for px in range(canvas_size):
					var c := src_img.get_pixel(px, py) * modulate_col
					if c.a > 0.0:
						var dst := img.get_pixel(px, py)
						var out_a := c.a + dst.a * (1.0 - c.a)
						if out_a > 0.0:
							var out_r := (c.r * c.a + dst.r * dst.a * (1.0 - c.a)) / out_a
							var out_g := (c.g * c.a + dst.g * dst.a * (1.0 - c.a)) / out_a
							var out_b := (c.b * c.a + dst.b * dst.a * (1.0 - c.a)) / out_a
							img.set_pixel(px, py, Color(out_r, out_g, out_b, out_a))
	else:
		var fb_col: Color = rec.get("fallback_color", COLOR_ENT_GREEN)
		var fb_shape: String = str(rec.get("fallback_shape", "circle"))
		var r := float(canvas_size) * 0.25
		var cy := float(canvas_size) * 0.55
		var min_px := maxi(0, int(floor(cx - r)))
		var max_px := mini(canvas_size - 1, int(ceil(cx + r)))
		var min_py := maxi(0, int(floor(cy - r)))
		var max_py := mini(canvas_size - 1, int(ceil(cy + r)))
		for py in range(min_py, max_py + 1):
			for px in range(min_px, max_px + 1):
				var inside := false
				if fb_shape == "square":
					inside = absf(float(px) - cx) <= r and absf(float(py) - cy) <= r
				else:
					var dx := float(px) - cx
					var dy := float(py) - cy
					inside = (dx * dx + dy * dy) <= r * r
				if inside:
					img.set_pixel(px, py, fb_col)

	return img


func _draw_glossy_berry(pos: Vector2, size: float, col: Color) -> void:
	draw_circle(pos + Vector2(0, size * 0.5), size * 0.85, Color(0, 0, 0, 0.28))
	draw_circle(pos, size, col.darkened(0.15))
	draw_circle(pos + Vector2(-size * 0.1, -size * 0.1), size * 0.88, col)
	_draw_ellipse(pos + Vector2(-size * 0.35, -size * 0.35), size * 0.40, size * 0.25, Color.WHITE.lerp(col, 0.4))
	draw_circle(pos + Vector2(-size * 0.38, -size * 0.38), size * 0.15, Color.WHITE)
	var stem_col := Color("#588157")
	draw_line(pos + Vector2(0, -size * 0.8), pos + Vector2(3, -size * 1.3), stem_col, 2.0)
	var sepal := PackedVector2Array([
		pos + Vector2(-size * 0.3, -size * 0.85),
		pos + Vector2(0, -size * 0.70),
		pos + Vector2(size * 0.3, -size * 0.85),
	])
	draw_colored_polygon(sepal, stem_col)


func _draw_herb_sprig(pos: Vector2, size: float, col: Color) -> void:
	draw_circle(pos + Vector2(0, size * 0.5), size * 0.8, Color(0, 0, 0, 0.25))
	var leaf_c := PackedVector2Array([
		pos + Vector2(0, -size * 1.25),
		pos + Vector2(size * 0.55, -size * 0.2),
		pos + Vector2(0, size * 0.8),
		pos + Vector2(-size * 0.55, -size * 0.2),
	])
	draw_colored_polygon(leaf_c, col.darkened(0.1))
	draw_colored_polygon(PackedVector2Array([
		pos + Vector2(0, -size * 1.15),
		pos + Vector2(size * 0.45, -size * 0.25),
		pos + Vector2(0, size * 0.65),
		pos + Vector2(-size * 0.45, -size * 0.25),
	]), col)
	draw_line(pos + Vector2(0, size * 0.7), pos + Vector2(0, -size * 1.1), col.lightened(0.35), 1.5)


func _draw_wooden_block(pos: Vector2, size: float, col: Color) -> void:
	var b_rect := Rect2(pos - Vector2(size, size), Vector2(size * 2, size * 2))
	var pts := _get_rounded_rect_points(b_rect, 4.0)
	draw_colored_polygon(pts, col)

	# Bevel highlight edges
	draw_line(pos + Vector2(-size + 3, -size + 1), pos + Vector2(size - 3, -size + 1), col.lightened(0.45), 2.0)
	draw_line(pos + Vector2(-size + 1, -size + 3), pos + Vector2(-size + 1, size - 3), col.lightened(0.45), 2.0)

	# Bevel shadow edges
	draw_line(pos + Vector2(-size + 3, size - 1), pos + Vector2(size - 3, size - 1), col.darkened(0.4), 2.5)
	draw_line(pos + Vector2(size - 1, -size + 3), pos + Vector2(size - 1, size - 3), col.darkened(0.4), 2.5)

	# Subtle wood grain horizontal lines
	draw_line(pos + Vector2(-size * 0.7, -size * 0.2), pos + Vector2(size * 0.6, -size * 0.2), col.darkened(0.18), 1.2)
	draw_line(pos + Vector2(-size * 0.5, size * 0.3), pos + Vector2(size * 0.7, size * 0.3), col.darkened(0.18), 1.2)


func _draw_sparkle_star(pos: Vector2, size: float, col: Color) -> void:
	var pts := PackedVector2Array()
	var inner_pts := PackedVector2Array()
	for i in range(10):
		var angle := -PI / 2.0 + i * PI / 5.0
		var r := size * 1.15 if i % 2 == 0 else size * 0.55
		pts.append(pos + Vector2(cos(angle) * r, sin(angle) * r))
		var r_inner := r * 0.78
		inner_pts.append(pos + Vector2(cos(angle) * r_inner, sin(angle) * r_inner))

	draw_colored_polygon(pts, col)
	for p in inner_pts:
		draw_circle(p, 1.2, Color.WHITE.lerp(col, 0.45))
	draw_circle(pos, size * 0.24, Color.WHITE.lerp(col, 0.25))
	draw_circle(pos + Vector2(-size * 0.06, -size * 0.06), size * 0.12, Color.WHITE)


func target_sim_position(target_id: String):
	# Peer bodies stay separate from shared world objects in the protocol.
	var peer = _mochling_views_by_id.get(target_id)
	if peer and is_instance_valid(peer):
		return peer.target_sim_pos
	for ent in entities_data:
		if str(ent.get("id", "")) == target_id:
			return _get_ent_pos(ent)
	return null


func _draw_science_gaze_arcs() -> void:
	science_gaze_arc_drawn = false
	var active_rig: Node2D = get_active_mochling_view()
	if not active_rig or not is_instance_valid(active_rig):
		return

	# Epistemic invariant: Science gaze arcs must be visible ONLY when Science mode
	# is explicitly active (never during ordinary play, never triggered by mouse hover)
	if not is_science_mode:
		return

	# Epistemic invariant: Science gaze arc represents the authoritative neural target ONLY.
	# Never fall back to caretaker pointing.
	var target_eid := ""
	if "attended_target_id" in active_rig and active_rig.attended_target_id != "":
		target_eid = active_rig.attended_target_id

	if target_eid == "":
		return

	var target_sim = target_sim_position(target_eid)
	if target_sim == null:
		return

	science_gaze_arc_drawn = true

	var p_start := sim_to_screen(active_rig.target_sim_pos) + Vector2(0, -14.0)
	var p_end := sim_to_screen(target_sim)

	var dist_x := absf(p_end.x - p_start.x)
	var arch_h := clampf(dist_x * 0.25 + 30.0, 30.0, 80.0)
	var p_ctrl := (p_start + p_end) * 0.5 + Vector2(0, -arch_h)

	var pts := PackedVector2Array()
	var segs := 24
	for i in range(segs + 1):
		var t := float(i) / float(segs)
		var p := (1.0 - t) * (1.0 - t) * p_start + 2.0 * (1.0 - t) * t * p_ctrl + t * t * p_end
		pts.append(p)

	# Glowing laser gaze arc
	draw_polyline(pts, Color(0.16, 0.75, 0.70, 0.22), 6.0)
	draw_polyline(pts, Color(0.28, 0.90, 0.85, 0.55), 2.5)
	draw_polyline(pts, Color(0.85, 1.0, 0.95, 0.90), 1.0)

	# Animated light pulses flowing toward target
	var pulse_t := fmod(_anim_time * 1.6, 1.0)
	var pulse_p := (1.0 - pulse_t) * (1.0 - pulse_t) * p_start + 2.0 * (1.0 - pulse_t) * pulse_t * p_ctrl + pulse_t * pulse_t * p_end
	draw_circle(pulse_p, 4.0, Color.WHITE)
	draw_circle(pulse_p, 8.0, Color(0.2, 0.9, 0.8, 0.45))

	# Target beacon reticle ring
	var reticle_pulse := sin(_anim_time * 6.0) * 2.0
	draw_arc(p_end, 20.0 + reticle_pulse, 0, TAU, 32, Color(0.2, 0.9, 0.8, 0.7), 2.0)


func _get_rounded_rect_points(rect: Rect2, radius: float) -> PackedVector2Array:
	var pts := PackedVector2Array()
	var r := minf(radius, minf(rect.size.x, rect.size.y) * 0.5)
	var corners := [
		{"center": Vector2(rect.position.x + rect.size.x - r, rect.position.y + r), "start": -PI * 0.5, "end": 0.0},
		{"center": Vector2(rect.position.x + rect.size.x - r, rect.position.y + rect.size.y - r), "start": 0.0, "end": PI * 0.5},
		{"center": Vector2(rect.position.x + r, rect.position.y + rect.size.y - r), "start": PI * 0.5, "end": PI},
		{"center": Vector2(rect.position.x + r, rect.position.y + r), "start": PI, "end": PI * 1.5},
	]
	for c in corners:
		for i in range(5):
			var ang = lerpf(c["start"], c["end"], float(i) / 4.0)
			pts.append(c["center"] + Vector2(cos(ang), sin(ang)) * r)
	return pts


func _draw_caretaker_cursor(pos: Vector2) -> void:
	if is_caretaker_touching:
		draw_circle(pos, 4.0, Color(0.92, 0.90, 0.82, 0.9))
	else:
		draw_arc(pos, 6.0, 0, TAU, 20, Color(0.92, 0.90, 0.82, 0.8), 1.5)


func _draw_ground_mark(center: Vector2, rx: float, ry: float, col: Color, width: float) -> void:
	var pts := PackedVector2Array()
	var segs := 28
	for i in range(segs + 1):
		var theta := float(i) * TAU / float(segs)
		pts.append(center + Vector2(cos(theta) * rx, sin(theta) * ry))
	draw_polyline(pts, col, width)


func _draw_ellipse(center: Vector2, rx: float, ry: float, color: Color) -> void:
	var points := PackedVector2Array()
	var segs := 24
	for i in range(segs):
		var theta := i * TAU / segs
		points.append(center + Vector2(cos(theta) * rx, sin(theta) * ry))
	draw_colored_polygon(points, color)

