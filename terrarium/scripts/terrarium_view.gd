extends Control

signal command_requested(cmd: Dictionary)

@export var meter_to_pixels: float = 58.0
@export var terrarium_origin: Vector2 = Vector2(80.0, 70.0)

var world_bounds := Vector2(16.0, 12.0)
var nest_center := Vector2(2.5, 2.5)
var nest_radius := 1.8
var habitat_profile: String = "flat_debug"
var topology_data: Dictionary = {}

# Camera scrolling for side-view layered habitat
var camera_mode: String = "follow" # "follow" (default, player view) or "overview"
var camera_scroll_x: float = 0.0
var target_camera_scroll_x: float = 0.0
var camera_scroll_y: float = 0.0
var target_camera_scroll_y: float = 0.0
var _snap_camera: bool = true
var _prev_habitat_profile: String = ""
var _prev_camera_mode: String = ""

var entities_data: Array = []
var held_entity_id: String = ""
var is_dragging: bool = false
var drag_offset := Vector2.ZERO
var pending_reconcile_entity_id: String = ""
var pending_reconcile_seq: int = 0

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
var shelf_size := Vector2(64.0, 6.0 + 4.0 * 52.0 + 3.0 * 6.0 + 6.0)
var shelf_origin := Vector2(1280.0 - 64.0 - 8.0, 36.0)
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
		"title": "Crisp Herb",
		"kind": "food",
		"shape": "triangle",
		"color": "green",
	},
	{
		"title": "Wood Block",
		"kind": "obstacle",
		"shape": "square",
		"color": "yellow",
	},
	{
		"title": "Sparkle Star",
		"kind": "toy",
		"shape": "star",
		"color": "blue",
	}
]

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


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	var vp_w := get_viewport_rect().size.x
	shelf_origin = Vector2(vp_w - 64.0 - 8.0, 36.0)
	shelf_size = Vector2(64.0, 6.0 + 4.0 * 52.0 + 3.0 * 6.0 + 6.0)
	if input_telemetry_label:
		input_telemetry_label.visible = false
	_update_debug_hud()


func set_science_mode(active: bool) -> void:
	is_science_mode = active
	queue_redraw()


func _process(delta: float) -> void:
	_anim_time += delta

	if habitat_profile == "layered_habitat":
		if _prev_habitat_profile != "layered_habitat" or camera_mode != _prev_camera_mode:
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
			shelf_size = Vector2(64.0, 6.0 + 4.0 * 52.0 + 3.0 * 6.0 + 6.0)

			# Camera follow Mochling horizontally
			var visible_w := vp_w - 250.0
			var moch_x: float = 4.5
			if mochling_node and is_instance_valid(mochling_node):
				moch_x = mochling_node.target_sim_pos.x
			var moch_px := terrarium_origin.x + moch_x * meter_to_pixels
			var desired_scroll := moch_px - (visible_w * 0.5)
			var max_scroll := maxf(0.0, (world_bounds.x * meter_to_pixels) - visible_w + 50.0)
			target_camera_scroll_x = clampf(desired_scroll, 0.0, max_scroll)
			target_camera_scroll_y = 0.0

			if _snap_camera:
				camera_scroll_x = target_camera_scroll_x
				camera_scroll_y = 0.0
				_snap_camera = false
			else:
				camera_scroll_x = lerpf(camera_scroll_x, target_camera_scroll_x, clampf(delta * 4.0, 0.0, 1.0))
				camera_scroll_y = 0.0
		else: # "follow" mode
			meter_to_pixels = 85.0
			terrarium_origin = Vector2(0.0, 28.0)
			shelf_origin = Vector2(vp_w - 64.0 - 8.0, 36.0)
			shelf_size = Vector2(64.0, 6.0 + 4.0 * 52.0 + 3.0 * 6.0 + 6.0)

			var moch_sim := Vector2(world_bounds.x * 0.5, world_bounds.y * 0.5)
			if mochling_node and is_instance_valid(mochling_node):
				moch_sim = mochling_node.presented_sim_pos

			# Visible rect = viewport size minus 28 px top strip
			var center_x := vp_w * 0.5
			var center_y := 28.0 + (vp_h - 28.0) * 0.5
			var box_min_x := center_x - 160.0
			var box_max_x := center_x + 160.0
			var box_min_y := center_y - 90.0
			var box_max_y := center_y + 90.0

			var max_scroll_x := maxf(0.0, world_bounds.x * meter_to_pixels - vp_w)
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
		shelf_size = Vector2(64.0, 6.0 + 4.0 * 52.0 + 3.0 * 6.0 + 6.0)
		camera_scroll_x = 0.0
		target_camera_scroll_x = 0.0
		camera_scroll_y = 0.0
		target_camera_scroll_y = 0.0
		_snap_camera = true

	# Creature scale: mochling_node.scale = Vector2.ONE * (meter_to_pixels / 58.0) every frame (layered and flat). In flat_debug this is 1.0.
	if mochling_node and is_instance_valid(mochling_node):
		mochling_node.scale = Vector2.ONE * (meter_to_pixels / 58.0)

	queue_redraw()


func toggle_input_telemetry() -> void:
	if input_telemetry_label:
		input_telemetry_label.visible = not input_telemetry_label.visible


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F3:
			toggle_input_telemetry()
			return
		elif event.keycode == KEY_Z:
			camera_mode = "overview" if camera_mode == "follow" else "follow"
			queue_redraw()
			return
	_handle_input_event(event)


func _gui_input(event: InputEvent) -> void:
	_handle_input_event(event)


func _handle_input_event(event: InputEvent) -> void:
	if not (event is InputEventMouse):
		return

	var mouse_event := event as InputEventMouse
	_pointer_seen = true
	if mouse_event.position.y < 28.0 and not is_dragging and not is_caretaker_touching and not is_dragging_shelf_item:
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
				var shelf_idx := _get_shelf_slot_at(btn_event.position)
				if shelf_idx >= 0:
					is_dragging_shelf_item = true
					dragged_shelf_idx = shelf_idx
					shelf_drag_mouse_pos = btn_event.position
					queue_redraw()
					return

				var clicked_ent := _find_entity_at(sim_pos, 0.9)
				var moch_sim: Vector2 = mochling_node.target_sim_pos if mochling_node else Vector2(-999, -999)
				var dist_to_moch := sim_pos.distance_to(moch_sim)

				if clicked_ent != {}:
					var ent_p := _get_ent_pos(clicked_ent)
					var dist_to_ent := sim_pos.distance_to(ent_p)
					if dist_to_ent < dist_to_moch or dist_to_moch > 1.0:
						held_entity_id = str(clicked_ent.get("id", ""))
						is_dragging = true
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

				if mochling_node and dist_to_moch <= 1.0:
					is_caretaker_touching = true
					mochling_node.set_touching(true)
					player_seq += 1
					last_sent_player_seq = player_seq
					command_requested.emit({
						"command": "touch",
						"player_seq": player_seq,
					})
					queue_redraw()
					_update_debug_hud()
			else:
				if is_dragging_shelf_item and dragged_shelf_idx >= 0 and dragged_shelf_idx < SHELF_ITEMS.size():
					var dropped_sim := screen_to_sim(btn_event.position)
					if dropped_sim.x >= 0.5 and dropped_sim.x <= world_bounds.x - 0.5 and dropped_sim.y >= 0.5 and dropped_sim.y <= world_bounds.y - 0.5:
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
					command_requested.emit({
						"command": "end_grab",
						"entity_id": held_entity_id,
						"x": snapped(target_pos.x, 0.05),
						"y": snapped(target_pos.y, 0.05),
						"player_seq": player_seq,
					})
					is_dragging = false
					held_entity_id = ""
					queue_redraw()
					_update_debug_hud()

				if is_caretaker_touching:
					is_caretaker_touching = false
					if mochling_node:
						mochling_node.set_touching(false)
					player_seq += 1
					last_sent_player_seq = player_seq
					command_requested.emit({
						"command": "release_touch",
						"player_seq": player_seq,
					})
					queue_redraw()
					_update_debug_hud()

		elif btn_event.button_index == MOUSE_BUTTON_RIGHT and btn_event.pressed:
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
	var ack_seq: int = int(ack.get("last_applied_player_seq", 0))
	if ack_seq > last_confirmed_player_seq:
		last_confirmed_player_seq = ack_seq
	_update_debug_hud()


func clear_local_interactions() -> void:
	held_entity_id = ""
	is_dragging = false
	is_dragging_shelf_item = false
	dragged_shelf_idx = -1
	pending_reconcile_entity_id = ""
	pending_reconcile_seq = 0
	is_caretaker_touching = false
	pointed_entity_id = ""
	last_sent_player_seq = 0
	last_confirmed_player_seq = 0
	backend_last_applied_seq = 0
	queue_redraw()


func reset_presentation_sync() -> void:
	_snap_camera = true
	if mochling_node and mochling_node.has_method("reset_presentation_sync"):
		mochling_node.reset_presentation_sync()


func update_world_state(state: Dictionary) -> void:
	if state.has("habitat_profile"):
		habitat_profile = str(state.get("habitat_profile", "flat_debug"))
	if state.has("topology") and state["topology"] != null:
		topology_data = state["topology"]

	if state.has("bounds"):
		world_bounds = Vector2(float(state["bounds"].get("width", 16.0)), float(state["bounds"].get("height", 12.0)))

	if state.has("nest"):
		nest_center = Vector2(float(state["nest"].get("x", 2.5)), float(state["nest"].get("y", 2.5)))
		nest_radius = float(state["nest"].get("radius", 1.8))

	var incoming_seq: int = int(state.get("last_applied_player_seq", 0))
	if incoming_seq > backend_last_applied_seq:
		backend_last_applied_seq = incoming_seq

	if state.has("entities"):
		var incoming: Array = state["entities"]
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

	if state.has("mochling") and mochling_node:
		var moch_dict: Dictionary = state["mochling"]
		if state.has("timeline_epoch") and not moch_dict.has("timeline_epoch"):
			moch_dict["timeline_epoch"] = state["timeline_epoch"]
		if state.has("presentation_sync") and not moch_dict.has("presentation_sync"):
			moch_dict["presentation_sync"] = state["presentation_sync"]
		mochling_node.update_from_state(moch_dict, is_caretaker_touching)

	queue_redraw()
	_update_debug_hud()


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
	var top_left_screen := Vector2(0.0, 28.0) if (habitat_profile == "layered_habitat" and camera_mode == "follow") else Vector2.ZERO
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
	input_telemetry_label.text = "Local: (%.2f, %.2f)m | Backend: (%.2f, %.2f)m | Seq: sent=%d ack=%d | Drag: %s | Touch: %s | CamScroll: %.1fpx [F3 toggle]" % [
		caretaker_cursor.x, caretaker_cursor.y,
		backend_hand_pos.x, backend_hand_pos.y,
		last_sent_player_seq, last_confirmed_player_seq,
		drag_text, touch_text, camera_scroll_x
	]


func _draw() -> void:
	if habitat_profile == "layered_habitat":
		_draw_layered_habitat()
	else:
		_draw_flat_habitat()

	# Science Mode Gaze Bezier Arc
	_draw_science_gaze_arcs()

	# Caretaker Supplies Shelf (Always screen-fixed)
	_draw_shelf()

	# Dragged shelf item ghost
	if is_dragging_shelf_item and dragged_shelf_idx >= 0 and dragged_shelf_idx < SHELF_ITEMS.size():
		var dragged_item: Dictionary = SHELF_ITEMS[dragged_shelf_idx]
		_draw_shelf_item_shape(shelf_drag_mouse_pos, dragged_item["shape"], dragged_item["color"], 22.0)

	# Caretaker Hand Cursor / Pointing Beam
	if _pointer_seen or is_dragging or is_caretaker_touching:
		var cursor_screen := _sim_to_screen(caretaker_cursor)
		_draw_caretaker_cursor(cursor_screen)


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
	var habitat_w := world_bounds.x * meter_to_pixels
	var habitat_h := world_bounds.y * meter_to_pixels

	# 1. Terrarium Enclosure Frame & Wall
	var wall_top_left := _sim_to_screen(Vector2(0.0, 0.0))
	var wall_rect := Rect2(wall_top_left, Vector2(habitat_w, habitat_h))
	
	# Atmosphere backdrop: warm greenhouse slate/sage
	draw_rect(wall_rect, Color("#1E2420"), true)

	# 2. Zone Backdrop Paneling
	# Nest Nook (x: 0.5 - 7.0, y: 10.0 - 13.5): warm cedar paneling
	var nest_rect := Rect2(_sim_to_screen(Vector2(0.5, 9.8)), Vector2(6.5 * meter_to_pixels, 3.8 * meter_to_pixels))
	draw_rect(nest_rect, Color("#2C2218"), true)
	draw_rect(nest_rect, Color("#4A3728"), false, 2.0)

	# Common Floor (x: 7.0 - 25.0, y: 10.0 - 13.5): stone brick wall
	var main_wall := Rect2(_sim_to_screen(Vector2(7.0, 10.0)), Vector2(18.0 * meter_to_pixels, 3.8 * meter_to_pixels))
	draw_rect(main_wall, Color("#222923"), true)

	# Quiet Alcove (x: 25.0 - 35.5, y: 10.0 - 13.5): granite boulder shade
	var alcove_wall := Rect2(_sim_to_screen(Vector2(25.0, 9.8)), Vector2(10.5 * meter_to_pixels, 3.8 * meter_to_pixels))
	draw_rect(alcove_wall, Color("#1A2022"), true)

	# Greenhouse Terrace (x: 14.0 - 32.0, y: 1.5 - 5.5): sunlit glass canopy
	var garden_wall := Rect2(_sim_to_screen(Vector2(14.0, 1.2)), Vector2(18.0 * meter_to_pixels, 4.5 * meter_to_pixels))
	draw_rect(garden_wall, Color(0.25, 0.38, 0.28, 0.20), true)

	# 3. Physical Walkable Surfaces & Ledges (Stratified Dollhouse Contours)
	# Level 0 Surfaces (y = 12.2 - 12.5)
	_draw_surface_ledge(Vector2(1.0, 12.2), Vector2(6.0, 12.2), Color("#6B4F3A"), "surf_nest")
	_draw_transition_ramp(Vector2(6.0, 12.2), Vector2(7.0, 12.5), Color("#5E5547"))
	_draw_surface_ledge(Vector2(7.0, 12.5), Vector2(25.0, 12.5), Color("#525B53"), "surf_main")
	_draw_transition_ramp(Vector2(25.0, 12.5), Vector2(26.0, 12.2), Color("#4D554E"))
	_draw_surface_ledge(Vector2(26.0, 12.2), Vector2(35.0, 12.2), Color("#474F49"), "surf_alcove")

	# Level 1 Surfaces (y = 7.6 - 8.0)
	_draw_surface_ledge(Vector2(2.0, 8.0), Vector2(12.0, 8.0), Color("#8C6239"), "surf_nursery")
	_draw_transition_ramp(Vector2(12.0, 8.0), Vector2(13.0, 7.6), Color("#8C5E32"))
	_draw_bridge_ledge(Vector2(13.0, 7.6), Vector2(25.0, 7.6))

	# Level 2 Surfaces (y = 3.5 - 4.0)
	_draw_surface_ledge(Vector2(3.0, 4.0), Vector2(13.0, 4.0), Color("#7A593F"), "surf_lookout")
	_draw_garden_terrace(Vector2(14.0, 3.5), Vector2(31.0, 3.5))

	# 4. Connecting Ramps
	_draw_wooden_ramp(Vector2(16.5, 12.5), Vector2(11.5, 8.0))
	_draw_stone_ramp(Vector2(24.5, 7.6), Vector2(29.0, 12.2))
	_draw_wooden_ramp(Vector2(20.0, 7.6), Vector2(25.5, 3.5))
	_draw_wooden_ramp(Vector2(2.5, 8.0), Vector2(5.5, 4.0))

	# 5. Sheltered Nest Nook Hollow
	_draw_nest_hollow(nest_center, nest_radius)

	# 6. Entities in Habitat
	for ent in entities_data:
		_draw_entity(ent)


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


func _draw_surface_ledge(start_sim: Vector2, end_sim: Vector2, col: Color, _s_id: String) -> void:
	var p1 := _sim_to_screen(start_sim)
	var p2 := _sim_to_screen(end_sim)
	var ledge_thickness := 15.0

	# 1. Soft Drop Shadow under shelf/ledge
	draw_line(p1 + Vector2(0, ledge_thickness + 3), p2 + Vector2(0, ledge_thickness + 3), Color(0, 0, 0, 0.38), 5.0)

	# 2. Main stratified shelf cross-section
	var poly := PackedVector2Array([
		p1,
		p2,
		p2 + Vector2(0, ledge_thickness),
		p1 + Vector2(0, ledge_thickness),
	])
	draw_colored_polygon(poly, col)

	# Substrate soil/grain stratification lines
	var mid_y := p1.y + ledge_thickness * 0.55
	draw_line(Vector2(p1.x + 2, mid_y), Vector2(p2.x - 2, mid_y), col.darkened(0.25), 1.5)

	# 3. Lush Top Moss/Felt Layer with rounded contour caps
	var moss_col := Color("#40916C") if col.g > col.r else col.lightened(0.25)
	draw_line(p1, p2, moss_col, 3.5)
	draw_circle(p1, 2.0, moss_col)
	draw_circle(p2, 2.0, moss_col)

	# 4. Bottom Bevel shadow
	draw_line(p1 + Vector2(0, ledge_thickness), p2 + Vector2(0, ledge_thickness), col.darkened(0.45), 2.2)

	# 5. Shelf support brackets underneath with carved wooden pegs
	var span := p2.x - p1.x
	var num_brackets: int = maxi(2, int(span / 180.0))
	for b in range(num_brackets + 1):
		var bx := p1.x + b * (span / float(num_brackets))
		var by := p1.y + ledge_thickness
		var bracket_poly := PackedVector2Array([
			Vector2(bx - 5, by),
			Vector2(bx + 5, by),
			Vector2(bx - 2, by + 18),
		])
		draw_colored_polygon(bracket_poly, col.darkened(0.35))
		draw_circle(Vector2(bx, by + 4), 2.2, Color("#E9C46A").darkened(0.2))


func _draw_transition_ramp(start_sim: Vector2, end_sim: Vector2, col: Color) -> void:
	var p1 := _sim_to_screen(start_sim)
	var p2 := _sim_to_screen(end_sim)
	var ledge_thickness := 15.0

	draw_line(p1 + Vector2(0, ledge_thickness + 3), p2 + Vector2(0, ledge_thickness + 3), Color(0, 0, 0, 0.35), 4.0)

	var poly := PackedVector2Array([
		p1,
		p2,
		p2 + Vector2(0, ledge_thickness),
		p1 + Vector2(0, ledge_thickness),
	])
	draw_colored_polygon(poly, col)
	draw_line(p1, p2, col.lightened(0.35), 2.5)
	draw_line(p1 + Vector2(0, ledge_thickness), p2 + Vector2(0, ledge_thickness), col.darkened(0.4), 2.0)


func _draw_bridge_ledge(start_sim: Vector2, end_sim: Vector2) -> void:
	var p1 := _sim_to_screen(start_sim)
	var p2 := _sim_to_screen(end_sim)
	var col := Color("#8B5A2B")

	var span := p2.x - p1.x
	var posts := 4
	for i in range(posts + 1):
		var px := p1.x + i * (span / float(posts))
		draw_line(Vector2(px, p1.y + 12), Vector2(px, p1.y + 240), Color("#3E2723"), 6.0)

	var poly := PackedVector2Array([
		p1,
		p2,
		p2 + Vector2(0, 12),
		p1 + Vector2(0, 12),
	])
	draw_colored_polygon(poly, col)
	draw_line(p1, p2, col.lightened(0.3), 2.0)

	draw_line(p1 + Vector2(0, -14), p2 + Vector2(0, -14), Color("#D4A373"), 2.0)
	for i in range(posts + 1):
		var px := p1.x + i * (span / float(posts))
		draw_line(Vector2(px, p1.y + 2), Vector2(px, p1.y - 14), Color("#5C4033"), 3.0)


func _draw_garden_terrace(start_sim: Vector2, end_sim: Vector2) -> void:
	var p1 := _sim_to_screen(start_sim)
	var p2 := _sim_to_screen(end_sim)
	var col := Color("#4F6352")

	var poly := PackedVector2Array([
		p1,
		p2,
		p2 + Vector2(0, 16),
		p1 + Vector2(0, 16),
	])
	draw_colored_polygon(poly, col)
	draw_line(p1, p2, Color("#74A87A"), 2.5)

	var span := p2.x - p1.x
	var planters := 5
	for i in range(planters):
		var pl_x := p1.x + 40.0 + i * (span / float(planters))
		var box := Rect2(Vector2(pl_x - 18, p1.y - 12), Vector2(36, 12))
		draw_rect(box, Color("#BC6C25"), true)
		draw_rect(box, Color("#8C4A15"), false, 1.5)
		draw_circle(Vector2(pl_x - 8, p1.y - 16), 11.0, Color("#2D6A4F"))
		draw_circle(Vector2(pl_x + 8, p1.y - 16), 11.0, Color("#40916C"))
		draw_circle(Vector2(pl_x, p1.y - 20), 12.0, Color("#52B788"))


func _draw_wooden_ramp(start_sim: Vector2, end_sim: Vector2) -> void:
	var p1 := _sim_to_screen(start_sim)
	var p2 := _sim_to_screen(end_sim)
	var ramp_col := Color("#7F5539")

	var normal := (p2 - p1).normalized().orthogonal() * 10.0
	var poly := PackedVector2Array([
		p1,
		p2,
		p2 + normal,
		p1 + normal,
	])
	draw_colored_polygon(poly, ramp_col)
	draw_line(p1, p2, ramp_col.lightened(0.3), 2.5)

	var steps := 8
	for s in range(1, steps):
		var sp := p1.lerp(p2, s / float(steps))
		draw_line(sp, sp + normal, ramp_col.darkened(0.3), 2.0)


func _draw_stone_ramp(start_sim: Vector2, end_sim: Vector2) -> void:
	var p1 := _sim_to_screen(start_sim)
	var p2 := _sim_to_screen(end_sim)
	var stone_col := Color("#5A655C")

	var normal := (p2 - p1).normalized().orthogonal() * 12.0
	var poly := PackedVector2Array([
		p1,
		p2,
		p2 + normal,
		p1 + normal,
	])
	draw_colored_polygon(poly, stone_col)
	draw_line(p1, p2, stone_col.lightened(0.35), 2.5)


func _draw_shelf() -> void:
	var frame_rect := Rect2(shelf_origin, shelf_size)
	draw_rect(frame_rect, COLOR_BORDER_WOOD, true)
	draw_rect(frame_rect, Color(0, 0, 0, 0.4), false, 1.5)

	var inner_rect := Rect2(shelf_origin + Vector2(2, 2), shelf_size - Vector2(4, 4))
	draw_rect(inner_rect, Color("#1E2320"), true)

	for i in range(SHELF_ITEMS.size()):
		var item: Dictionary = SHELF_ITEMS[i]
		var slot_rect := get_shelf_slot_rect(i)

		var is_hovered := (hovered_shelf_idx == i and not is_dragging_shelf_item and not is_dragging)
		var bg_col := Color("#353F36") if is_hovered else Color("#262D27")
		var border_col := Color("#EE9B00") if is_hovered else Color("#414E43")

		draw_rect(slot_rect, bg_col, true)
		draw_rect(slot_rect, border_col, false, 2.0 if is_hovered else 1.0)

		var icon_pos := slot_rect.get_center()
		_draw_shelf_item_shape(icon_pos, item["shape"], item["color"], 14.0)

	if hovered_shelf_idx >= 0 and hovered_shelf_idx < SHELF_ITEMS.size() and not is_dragging_shelf_item and not is_dragging:
		var item: Dictionary = SHELF_ITEMS[hovered_shelf_idx]
		var slot_rect := get_shelf_slot_rect(hovered_shelf_idx)
		var font: Font = ThemeDB.fallback_font
		var title_str: String = item["title"]
		var font_size := 11
		var text_size := font.get_string_size(title_str, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size)
		var pad := Vector2(6.0, 4.0)
		var tip_size := text_size + pad * 2.0
		var tip_pos := Vector2(slot_rect.position.x - tip_size.x - 6.0, slot_rect.get_center().y - tip_size.y * 0.5)
		draw_rect(Rect2(tip_pos, tip_size), Color(0.0, 0.0, 0.0, 0.6), true)
		draw_string(font, tip_pos + Vector2(pad.x, pad.y + text_size.y * 0.8), title_str, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, Color.WHITE)


func _draw_shelf_item_shape(pos: Vector2, shape: String, color_name: String, size: float) -> void:
	var col := COLOR_ENT_RED
	if color_name == "blue":
		col = COLOR_ENT_BLUE
	elif color_name == "green":
		col = COLOR_ENT_GREEN
	elif color_name == "yellow":
		col = COLOR_ENT_YELLOW

	draw_circle(pos + Vector2(0, size * 0.4), size * 0.7, Color(0, 0, 0, 0.3))

	if shape == "circle":
		_draw_glossy_berry(pos, size, col)
	elif shape == "square":
		_draw_wooden_block(pos, size, col)
	elif shape == "triangle":
		_draw_herb_sprig(pos, size, col)
	elif shape == "star":
		_draw_sparkle_star(pos, size, col)


func _draw_entity(ent: Dictionary) -> void:
	var eid: String = str(ent.get("id", ""))
	if eid == "nest":
		return

	var sim_pos := _get_ent_pos(ent)
	var screen_pos := _sim_to_screen(sim_pos)
	var shape: String = str(ent.get("shape", "circle"))
	var color_name: String = str(ent.get("color", "red"))
	var size: float = float(ent.get("size", 0.5)) * meter_to_pixels * 0.85

	var col := COLOR_ENT_RED
	if color_name == "blue":
		col = COLOR_ENT_BLUE
	elif color_name == "green":
		col = COLOR_ENT_GREEN
	elif color_name == "yellow":
		col = COLOR_ENT_YELLOW

	# Anchored surface drop shadow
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


func _draw_science_gaze_arcs() -> void:
	science_gaze_arc_drawn = false
	if not mochling_node or not is_instance_valid(mochling_node):
		return

	# Epistemic invariant: Science gaze arcs must be visible ONLY when Science mode
	# is explicitly active (never during ordinary play, never triggered by mouse hover)
	if not is_science_mode:
		return

	# Epistemic invariant: Science gaze arc represents the authoritative neural target ONLY.
	# Never fall back to caretaker pointing.
	var target_eid := ""
	if "attended_target_id" in mochling_node and mochling_node.attended_target_id != "":
		target_eid = mochling_node.attended_target_id

	if target_eid == "":
		return

	var target_sim := Vector2.ZERO
	var found := false
	for ent in entities_data:
		if str(ent.get("id", "")) == target_eid:
			target_sim = _get_ent_pos(ent)
			found = true
			break

	if not found:
		return

	science_gaze_arc_drawn = true

	var p_start := sim_to_screen(mochling_node.target_sim_pos) + Vector2(0, -14.0)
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

