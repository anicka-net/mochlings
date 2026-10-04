extends Control

signal command_requested(cmd: Dictionary)

@export var meter_to_pixels: float = 58.0
@export var terrarium_origin: Vector2 = Vector2(80.0, 70.0)

var world_bounds := Vector2(16.0, 12.0)
var nest_center := Vector2(2.5, 2.5)
var nest_radius := 1.8

var entities_data: Array = []
var held_entity_id: String = ""
var is_dragging: bool = false
var drag_offset := Vector2.ZERO
var pending_reconcile_entity_id: String = ""
var pending_reconcile_seq: int = 0

# Caretaker presence
var caretaker_cursor := Vector2(8.0, 6.0) # Local mouse in sim coords (never overwritten by server snapshots)
var is_caretaker_touching: bool = false
var pointed_entity_id: String = ""

# Backend acknowledged caretaker state
var backend_hand_pos := Vector2(8.0, 6.0)
var backend_gesture: String = "none"
var backend_touch_contact: bool = false
var backend_last_applied_seq: int = 0

# Command sequencing and confirmation
var player_seq: int = 0
var last_sent_player_seq: int = 0
var last_confirmed_player_seq: int = 0

# References
@onready var mochling_node: Node2D = $MochlingView
@onready var input_telemetry_label: Label = $InputTelemetryLabel if has_node("InputTelemetryLabel") else null

# Network throttling
var last_sent_pointer_pos := Vector2(-999.0, -999.0)
var last_pointer_send_time: float = 0.0
var last_sent_drag_pos := Vector2(-999.0, -999.0)
var last_drag_send_time: float = 0.0
const SEND_INTERVAL: float = 0.05 # 20 Hz command rate limit

# Visual color palette
const COLOR_BG_FLOOR := Color("#353F36") # soft mossy terrarium floor
const COLOR_BORDER_WOOD := Color("#5C4033") # cozy wooden rim
const COLOR_BORDER_INNER := Color("#232924")
const COLOR_NEST_BASE := Color("#E9D8A6") # warm straw / cozy cushion
const COLOR_NEST_RIM := Color("#EE9B00")

# Entity visual colors
const COLOR_ENT_RED := Color("#E63946")
const COLOR_ENT_BLUE := Color("#457B9D")
const COLOR_ENT_GREEN := Color("#2A9D8F")
const COLOR_ENT_YELLOW := Color("#E9C46A")


func _ready() -> void:
	# Set mouse_filter to IGNORE so all input passes cleanly to _unhandled_input
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	_update_debug_hud()


func _unhandled_input(event: InputEvent) -> void:
	_handle_input_event(event)


func _gui_input(event: InputEvent) -> void:
	_handle_input_event(event)


func _handle_input_event(event: InputEvent) -> void:
	if not (event is InputEventMouse):
		return

	var mouse_event := event as InputEventMouse
	# Ignore clicks on top bar region (y < 48) unless actively dragging or touching
	if mouse_event.position.y < 48.0 and not is_dragging and not is_caretaker_touching:
		return

	if event is InputEventMouseMotion:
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

			# Immediate local update for 60 FPS visual smoothness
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
		else:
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
				# Check if clicked on an entity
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

				# Check if clicked on Mochling (to pet / touch)
				if mochling_node and dist_to_moch <= 1.0:
					is_caretaker_touching = true
					mochling_node.set_touching(true)
					player_seq += 1
					last_sent_player_seq = player_seq
					command_requested.emit({
						"command": "touch_mochling",
						"is_touching": true,
						"player_seq": player_seq,
					})
					queue_redraw()
					_update_debug_hud()
					return

			else:
				# Left mouse button released
				if is_dragging:
					var target_pos := sim_pos + drag_offset
					target_pos.x = clampf(target_pos.x, 0.5, world_bounds.x - 0.5)
					target_pos.y = clampf(target_pos.y, 0.5, world_bounds.y - 0.5)
					if held_entity_id != "":
						player_seq += 1
						last_sent_player_seq = player_seq
						command_requested.emit({
							"command": "end_grab",
							"entity_id": held_entity_id,
							"x": snapped(target_pos.x, 0.05),
							"y": snapped(target_pos.y, 0.05),
							"player_seq": player_seq,
						})
						pending_reconcile_entity_id = held_entity_id
						pending_reconcile_seq = player_seq
					is_dragging = false
					held_entity_id = ""

				if is_caretaker_touching:
					is_caretaker_touching = false
					if mochling_node:
						mochling_node.set_touching(false)
					player_seq += 1
					last_sent_player_seq = player_seq
					command_requested.emit({
						"command": "touch_mochling",
						"is_touching": false,
						"player_seq": player_seq,
					})

				queue_redraw()
				_update_debug_hud()

		elif btn_event.button_index == MOUSE_BUTTON_RIGHT and btn_event.pressed:
			# Point caretaker hand at entity or clear point
			var pointed_ent := _find_entity_at(sim_pos, 0.9)
			player_seq += 1
			last_sent_player_seq = player_seq
			if pointed_ent != {}:
				var pid: String = str(pointed_ent.get("id", ""))
				pointed_entity_id = pid
				command_requested.emit({
					"command": "point_at",
					"entity_id": pid,
					"player_seq": player_seq,
				})
			else:
				pointed_entity_id = ""
				command_requested.emit({
					"command": "point_at",
					"entity_id": "",
					"player_seq": player_seq,
				})

			queue_redraw()
			_update_debug_hud()


func receive_player_ack(ack: Dictionary) -> void:
	var ack_seq: int = int(ack.get("last_applied_player_seq", 0))
	if ack_seq > last_confirmed_player_seq:
		last_confirmed_player_seq = ack_seq
	_update_debug_hud()


func update_world_state(state: Dictionary) -> void:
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
			# 1. Preserve local position during active drag
			if is_dragging and eid == held_entity_id:
				for local_ent in entities_data:
					if str(local_ent.get("id", "")) == eid:
						incoming[i]["position"] = local_ent["position"]
						break
			# 2. Preserve local position until backend acknowledges end_grab
			elif eid == pending_reconcile_entity_id:
				if incoming_seq < pending_reconcile_seq:
					for local_ent in entities_data:
						if str(local_ent.get("id", "")) == eid:
							incoming[i]["position"] = local_ent["position"]
							break
				else:
					pending_reconcile_entity_id = "" # Acknowledged and reconciled!
		entities_data = incoming

	if state.has("player"):
		var p: Dictionary = state["player"]
		if p.has("cursor_pos"):
			backend_hand_pos = Vector2(float(p["cursor_pos"].get("x", 8.0)), float(p["cursor_pos"].get("y", 6.0)))
		backend_touch_contact = bool(p.get("touch_contact", p.get("is_touching", false)))
		backend_gesture = str(p.get("gesture", "none"))

		# Reconcile pointed entity when backend is caught up
		if incoming_seq >= last_sent_player_seq:
			var raw_pointed = p.get("pointed_entity_id")
			if raw_pointed == null or str(raw_pointed) == "<null>" or str(raw_pointed) == "":
				pointed_entity_id = ""
			else:
				pointed_entity_id = str(raw_pointed)

	if state.has("mochling") and mochling_node:
		mochling_node.update_from_state(state["mochling"], is_caretaker_touching)

	queue_redraw()
	_update_debug_hud()


# Unified world <-> screen coordinate transforms (single source of truth)
func sim_to_screen(p: Vector2) -> Vector2:
	return terrarium_origin + p * meter_to_pixels


func screen_to_sim(p: Vector2) -> Vector2:
	return (p - terrarium_origin) / meter_to_pixels


func _sim_to_screen(p: Vector2) -> Vector2:
	return sim_to_screen(p)


func _screen_to_sim(p: Vector2) -> Vector2:
	return screen_to_sim(p)


func _get_ent_pos(ent: Dictionary) -> Vector2:
	var p: Dictionary = ent.get("position", {})
	return Vector2(float(p.get("x", 0.0)), float(p.get("y", 0.0)))


func _find_entity_at(sim_pos: Vector2, radius_thresh: float = 0.9) -> Dictionary:
	var best_ent: Dictionary = {}
	var best_dist: float = radius_thresh
	for ent in entities_data:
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
	input_telemetry_label.text = "Local: (%.2f, %.2f)m | Backend: (%.2f, %.2f)m | Seq: sent=%d ack=%d | Drag: %s | Touch: %s | Gesture: %s | Point: %s" % [
		caretaker_cursor.x, caretaker_cursor.y,
		backend_hand_pos.x, backend_hand_pos.y,
		last_sent_player_seq, last_confirmed_player_seq,
		drag_text, touch_text, backend_gesture, point_text
	]


func _draw() -> void:
	var habitat_w := world_bounds.x * meter_to_pixels
	var habitat_h := world_bounds.y * meter_to_pixels

	# 1. Outer wooden frame
	var border_rect := Rect2(terrarium_origin - Vector2(14, 14), Vector2(habitat_w + 28, habitat_h + 28))
	draw_rect(border_rect, COLOR_BORDER_WOOD, true)
	draw_rect(border_rect, Color(0, 0, 0, 0.4), false, 3.0)

	# 2. Terrarium floor
	var floor_rect := Rect2(terrarium_origin, Vector2(habitat_w, habitat_h))
	draw_rect(floor_rect, COLOR_BG_FLOOR, true)
	draw_rect(floor_rect, COLOR_BORDER_INNER, false, 2.0)

	# Subtle floor grid dots / pebbles
	for gx in range(1, int(world_bounds.x)):
		for gy in range(1, int(world_bounds.y)):
			var dot_pos := _sim_to_screen(Vector2(gx, gy))
			draw_circle(dot_pos, 1.5, Color(1.0, 1.0, 1.0, 0.08))

	# 3. Cozy Nest Area
	var nest_screen := _sim_to_screen(nest_center)
	var nest_px_radius := nest_radius * meter_to_pixels
	draw_circle(nest_screen, nest_px_radius, COLOR_NEST_BASE)
	draw_arc(nest_screen, nest_px_radius, 0, TAU, 36, COLOR_NEST_RIM, 4.0)
	draw_circle(nest_screen, nest_px_radius * 0.75, COLOR_NEST_BASE.lerp(COLOR_BG_FLOOR, 0.15))

	# 4. Entities
	for ent in entities_data:
		_draw_entity(ent)

	# 5. Caretaker Hand Cursor / Pointing Beam
	var cursor_screen := _sim_to_screen(caretaker_cursor)
	_draw_caretaker_cursor(cursor_screen)


func _draw_entity(ent: Dictionary) -> void:
	var sim_pos := _get_ent_pos(ent)
	var screen_pos := _sim_to_screen(sim_pos)
	var shape: String = str(ent.get("shape", "circle"))
	var color_name: String = str(ent.get("color", "red"))
	var eid: String = str(ent.get("id", ""))
	var size: float = float(ent.get("size", 0.5)) * meter_to_pixels * 0.85

	var col := COLOR_ENT_RED
	if color_name == "blue":
		col = COLOR_ENT_BLUE
	elif color_name == "green":
		col = COLOR_ENT_GREEN
	elif color_name == "yellow":
		col = COLOR_ENT_YELLOW

	# Shadow
	draw_circle(screen_pos + Vector2(0, size * 0.6), size * 0.8, Color(0, 0, 0, 0.25))

	# Pointed / Attended Highlight
	if eid == pointed_entity_id:
		draw_arc(screen_pos, size + 8.0, 0, TAU, 28, Color("#F72585"), 3.0)

	# Held / Dragging Highlight
	if eid == held_entity_id:
		draw_arc(screen_pos, size + 5.0, 0, TAU, 28, Color.WHITE, 2.5)

	# Draw entity shape
	if shape == "circle":
		draw_circle(screen_pos, size, col)
		draw_circle(screen_pos + Vector2(-size * 0.25, -size * 0.25), size * 0.35, col.lightened(0.35))
	elif shape == "square":
		var s_rect := Rect2(screen_pos - Vector2(size, size), Vector2(size * 2, size * 2))
		draw_rect(s_rect, col, true)
		draw_rect(s_rect, col.darkened(0.2), false, 2.0)
	elif shape == "triangle":
		var tri := PackedVector2Array([
			screen_pos + Vector2(0, -size * 1.15),
			screen_pos + Vector2(size * 1.1, size * 0.85),
			screen_pos + Vector2(-size * 1.1, size * 0.85),
		])
		draw_colored_polygon(tri, col)
	elif shape == "star":
		var pts := PackedVector2Array()
		for i in range(10):
			var angle := -PI / 2.0 + i * PI / 5.0
			var r := size * 1.1 if i % 2 == 0 else size * 0.45
			pts.append(screen_pos + Vector2(cos(angle) * r, sin(angle) * r))
		draw_colored_polygon(pts, col)


func _draw_caretaker_cursor(pos: Vector2) -> void:
	# Caretaker hand representation: soft glowing circle with interaction feedback
	var glow_col := Color(1.0, 0.9, 0.6, 0.35)
	if is_caretaker_touching:
		glow_col = Color(1.0, 0.4, 0.6, 0.55)

	draw_circle(pos, 16.0, glow_col)
	draw_circle(pos, 7.0, Color.WHITE)
	draw_arc(pos, 11.0, 0, TAU, 24, Color(1.0, 0.85, 0.4, 0.8), 2.0)

	# If pointing at entity, draw subtle guideline
	if pointed_entity_id != "":
		for ent in entities_data:
			if str(ent.get("id", "")) == pointed_entity_id:
				var ent_pos := _sim_to_screen(_get_ent_pos(ent))
				draw_line(pos, ent_pos, Color(1.0, 0.85, 0.4, 0.45), 1.5)
				break
