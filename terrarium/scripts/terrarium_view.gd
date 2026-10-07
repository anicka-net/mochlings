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

# Caretaker Object Shelf
var shelf_origin := Vector2(1028.0, 70.0)
var shelf_size := Vector2(236.0, 480.0)
var hovered_shelf_idx: int = -1
var is_dragging_shelf_item: bool = false
var dragged_shelf_idx: int = -1
var shelf_drag_mouse_pos := Vector2.ZERO

const SHELF_ITEMS = [
	{
		"title": "Sweet Berry",
		"desc": "Nutritious Fruit",
		"kind": "food",
		"shape": "circle",
		"color": "red",
	},
	{
		"title": "Crisp Herb",
		"desc": "Fresh Greens",
		"kind": "food",
		"shape": "triangle",
		"color": "green",
	},
	{
		"title": "Wood Block",
		"desc": "Sturdy Obstacle",
		"kind": "obstacle",
		"shape": "square",
		"color": "yellow",
	},
	{
		"title": "Sparkle Star",
		"desc": "Playful Toy",
		"kind": "toy",
		"shape": "star",
		"color": "blue",
	}
]

# Deterministic Floor Decor (moss, pebbles, clover accents)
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
const COLOR_NEST_FIBER := Color("#CA6702")

# Entity visual colors
const COLOR_ENT_RED := Color("#E63946")
const COLOR_ENT_BLUE := Color("#457B9D")
const COLOR_ENT_GREEN := Color("#2A9D8F")
const COLOR_ENT_YELLOW := Color("#E9C46A")


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	if input_telemetry_label:
		input_telemetry_label.visible = false # Clean UI: hidden by default, toggled via F3
	_update_debug_hud()


func toggle_input_telemetry() -> void:
	if input_telemetry_label:
		input_telemetry_label.visible = not input_telemetry_label.visible


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F3:
			toggle_input_telemetry()
			return
	_handle_input_event(event)


func _gui_input(event: InputEvent) -> void:
	_handle_input_event(event)


func _handle_input_event(event: InputEvent) -> void:
	if not (event is InputEventMouse):
		return

	var mouse_event := event as InputEventMouse
	# Ignore clicks on top bar region (y < 48) unless actively dragging
	if mouse_event.position.y < 48.0 and not is_dragging and not is_caretaker_touching and not is_dragging_shelf_item:
		return

	if event is InputEventMouseMotion:
		shelf_drag_mouse_pos = mouse_event.position
		
		# Check if hovering over shelf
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
				# 1. Check if clicked on shelf item to spawn/drag
				var shelf_idx := _get_shelf_slot_at(btn_event.position)
				if shelf_idx >= 0:
					is_dragging_shelf_item = true
					dragged_shelf_idx = shelf_idx
					shelf_drag_mouse_pos = btn_event.position
					queue_redraw()
					return

				# 2. Check if clicked on an entity in the world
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

				# 3. Check if clicked on Mochling (to pet / touch)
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
				# 1. Handle shelf drop
				if is_dragging_shelf_item:
					if dragged_shelf_idx >= 0 and dragged_shelf_idx < SHELF_ITEMS.size():
						var drop_sim := screen_to_sim(btn_event.position)
						# Drop is valid if released inside terrarium habitat bounds
						if drop_sim.x >= 0.5 and drop_sim.x <= world_bounds.x - 0.5 and drop_sim.y >= 0.5 and drop_sim.y <= world_bounds.y - 0.5:
							var item_def: Dictionary = SHELF_ITEMS[dragged_shelf_idx]
							player_seq += 1
							last_sent_player_seq = player_seq
							command_requested.emit({
								"command": "spawn_object",
								"kind": item_def["kind"],
								"shape": item_def["shape"],
								"color": item_def["color"],
								"x": snapped(drop_sim.x, 0.05),
								"y": snapped(drop_sim.y, 0.05),
								"player_seq": player_seq,
							})
					is_dragging_shelf_item = false
					dragged_shelf_idx = -1
					queue_redraw()

				# 2. Handle object drag release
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

				# 3. Handle touch release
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


func _get_shelf_slot_at(pos: Vector2) -> int:
	if pos.x < shelf_origin.x or pos.x > (shelf_origin.x + shelf_size.x):
		return -1
	var slot_start_y := shelf_origin.y + 54.0
	for i in range(SHELF_ITEMS.size()):
		var slot_y := slot_start_y + i * 102.0
		if pos.y >= slot_y and pos.y <= slot_y + 90.0:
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
	input_telemetry_label.text = "Local: (%.2f, %.2f)m | Backend: (%.2f, %.2f)m | Seq: sent=%d ack=%d | Drag: %s | Touch: %s | Gesture: %s | Point: %s [F3 toggle]" % [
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
	draw_rect(border_rect, Color(0, 0, 0, 0.45), false, 3.0)

	# 2. Terrarium floor
	var floor_rect := Rect2(terrarium_origin, Vector2(habitat_w, habitat_h))
	draw_rect(floor_rect, COLOR_BG_FLOOR, true)
	draw_rect(floor_rect, COLOR_BORDER_INNER, false, 2.5)

	# 3. Deterministic Floor Decor: Moss patches
	for moss in MOSS_PATCHES:
		var moss_pos := _sim_to_screen(moss["sim"])
		_draw_ellipse(moss_pos, moss["rx"], moss["ry"], Color(0.24, 0.32, 0.22, 0.55))
		_draw_ellipse(moss_pos + Vector2(4, 2), moss["rx"] * 0.7, moss["ry"] * 0.65, Color(0.28, 0.38, 0.26, 0.40))

	# 4. Deterministic Floor Decor: Smooth pebbles
	for peb in FLOOR_PEBBLES:
		var peb_pos := _sim_to_screen(peb["sim"])
		var peb_r: float = peb["r"]
		var tone: float = peb["tone"]
		var peb_col := Color(0.48 * tone, 0.45 * tone, 0.40 * tone)
		draw_circle(peb_pos, peb_r, peb_col)
		draw_circle(peb_pos + Vector2(-peb_r * 0.25, -peb_r * 0.25), peb_r * 0.35, peb_col.lightened(0.35))

	# Subtle grid dots
	for gx in range(1, int(world_bounds.x)):
		for gy in range(1, int(world_bounds.y)):
			var dot_pos := _sim_to_screen(Vector2(gx, gy))
			draw_circle(dot_pos, 1.2, Color(1.0, 1.0, 1.0, 0.06))

	# 5. Cozy Nest Area
	var nest_screen := _sim_to_screen(nest_center)
	var nest_px_radius := nest_radius * meter_to_pixels

	# Outer shadow
	draw_circle(nest_screen + Vector2(0, 6), nest_px_radius + 4, Color(0.0, 0.0, 0.0, 0.25))
	# Outer braided straw rim
	draw_circle(nest_screen, nest_px_radius, COLOR_NEST_BASE)
	draw_arc(nest_screen, nest_px_radius, 0, TAU, 48, COLOR_NEST_RIM, 5.0)
	draw_arc(nest_screen, nest_px_radius - 6, 0, TAU, 48, COLOR_NEST_FIBER, 2.0)
	
	# Radial woven fiber lines
	for i in range(24):
		var theta := i * TAU / 24.0
		var p1 := nest_screen + Vector2(cos(theta), sin(theta)) * (nest_px_radius - 8.0)
		var p2 := nest_screen + Vector2(cos(theta + 0.1), sin(theta + 0.1)) * (nest_px_radius + 1.0)
		draw_line(p1, p2, COLOR_NEST_FIBER, 1.5)

	# Soft inner warm mat
	draw_circle(nest_screen, nest_px_radius * 0.72, COLOR_NEST_BASE.lerp(COLOR_BG_FLOOR, 0.18))
	draw_circle(nest_screen, nest_px_radius * 0.60, COLOR_NEST_BASE)

	# 6. Entities in Habitat
	for ent in entities_data:
		_draw_entity(ent)

	# 7. Caretaker Supplies Shelf
	_draw_shelf()

	# 8. Dragged shelf item ghost
	if is_dragging_shelf_item and dragged_shelf_idx >= 0 and dragged_shelf_idx < SHELF_ITEMS.size():
		var dragged_item: Dictionary = SHELF_ITEMS[dragged_shelf_idx]
		_draw_shelf_item_shape(shelf_drag_mouse_pos, dragged_item["shape"], dragged_item["color"], 22.0)
		draw_arc(shelf_drag_mouse_pos, 28.0, 0, TAU, 24, Color.WHITE, 2.0)

	# 9. Caretaker Hand Cursor / Pointing Beam
	var cursor_screen := _sim_to_screen(caretaker_cursor)
	_draw_caretaker_cursor(cursor_screen)


func _draw_shelf() -> void:
	# Outer shelf frame
	var frame_rect := Rect2(shelf_origin, shelf_size)
	draw_rect(frame_rect, COLOR_BORDER_WOOD, true)
	draw_rect(frame_rect, Color(0, 0, 0, 0.4), false, 2.5)

	# Inner background
	var inner_rect := Rect2(shelf_origin + Vector2(8, 8), shelf_size - Vector2(16, 16))
	draw_rect(inner_rect, Color("#1E2320"), true)

	# Header title banner
	var title_rect := Rect2(shelf_origin + Vector2(12, 12), Vector2(shelf_size.x - 24, 32))
	draw_rect(title_rect, Color("#2B332C"), true)
	draw_rect(title_rect, COLOR_BORDER_WOOD, false, 1.5)
	var font: Font = ThemeDB.fallback_font
	draw_string(font, shelf_origin + Vector2(28.0, 33.0), "🌱 Nursery Shelf", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color("#FFEAA7"))

	# Shelf Item Slots
	var slot_start_y := shelf_origin.y + 54.0
	for i in range(SHELF_ITEMS.size()):
		var item: Dictionary = SHELF_ITEMS[i]
		var slot_y := slot_start_y + i * 102.0
		var slot_rect := Rect2(shelf_origin.x + 12, slot_y, shelf_size.x - 24, 90.0)

		var is_hovered := (hovered_shelf_idx == i and not is_dragging_shelf_item)
		var bg_col := Color("#353F36") if is_hovered else Color("#262D27")
		var border_col := Color("#EE9B00") if is_hovered else Color("#414E43")

		draw_rect(slot_rect, bg_col, true)
		draw_rect(slot_rect, border_col, false, 2.0 if is_hovered else 1.0)

		# Slot icon shape
		var icon_pos := Vector2(shelf_origin.x + 44.0, slot_y + 45.0)
		_draw_shelf_item_shape(icon_pos, item["shape"], item["color"], 18.0)

		# Slot text labels
		draw_string(font, Vector2(shelf_origin.x + 76.0, slot_y + 40.0), item["title"], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color("#F8F9FA"))
		draw_string(font, Vector2(shelf_origin.x + 76.0, slot_y + 58.0), item["desc"], HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color("#A0AAB2"))

		# Drag hint chevron
		draw_circle(Vector2(shelf_origin.x + shelf_size.x - 26.0, slot_y + 45.0), 5.0, Color(1, 1, 1, 0.12))
		draw_line(Vector2(shelf_origin.x + shelf_size.x - 28.0, slot_y + 45.0), Vector2(shelf_origin.x + shelf_size.x - 24.0, slot_y + 45.0), Color(1, 1, 1, 0.4), 1.5)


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
		return # Nest is already drawn as habitat resting zone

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

	# Pointed / Attended Highlight
	if eid == pointed_entity_id:
		draw_arc(screen_pos, size + 10.0, 0, TAU, 32, Color("#F72585"), 3.5)

	# Held / Dragging Highlight
	if eid == held_entity_id:
		draw_arc(screen_pos, size + 7.0, 0, TAU, 32, Color.WHITE, 2.5)

	# Render polished cozy entity
	if shape == "circle":
		_draw_glossy_berry(screen_pos, size, col)
	elif shape == "square":
		_draw_wooden_block(screen_pos, size, col)
	elif shape == "triangle":
		_draw_herb_sprig(screen_pos, size, col)
	elif shape == "star":
		_draw_sparkle_star(screen_pos, size, col)


func _draw_glossy_berry(pos: Vector2, size: float, col: Color) -> void:
	# 1. Drop shadow
	draw_circle(pos + Vector2(0, size * 0.5), size * 0.85, Color(0, 0, 0, 0.28))
	# 2. Base berry
	draw_circle(pos, size, col.darkened(0.15))
	draw_circle(pos + Vector2(-size * 0.1, -size * 0.1), size * 0.88, col)
	# 3. Specular highlight
	_draw_ellipse(pos + Vector2(-size * 0.35, -size * 0.35), size * 0.40, size * 0.25, Color.WHITE.lerp(col, 0.4))
	draw_circle(pos + Vector2(-size * 0.38, -size * 0.38), size * 0.15, Color.WHITE)
	# 4. Tiny green stem / sepals at top
	var stem_col := Color("#588157")
	draw_line(pos + Vector2(0, -size * 0.8), pos + Vector2(3, -size * 1.3), stem_col, 2.0)
	var sepal := PackedVector2Array([
		pos + Vector2(-size * 0.3, -size * 0.85),
		pos + Vector2(0, -size * 0.70),
		pos + Vector2(size * 0.3, -size * 0.85),
	])
	draw_colored_polygon(sepal, stem_col)


func _draw_herb_sprig(pos: Vector2, size: float, col: Color) -> void:
	# 1. Drop shadow
	draw_circle(pos + Vector2(0, size * 0.5), size * 0.8, Color(0, 0, 0, 0.25))
	# 2. Center upright leaf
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
	# 3. Left and right secondary botanical lobes
	var lobe_l := PackedVector2Array([
		pos + Vector2(-size * 1.05, size * 0.3),
		pos + Vector2(-size * 0.4, -size * 0.3),
		pos + Vector2(0, size * 0.7),
	])
	var lobe_r := PackedVector2Array([
		pos + Vector2(size * 1.05, size * 0.3),
		pos + Vector2(size * 0.4, -size * 0.3),
		pos + Vector2(0, size * 0.7),
	])
	draw_colored_polygon(lobe_l, col.lightened(0.12))
	draw_colored_polygon(lobe_r, col.lightened(0.12))
	# Center vein line
	draw_line(pos + Vector2(0, size * 0.7), pos + Vector2(0, -size * 1.1), col.lightened(0.35), 1.5)


func _draw_wooden_block(pos: Vector2, size: float, col: Color) -> void:
	# 1. Drop shadow
	var sh_rect := Rect2(pos - Vector2(size * 0.9, size * 0.6), Vector2(size * 1.8, size * 1.8))
	draw_rect(sh_rect, Color(0, 0, 0, 0.25), true)
	# 2. Main rounded block
	var b_rect := Rect2(pos - Vector2(size, size), Vector2(size * 2, size * 2))
	draw_rect(b_rect, col, true)
	# 3. Bevel depth: dark bottom-right, light top-left
	draw_line(pos + Vector2(-size, size), pos + Vector2(size, size), col.darkened(0.35), 3.0)
	draw_line(pos + Vector2(size, -size), pos + Vector2(size, size), col.darkened(0.35), 3.0)
	draw_line(pos + Vector2(-size, -size), pos + Vector2(size, -size), col.lightened(0.4), 2.5)
	draw_line(pos + Vector2(-size, -size), pos + Vector2(-size, size), col.lightened(0.4), 2.5)
	# 4. Subtle woodgrain / chisel lines
	draw_line(pos + Vector2(-size * 0.6, -size * 0.2), pos + Vector2(size * 0.6, -size * 0.2), col.darkened(0.15), 1.2)
	draw_line(pos + Vector2(-size * 0.7, size * 0.3), pos + Vector2(size * 0.5, size * 0.3), col.darkened(0.15), 1.2)


func _draw_sparkle_star(pos: Vector2, size: float, col: Color) -> void:
	# 1. Drop shadow
	draw_circle(pos + Vector2(0, size * 0.4), size * 0.85, Color(0, 0, 0, 0.25))
	# 2. Outer star body with rounded arms
	var pts := PackedVector2Array()
	for i in range(10):
		var angle := -PI / 2.0 + i * PI / 5.0
		var r := size * 1.15 if i % 2 == 0 else size * 0.52
		pts.append(pos + Vector2(cos(angle) * r, sin(angle) * r))
	draw_colored_polygon(pts, col)
	# 3. Inner radial highlight
	var inner_pts := PackedVector2Array()
	for i in range(10):
		var angle := -PI / 2.0 + i * PI / 5.0
		var r := size * 0.75 if i % 2 == 0 else size * 0.32
		inner_pts.append(pos + Vector2(cos(angle) * r, sin(angle) * r))
	draw_colored_polygon(inner_pts, col.lightened(0.28))
	# 4. Center sparkle highlight
	draw_circle(pos, size * 0.22, Color.WHITE)
	draw_line(pos + Vector2(-size * 0.4, 0), pos + Vector2(size * 0.4, 0), Color.WHITE, 1.5)
	draw_line(pos + Vector2(0, -size * 0.4), pos + Vector2(0, size * 0.4), Color.WHITE, 1.5)


func _draw_caretaker_cursor(pos: Vector2) -> void:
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


func _draw_ellipse(center: Vector2, rx: float, ry: float, color: Color) -> void:
	var points := PackedVector2Array()
	var segs := 24
	for i in range(segs):
		var theta := i * TAU / segs
		points.append(center + Vector2(cos(theta) * rx, sin(theta) * ry))
	draw_colored_polygon(points, color)
