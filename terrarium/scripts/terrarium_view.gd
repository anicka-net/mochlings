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

var caretaker_cursor := Vector2(8.0, 6.0)
var is_caretaker_touching: bool = false
var pointed_entity_id: String = ""

# References
@onready var mochling_node: Node2D = $MochlingView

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
	if mochling_node:
		mochling_node.meter_to_pixels = meter_to_pixels


func _gui_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion:
		var sim_pos := _screen_to_sim(event.position)
		caretaker_cursor = sim_pos
		command_requested.emit({
			"command": "move_pointer",
			"x": snapped(sim_pos.x, 0.05),
			"y": snapped(sim_pos.y, 0.05),
		})

		if is_dragging and held_entity_id != "":
			var target_pos := sim_pos + drag_offset
			target_pos.x = clampf(target_pos.x, 0.5, world_bounds.x - 0.5)
			target_pos.y = clampf(target_pos.y, 0.5, world_bounds.y - 0.5)
			command_requested.emit({
				"command": "move_object",
				"entity_id": held_entity_id,
				"x": snapped(target_pos.x, 0.05),
				"y": snapped(target_pos.y, 0.05),
			})

	elif event is InputEventMouseButton:
		var sim_pos := _screen_to_sim(event.position)

		if event.button_index == MOUSE_BUTTON_LEFT:
			if event.pressed:
				# Check if clicked on an entity
				var clicked_ent := _find_entity_at(sim_pos)
				if clicked_ent:
					held_entity_id = str(clicked_ent.get("id", ""))
					is_dragging = true
					var ent_p := _get_ent_pos(clicked_ent)
					drag_offset = ent_p - sim_pos
					return

				# Check if clicked on Mochling (to pet / touch)
				if mochling_node:
					var dist_to_moch := sim_pos.distance_to(mochling_node.target_sim_pos)
					if dist_to_moch <= 1.2:
						is_caretaker_touching = true
						command_requested.emit({"command": "touch_mochling", "is_touching": true})
						return

			else:
				# Left mouse button released
				if is_dragging:
					is_dragging = false
					held_entity_id = ""

				if is_caretaker_touching:
					is_caretaker_touching = false
					command_requested.emit({"command": "touch_mochling", "is_touching": false})

		elif event.button_index == MOUSE_BUTTON_RIGHT and event.pressed:
			# Point caretaker hand at entity or clear point
			var pointed_ent := _find_entity_at(sim_pos)
			if pointed_ent:
				var pid: String = str(pointed_ent.get("id", ""))
				pointed_entity_id = pid
				command_requested.emit({"command": "point_at", "entity_id": pid})
			else:
				pointed_entity_id = ""
				command_requested.emit({"command": "point_at", "entity_id": ""})


func update_world_state(state: Dictionary) -> void:
	if state.has("bounds"):
		world_bounds = Vector2(float(state["bounds"].get("width", 16.0)), float(state["bounds"].get("height", 12.0)))

	if state.has("nest"):
		nest_center = Vector2(float(state["nest"].get("x", 2.5)), float(state["nest"].get("y", 2.5)))
		nest_radius = float(state["nest"].get("radius", 1.8))

	if state.has("entities"):
		entities_data = state["entities"]

	if state.has("player"):
		var p: Dictionary = state["player"]
		if p.has("cursor_pos"):
			caretaker_cursor = Vector2(float(p["cursor_pos"].get("x", 8.0)), float(p["cursor_pos"].get("y", 6.0)))
		is_caretaker_touching = bool(p.get("is_touching", false))
		pointed_entity_id = str(p.get("pointed_entity_id", ""))

	if state.has("mochling") and mochling_node:
		mochling_node.update_from_state(state["mochling"], is_caretaker_touching)

	queue_redraw()


func _sim_to_screen(p: Vector2) -> Vector2:
	return terrarium_origin + p * meter_to_pixels


func _screen_to_sim(p: Vector2) -> Vector2:
	return (p - terrarium_origin) / meter_to_pixels


func _get_ent_pos(ent: Dictionary) -> Vector2:
	var p: Dictionary = ent.get("position", {})
	return Vector2(float(p.get("x", 0.0)), float(p.get("y", 0.0)))


func _find_entity_at(sim_pos: Vector2, radius_thresh: float = 0.8) -> Dictionary:
	for ent in entities_data:
		var p := _get_ent_pos(ent)
		if sim_pos.distance_to(p) <= radius_thresh:
			return ent
	return {}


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
