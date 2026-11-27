extends Node2D

# WS-D: world-space causal contraption renderer + opt-in build-mode input.
#
# Renders the authoritative device graph exactly as the backend reports it in
# WorldState.devices (mochi/terrarium/devices.py::DeviceGraph.view): pressure
# plates with an occupancy glow and a trigger ring, berry dispensers with
# visible stock pips and a cooldown arc, and curved signal wires that pulse
# bright gold when a recent audit event says a signal actually propagated.
# Device state is player-visible world state only and NEVER a neural input.
#
# Build-mode pointer handling is strictly opt-in: with build_mode_active ==
# false this node consumes ZERO input events, so ordinary caretaker dragging,
# petting and pointing are untouched. Every edit is emitted as the exact typed
# command payload validated by mochi/terrarium/protocol.py.

signal command_requested(cmd: Dictionary)
signal status_message(message: String)

# Typed handle on the owning TerrariumView (provides sim_to_screen,
# screen_to_sim, world_bounds, the shelf rect and the biome strip).
const TerrariumViewScript := preload("res://scripts/terrarium_view.gd")

const PLATE_KIND := "pressure_plate"
const DISPENSER_KIND := "berry_dispenser"

const TOOL_PLACE_PLATE := "place_plate"
const TOOL_PLACE_DISPENSER := "place_dispenser"
const TOOL_WIRE := "wire"
const TOOL_MOVE := "move"
const TOOL_TEST := "test"
const TOOL_REMOVE := "remove"

const PICK_RADIUS_M := 0.9
const WIRE_MIDPOINT_PICK_M := 0.6
const PULSE_SEC := 0.9
const MAX_TRACKED_EVENTS := 256

# Cozy instrument palette shared with the rest of the client chrome.
const PLATE_BASE := Color("#3D443D")
const PLATE_BRASS := Color("#8C7A4B")
const PLATE_ACTIVE := Color("#E9C46A")
const PLATE_GLOW := Color("#2A9D8F")
const WOOD_BODY := Color("#6E4F35")
const BERRY_RED := Color("#E63946")
const PIP_EMPTY := Color("#26261F")
const WIRE_IDLE := Color("#C98B5A")
const WIRE_GOLD := Color("#FFD75E")
const GHOST_ALPHA := 0.45
const GHOST_INVALID := Color("#E76F51")

var build_mode_active: bool = false
var active_tool: String = ""
# Test observability: whether the last received input event was consumed.
var last_input_consumed: bool = false

var _devices: Dictionary = {}
var _links: Array = []
var _sim_clock: float = 0.0
var _cursor_sim := Vector2.ZERO
var _cursor_seen: bool = false
var _wire_source_id: String = ""
var _move_device_id: String = ""
var _anim_time: float = 0.0
var _plate_pulse_age: Dictionary = {}
var _link_pulse_age: Dictionary = {}
var _seen_event_keys: Dictionary = {}


func _process(delta: float) -> void:
	_anim_time += delta
	var animating := not _plate_pulse_age.is_empty() or not _link_pulse_age.is_empty()
	if animating:
		_age_pulses(_plate_pulse_age, delta)
		_age_pulses(_link_pulse_age, delta)
	if animating or (build_mode_active and _cursor_seen):
		queue_redraw()


func _age_pulses(ages: Dictionary, delta: float) -> void:
	for key in ages.keys():
		var age := float(ages[key]) + delta
		if age >= PULSE_SEC:
			ages.erase(key)
		else:
			ages[key] = age


# --- Authoritative state (player-visible view, never a neural input) --------

func update_devices_state(devices_view: Variant) -> void:
	_devices.clear()
	_links.clear()
	_sim_clock = 0.0
	if devices_view is Dictionary:
		var view := devices_view as Dictionary
		var raw_devices = view.get("devices", [])
		if raw_devices is Array:
			for raw in raw_devices:
				if raw is Dictionary and (raw as Dictionary).has("id"):
					var dict := raw as Dictionary
					_devices[str(dict["id"])] = dict.duplicate()
		var raw_links = view.get("links", [])
		if raw_links is Array:
			for raw in raw_links:
				if raw is Dictionary:
					_links.append((raw as Dictionary).duplicate())
		_sim_clock = float(view.get("sim_clock", 0.0))
		_process_recent_events(view.get("recent_events", []))
	queue_redraw()


func _process_recent_events(events: Variant) -> void:
	if not (events is Array):
		return
	for raw in events:
		if not (raw is Dictionary):
			continue
		var event := raw as Dictionary
		var event_kind := str(event.get("event", ""))
		var device_id := str(event.get("device_id", ""))
		if event_kind.is_empty() or device_id.is_empty():
			continue
		var signature := "%s|%s|%s|%s" % [event_kind, device_id,
			str(event.get("sim_clock", "")), str(event.get("tick", ""))]
		if _seen_event_keys.has(signature):
			continue
		if _seen_event_keys.size() >= MAX_TRACKED_EVENTS:
			_seen_event_keys.clear()
		_seen_event_keys[signature] = true
		if event_kind == "plate_rising_edge":
			_plate_pulse_age[device_id] = 0.0
			for link in _links:
				if str(link.get("source_id", "")) == device_id:
					_link_pulse_age[str(link.get("id", ""))] = 0.0
		elif event_kind == "dispense" and str(event.get("status", "")) == "dispensed":
			for link in _links:
				if str(link.get("target_id", "")) == device_id:
					_link_pulse_age[str(link.get("id", ""))] = 0.0


# --- Build mode ---------------------------------------------------------------

func set_build_active(active: bool) -> void:
	build_mode_active = active
	if not active:
		active_tool = ""
		_wire_source_id = ""
		_move_device_id = ""
	queue_redraw()


func set_tool(tool: String) -> void:
	active_tool = tool
	_wire_source_id = ""
	_move_device_id = ""
	queue_redraw()


func cancel_selection() -> void:
	_wire_source_id = ""
	_move_device_id = ""
	queue_redraw()


# --- Input (strictly opt-in) --------------------------------------------------

func _unhandled_input(event: InputEvent) -> void:
	last_input_consumed = false
	if not build_mode_active:
		return
	var consumed := _handle_build_input(event)
	last_input_consumed = consumed
	if consumed:
		var viewport := get_viewport()
		if viewport != null:
			viewport.set_input_as_handled()


func _handle_build_input(event: InputEvent) -> bool:
	var view := _parent_view()
	if view == null:
		return false
	if event is InputEventMouseMotion:
		_cursor_sim = view.screen_to_sim((event as InputEventMouseMotion).position)
		_cursor_seen = true
		return false
	if event is InputEventMouseButton and event.pressed:
		var button := event as InputEventMouseButton
		if button.button_index == MOUSE_BUTTON_RIGHT:
			return _cancel_selection()
		if button.button_index != MOUSE_BUTTON_LEFT:
			return false
		# Clicks over any blocking UI panel belong to that panel.
		if _is_point_over_blocking_ui(button.position):
			return false
		_cursor_sim = view.screen_to_sim(button.position)
		_cursor_seen = true
		if active_tool.is_empty():
			# No build tool selected: ordinary play keeps working with the
			# Build toolbar open.
			return false
		return _apply_tool_click(_cursor_sim)
	if event is InputEventKey and event.pressed and not event.echo:
		if (event as InputEventKey).keycode == KEY_ESCAPE:
			return _cancel_selection()
	return false


func _cancel_selection() -> bool:
	var had_selection := not _wire_source_id.is_empty() or not _move_device_id.is_empty()
	_wire_source_id = ""
	_move_device_id = ""
	queue_redraw()
	return had_selection


func _apply_tool_click(sim_pos: Vector2) -> bool:
	match active_tool:
		TOOL_PLACE_PLATE:
			return _click_place(PLATE_KIND, sim_pos)
		TOOL_PLACE_DISPENSER:
			return _click_place(DISPENSER_KIND, sim_pos)
		TOOL_WIRE:
			return _click_wire(sim_pos)
		TOOL_MOVE:
			return _click_move(sim_pos)
		TOOL_TEST:
			return _click_test(sim_pos)
		TOOL_REMOVE:
			return _click_remove(sim_pos)
	return false


func _click_place(kind: String, sim_pos: Vector2) -> bool:
	if not _placement_valid(sim_pos):
		status_message.emit("That spot is outside the habitat")
		return true
	command_requested.emit({
		"command": "place_device",
		"kind": kind,
		"x": sim_pos.x,
		"y": sim_pos.y,
	})
	return true


func _click_wire(sim_pos: Vector2) -> bool:
	var picked := _pick_device(sim_pos)
	if _wire_source_id.is_empty():
		if not picked.is_empty() and str(picked.get("kind", "")) == PLATE_KIND:
			_wire_source_id = str(picked["id"])
			status_message.emit("Plate selected: now click a Berry Dispenser to wire it")
		else:
			status_message.emit("Click a Pressure Plate first, then a Berry Dispenser")
		queue_redraw()
		return true
	var source_id := _wire_source_id
	_wire_source_id = ""
	if picked.is_empty() or str(picked.get("kind", "")) != DISPENSER_KIND:
		status_message.emit("Wire targets must be Berry Dispensers")
		queue_redraw()
		return true
	var target_id := str(picked["id"])
	if _has_link(source_id, target_id):
		# Clicking an already-wired pair unlinks it.
		command_requested.emit({
			"command": "disconnect_devices",
			"source_id": source_id,
			"target_id": target_id,
		})
	else:
		command_requested.emit({
			"command": "connect_devices",
			"source_id": source_id,
			"target_id": target_id,
		})
	queue_redraw()
	return true


func _click_move(sim_pos: Vector2) -> bool:
	var picked := _pick_device(sim_pos)
	if _move_device_id.is_empty():
		if picked.is_empty():
			status_message.emit("Click a device to pick it up")
			return true
		_move_device_id = str(picked["id"])
		queue_redraw()
		return true
	var device_id := _move_device_id
	_move_device_id = ""
	if not _placement_valid(sim_pos):
		status_message.emit("That spot is outside the habitat")
		queue_redraw()
		return true
	command_requested.emit({
		"command": "move_device",
		"device_id": device_id,
		"x": sim_pos.x,
		"y": sim_pos.y,
	})
	queue_redraw()
	return true


func _click_test(sim_pos: Vector2) -> bool:
	var picked := _pick_device(sim_pos)
	if picked.is_empty():
		status_message.emit("Click a device to test its signal")
		return true
	command_requested.emit({"command": "test_device", "device_id": str(picked["id"])})
	return true


func _click_remove(sim_pos: Vector2) -> bool:
	var picked := _pick_device(sim_pos)
	if not picked.is_empty():
		command_requested.emit({"command": "remove_device", "device_id": str(picked["id"])})
		return true
	var link_id := _pick_wire_midpoint(sim_pos)
	if not link_id.is_empty():
		command_requested.emit({"command": "disconnect_devices", "link_id": link_id})
		return true
	status_message.emit("Click a device to remove it, or a wire to unlink it")
	return true


# --- Picking helpers ------------------------------------------------------------

func _pick_device(sim_pos: Vector2) -> Dictionary:
	var best: Dictionary = {}
	var best_dist := PICK_RADIUS_M
	for device in _devices.values():
		var pos := Vector2(float(device.get("x", 0.0)), float(device.get("y", 0.0)))
		var dist := sim_pos.distance_to(pos)
		if dist < best_dist:
			best_dist = dist
			best = device
	return best


func _pick_wire_midpoint(sim_pos: Vector2) -> String:
	for link in _links:
		var midpoint: Variant = _wire_midpoint_sim(link)
		if midpoint is Vector2 and sim_pos.distance_to(midpoint) <= WIRE_MIDPOINT_PICK_M:
			return str(link.get("id", ""))
	return ""


func _has_link(source_id: String, target_id: String) -> bool:
	for link in _links:
		if str(link.get("source_id", "")) == source_id \
				and str(link.get("target_id", "")) == target_id:
			return true
	return false


func _placement_valid(sim_pos: Vector2) -> bool:
	var view := _parent_view()
	if view == null:
		return false
	var bounds: Vector2 = view.world_bounds
	return sim_pos.x >= 0.5 and sim_pos.x <= bounds.x - 0.5 \
		and sim_pos.y >= 0.5 and sim_pos.y <= bounds.y - 0.5


# --- Blocking UI detection -------------------------------------------------------

func _is_point_over_blocking_ui(screen_pos: Vector2) -> bool:
	var view := _parent_view()
	if view == null:
		return false
	var main_node := view.get_parent()
	if main_node == null:
		return false
	# Panels docked directly on Main (CareCard, FamilyUI, HandFeed, notebook,
	# control lab, science overlays, the build toolbar itself, ...). Only
	# controls that actually capture the mouse block build clicks.
	for child in main_node.get_children():
		if child is Control and child != view and not (child is Window):
			var ctrl := child as Control
			if ctrl.visible and ctrl.mouse_filter != Control.MOUSE_FILTER_IGNORE:
				if ctrl.get_global_rect().has_point(screen_pos):
					return true
	# TopBar, ConversationBar, Talk toggle and every other UIController chrome.
	var ui_controller = main_node.get_node_or_null("UIController")
	if ui_controller != null:
		for child in ui_controller.get_children():
			if child is Control and child.visible \
					and child.mouse_filter != Control.MOUSE_FILTER_IGNORE:
				if (child as Control).get_global_rect().has_point(screen_pos):
					return true
	# World-anchored panels: the caretaker supplies shelf, the garden panel,
	# the explanation card and the biome quick-jump strip.
	if Rect2(view.shelf_origin, view.shelf_size).has_point(screen_pos):
		return true
	var strip := view.get_biome_strip_rect()
	if strip.has_area() and strip.has_point(screen_pos):
		return true
	for child in view.get_children():
		if child is Control and child.visible and child != self \
				and child.mouse_filter != Control.MOUSE_FILTER_IGNORE:
			if (child as Control).get_global_rect().has_point(screen_pos):
				return true
	return false


# --- Drawing ---------------------------------------------------------------------

func _draw() -> void:
	for link in _links:
		_draw_wire(link)
	for device in _devices.values():
		var center := _device_screen_pos(device)
		if str(device.get("kind", "")) == PLATE_KIND:
			_draw_plate(device, center)
		else:
			_draw_dispenser(device, center)
	_draw_build_preview()


func _draw_plate(device: Dictionary, center: Vector2, alpha: float = 1.0) -> void:
	var mp := _meter_scale()
	var active := bool(device.get("active", false))
	var fill := PLATE_ACTIVE if active else PLATE_BASE
	if active:
		draw_circle(center, 0.85 * mp,
			Color(PLATE_GLOW.r, PLATE_GLOW.g, PLATE_GLOW.b, 0.20 * alpha))
	var pts := _rounded_poly(center, Vector2(1.3, 0.32) * mp, 0.10 * mp)
	draw_colored_polygon(pts, Color(fill.r, fill.g, fill.b, alpha))
	draw_polyline(_closed(pts),
		Color(PLATE_BRASS.r, PLATE_BRASS.g, PLATE_BRASS.b, 0.9 * alpha), 1.5)
	var age := float(_plate_pulse_age.get(str(device.get("id", "")), -1.0))
	if age >= 0.0:
		var progress := clampf(age / PULSE_SEC, 0.0, 1.0)
		draw_arc(center, (0.55 + 1.05 * progress) * mp, 0.0, TAU, 28,
			Color(PLATE_ACTIVE.r, PLATE_ACTIVE.g, PLATE_ACTIVE.b,
				(1.0 - progress) * 0.7 * alpha), 2.0)


func _draw_dispenser(device: Dictionary, base: Vector2, alpha: float = 1.0) -> void:
	var mp := _meter_scale()
	var center := base - Vector2(0.0, 0.45 * mp)
	var size := Vector2(1.05, 0.9) * mp
	var pts := _rounded_poly(center, size, 0.12 * mp)
	draw_colored_polygon(pts, Color(WOOD_BODY.r, WOOD_BODY.g, WOOD_BODY.b, alpha))
	draw_polyline(_closed(pts),
		Color(PLATE_BRASS.r, PLATE_BRASS.g, PLATE_BRASS.b, 0.9 * alpha), 1.5)
	# Brass band across the hopper.
	draw_rect(Rect2(center.x - size.x * 0.5, center.y - 0.16 * mp, size.x, 0.07 * mp),
		Color(PLATE_BRASS.r, PLATE_BRASS.g, PLATE_BRASS.b, 0.55 * alpha))
	# Berry emblem with a cooldown arc while the dispenser is not ready.
	var emblem := center - Vector2(0.0, 0.12 * mp)
	draw_circle(emblem, 0.16 * mp, Color(BERRY_RED.r, BERRY_RED.g, BERRY_RED.b, alpha))
	var next_ready := float(device.get("next_ready_sim", 0.0))
	var cooldown_s := maxf(float(device.get("cooldown_s", 6.0)), 0.001)
	var remaining := clampf((next_ready - _sim_clock) / cooldown_s, 0.0, 1.0)
	if remaining > 0.001:
		draw_arc(emblem, 0.26 * mp, -PI * 0.5, -PI * 0.5 + TAU * remaining, 24,
			Color(1.0, 0.82, 0.42, 0.85 * alpha), 2.0)
	# Visible stock pips: stock / max_stock.
	var stock := int(device.get("stock", 0))
	var max_stock := int(device.get("max_stock", 0))
	var pip_count := clampi(max_stock, 0, 10)
	if pip_count > 0:
		var pip_r := 0.055 * mp
		var spacing := 0.13 * mp
		var row_y := center.y + 0.22 * mp
		var start_x := center.x - spacing * float(pip_count - 1) * 0.5
		for i in range(pip_count):
			var pip := BERRY_RED if i < stock else PIP_EMPTY
			draw_circle(Vector2(start_x + spacing * float(i), row_y), pip_r,
				Color(pip.r, pip.g, pip.b, alpha if i < stock else 0.7 * alpha))


func _draw_wire(link: Dictionary) -> void:
	var pts := _wire_points(link)
	if pts.is_empty():
		return
	var pulsing := _link_pulse_age.has(str(link.get("id", "")))
	if pulsing:
		var progress := clampf(float(_link_pulse_age[str(link.get("id", ""))]) / PULSE_SEC, 0.0, 1.0)
		draw_polyline(pts, Color(WIRE_GOLD.r, WIRE_GOLD.g, WIRE_GOLD.b, 0.25), 7.0)
		draw_polyline(pts, WIRE_GOLD, 2.5)
		# Traveling signal dot from source to target.
		var idx := clampi(int(round(progress * float(pts.size() - 1))), 0, pts.size() - 1)
		draw_circle(pts[idx], 5.0, Color(1.0, 0.92, 0.55, 0.85))
	else:
		draw_polyline(pts, Color(WIRE_IDLE.r, WIRE_IDLE.g, WIRE_IDLE.b, 0.75), 2.5)
	# Small directional dot near the target end.
	if pts.size() >= 3:
		var dot_color := WIRE_GOLD if pulsing else Color(WIRE_IDLE.r, WIRE_IDLE.g, WIRE_IDLE.b, 0.95)
		draw_circle(pts[pts.size() - 3], 2.6, dot_color)


func _draw_build_preview() -> void:
	if not build_mode_active or not _cursor_seen:
		return
	var view := _parent_view()
	if view == null:
		return
	var center := view.sim_to_screen(_cursor_sim)
	var mp := _meter_scale()
	match active_tool:
		TOOL_PLACE_PLATE:
			_draw_plate({}, center, GHOST_ALPHA)
			if not _placement_valid(_cursor_sim):
				draw_arc(center, 0.55 * mp, 0.0, TAU, 24, GHOST_INVALID, 2.0)
		TOOL_PLACE_DISPENSER:
			_draw_dispenser({}, center, GHOST_ALPHA)
			if not _placement_valid(_cursor_sim):
				draw_arc(center, 0.55 * mp, 0.0, TAU, 24, GHOST_INVALID, 2.0)
		TOOL_WIRE:
			if not _wire_source_id.is_empty():
				var source: Dictionary = _devices.get(_wire_source_id, {})
				if not source.is_empty():
					var p0 := _device_screen_pos(source)
					var control := _wire_control_point(p0, center)
					var pts := PackedVector2Array()
					for i in range(23):
						pts.append(p0.bezier_interpolate(control, control, center, float(i) / 22.0))
					draw_polyline(pts, Color(WIRE_GOLD.r, WIRE_GOLD.g, WIRE_GOLD.b, 0.4), 2.0)
					draw_arc(p0, 0.5 * mp, 0.0, TAU, 24, WIRE_GOLD, 2.0)
		TOOL_MOVE:
			if not _move_device_id.is_empty():
				var device: Dictionary = _devices.get(_move_device_id, {})
				if not device.is_empty():
					var origin := _device_screen_pos(device)
					draw_arc(origin, 0.5 * mp, 0.0, TAU, 24,
						Color(WIRE_IDLE.r, WIRE_IDLE.g, WIRE_IDLE.b, 0.6), 1.5)
					if str(device.get("kind", "")) == PLATE_KIND:
						_draw_plate(device, center, GHOST_ALPHA)
					else:
						_draw_dispenser(device, center, GHOST_ALPHA)
		TOOL_TEST, TOOL_REMOVE:
			var picked := _pick_device(_cursor_sim)
			if not picked.is_empty():
				var ring := PLATE_GLOW if active_tool == TOOL_TEST else GHOST_INVALID
				draw_arc(_device_screen_pos(picked), 0.5 * mp, 0.0, TAU, 24, ring, 2.0)
			elif active_tool == TOOL_REMOVE:
				var link_id := _pick_wire_midpoint(_cursor_sim)
				if not link_id.is_empty():
					var midpoint: Variant = _wire_midpoint_screen(link_id)
					if midpoint is Vector2:
						draw_circle(midpoint, 5.0, Color(GHOST_INVALID.r, GHOST_INVALID.g, GHOST_INVALID.b, 0.8))


# --- Geometry helpers ---------------------------------------------------------------

func _parent_view() -> TerrariumViewScript:
	var parent := get_parent()
	if parent is TerrariumViewScript:
		return parent
	return null


func _meter_scale() -> float:
	var view := _parent_view()
	if view != null:
		return float(view.meter_to_pixels)
	return 58.0


func _device_screen_pos(device: Dictionary) -> Vector2:
	var view := _parent_view()
	var sim := Vector2(float(device.get("x", 0.0)), float(device.get("y", 0.0)))
	if view != null:
		return view.sim_to_screen(sim)
	return sim


# Test-facing anchor check: the drawn center of a device in screen space.
func get_device_screen_center(device_id: String) -> Vector2:
	var device: Dictionary = _devices.get(device_id, {})
	return _device_screen_pos(device)


func _wire_points(link: Dictionary) -> PackedVector2Array:
	var source: Dictionary = _devices.get(str(link.get("source_id", "")), {})
	var target: Dictionary = _devices.get(str(link.get("target_id", "")), {})
	if source.is_empty() or target.is_empty():
		return PackedVector2Array()
	var p0 := _device_screen_pos(source)
	var p2 := _device_screen_pos(target)
	var control := _wire_control_point(p0, p2)
	var pts := PackedVector2Array()
	for i in range(23):
		pts.append(p0.bezier_interpolate(control, control, p2, float(i) / 22.0))
	return pts


func _wire_control_point(p0: Vector2, p2: Vector2) -> Vector2:
	var mid := (p0 + p2) * 0.5
	var dir := p2 - p0
	var length := dir.length()
	if length < 0.001:
		return mid
	var perp := Vector2(-dir.y, dir.x).normalized()
	if perp.y > 0.0:
		perp = -perp
	return mid + perp * length * 0.22


func _wire_midpoint_sim(link: Dictionary) -> Variant:
	var source: Dictionary = _devices.get(str(link.get("source_id", "")), {})
	var target: Dictionary = _devices.get(str(link.get("target_id", "")), {})
	if source.is_empty() or target.is_empty():
		return null
	var p0 := Vector2(float(source.get("x", 0.0)), float(source.get("y", 0.0)))
	var p2 := Vector2(float(target.get("x", 0.0)), float(target.get("y", 0.0)))
	var control := _wire_control_point(p0, p2)
	return p0.bezier_interpolate(control, control, p2, 0.5)


func _wire_midpoint_screen(link_id: String) -> Variant:
	for link in _links:
		if str(link.get("id", "")) == link_id:
			var pts := _wire_points(link)
			if pts.is_empty():
				return null
			return pts[pts.size() / 2]
	return null


func _rounded_poly(center: Vector2, size: Vector2, radius: float) -> PackedVector2Array:
	var half := size * 0.5
	radius = clampf(radius, 0.0, minf(half.x, half.y))
	var corner_centers := [
		Vector2(-half.x + radius, -half.y + radius),
		Vector2(half.x - radius, -half.y + radius),
		Vector2(half.x - radius, half.y - radius),
		Vector2(-half.x + radius, half.y - radius),
	]
	var spans := [[PI, 1.5 * PI], [1.5 * PI, 2.0 * PI], [0.0, 0.5 * PI], [0.5 * PI, PI]]
	var pts := PackedVector2Array()
	for i in range(4):
		var cc: Vector2 = center + corner_centers[i]
		var span: Array = spans[i]
		for j in range(6):
			var angle: float = span[0] + (float(span[1]) - float(span[0])) * float(j) / 5.0
			pts.append(cc + Vector2(cos(angle), sin(angle)) * radius)
	return pts


func _closed(pts: PackedVector2Array) -> PackedVector2Array:
	var closed := PackedVector2Array(pts)
	if closed.size() > 0:
		closed.append(closed[0])
	return closed
