extends RefCounted

# Symbiotic Conservatory (A3) layered renderer — polished living-aquarium pass.
# Pure presentation: reads topology, bounds, camera transform, _anim_time, and
# day_illumination from TerrariumView. Never mutates simulation state.
# Strictly CPU-friendly (CanvasItem draws + cached ImageTextures, zero shaders).

const ART_DIR := "res://art/conservatory/"
const SPORE_FAR_COUNT := 18
const SPORE_NEAR_COUNT := 12
const SOIL_GLOW_COUNT := 20

static var _cache: Dictionary = {}
static var _glow_tex: Texture2D = null


static func _get_glow_tex() -> Texture2D:
	if _glow_tex != null:
		return _glow_tex
	var sz := 128
	var img := Image.create(sz, sz, false, Image.FORMAT_RGBA8)
	var half := float(sz - 1) * 0.5
	for y in range(sz):
		var dy := (float(y) - half) / half
		for x in range(sz):
			var dx := (float(x) - half) / half
			var r := sqrt(dx * dx + dy * dy)
			if r >= 1.0:
				img.set_pixel(x, y, Color(1.0, 1.0, 1.0, 0.0))
			else:
				var a := pow(1.0 - r, 2.2)
				img.set_pixel(x, y, Color(1.0, 1.0, 1.0, a))
	_glow_tex = ImageTexture.create_from_image(img)
	return _glow_tex


static func _tex(name: String) -> Texture2D:
	if _cache.has(name):
		return _cache[name]
	var path := ART_DIR + name
	if not FileAccess.file_exists(path):
		_cache[name] = null
		return null
	var img := Image.load_from_file(ProjectSettings.globalize_path(path))
	if img == null:
		_cache[name] = null
		return null
	var t := ImageTexture.create_from_image(img)
	_cache[name] = t
	return t


static func has_assets() -> bool:
	return _tex("bg_mist.png") != null and _tex("prop_nautilus_arch.png") != null


static func slice_end_x(view) -> float:
	if view.habitat_profile == "layered_habitat" and view.world_bounds.x < 50.0:
		return view.world_bounds.x
	if view._is_biome_dressed_world():
		# Entire 4-biome aquarium now shares the Conservatory ecosystem language.
		return float(view.world_bounds.x)
	return float(view.world_bounds.x)


static func active_season(view) -> String:
	if "seasonal_override" in view:
		var ov := str(view.seasonal_override).strip_edges().to_lower()
		if not ov.is_empty():
			return ov
	var d := Time.get_date_dict_from_system()
	var m := int(d.get("month", 1))
	var day := int(d.get("day", 1))
	if (m == 12 and day >= 15) or (m == 1 and day <= 6):
		return "christmas"
	if (m == 2 and day >= 10) or (m == 3 and day <= 10):
		return "losar"
	if (m == 3 and day >= 20) or m == 4:
		return "easter"
	return "none"


# Subtle heirloom seasonal easter egg tucked naturally into the Nest Conservatory.
static func draw_seasonal_easter_egg(view, x0: float, x1: float, shelf_y: float) -> void:
	var season := active_season(view)
	if season == "none":
		return
	var t: float = view._anim_time
	var m: float = view.meter_to_pixels
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var nest_w: float = float(view._biome_range(0)[1]) if view._is_biome_dressed_world() else minf(x1, 16.0)
	if season == "christmas":
		var tex := _tex("seasonal_christmas.png")
		if tex == null:
			return
		var aspect := float(tex.get_width()) / maxf(1.0, float(tex.get_height()))
		var h_m := 1.48
		var sz := Vector2(h_m * aspect * m, h_m * m)
		var sway := sin(t * 0.58 + 0.7) * 0.055 + sin(t * 0.24) * 0.022
		var anchor: Vector2 = view.sim_to_screen(Vector2(x0 + nest_w * 0.34, shelf_y + 0.88))
		var col := Color(1.0, 0.99, 0.95, 0.98).lerp(Color(0.88, 0.80, 0.66, 1.0), night_amt * 0.28)
		_draw_pivoted(view, tex, anchor, sz, Vector2(0.5, 0.04), sway, Vector2.ONE, col, false)
		# Soft warm golden glass-bauble glow (extra cozy at night!)
		var pulse := 0.82 + 0.18 * sin(t * 0.75)
		var bulb: Vector2 = anchor + Vector2(0.0, sz.y * 0.64).rotated(sway)
		draw_soft_glow(view, bulb, sz.x * 1.55, Color(1.0, 0.84, 0.44, (0.16 + 0.52 * night_amt) * pulse))
	elif season == "losar":
		var tex := _tex("seasonal_losar.png")
		if tex == null:
			return
		var aspect := float(tex.get_width()) / maxf(1.0, float(tex.get_height()))
		var w_m := 4.4
		var sz := Vector2(w_m * m, (w_m / aspect) * m)
		var sway := sin(t * 0.46 + 1.1) * 0.018
		var anchor: Vector2 = view.sim_to_screen(Vector2(x0 + nest_w * 0.48, shelf_y + 0.62))
		var col := Color(0.98, 0.97, 0.94, 0.92).lerp(Color(0.52, 0.60, 0.64, 0.90), night_amt * 0.62)
		_draw_pivoted(view, tex, anchor, sz, Vector2(0.5, 0.08), sway, Vector2.ONE, col, false)
	elif season == "easter":
		var tex := _tex("seasonal_easter.png")
		if tex == null:
			return
		var aspect := float(tex.get_width()) / maxf(1.0, float(tex.get_height()))
		var h_m := 0.98
		var sz := Vector2(h_m * aspect * m, h_m * m)
		var ex: float = float(view.nest_center.x) + 3.05
		var gy: float = float(view._ground_y_at(ex))
		var sh_c: Vector2 = view.sim_to_screen(Vector2(ex, gy + 0.03))
		view._draw_ellipse(sh_c, sz.x * 0.44, 0.10 * m, Color(0.12, 0.08, 0.04, 0.28))
		var anchor: Vector2 = view.sim_to_screen(Vector2(ex, gy + 0.08))
		var col := Color(1.0, 0.99, 0.96, 0.98).lerp(Color(0.56, 0.66, 0.70, 0.98), night_amt * 0.62)
		_draw_pivoted(view, tex, anchor, sz, Vector2(0.5, 0.92), 0.0, Vector2.ONE, col, false)


# Organic botanical bookend framing on the far-west (Nest) and far-east (Beach) edges.
static func draw_west_bookend(view, H: float) -> void:
	var m: float = view.meter_to_pixels
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var col := Color(0.90, 0.93, 0.88, 0.96).lerp(Color(0.20, 0.30, 0.36, 0.96), night_amt * 0.76)
	# Soft vertical edge mist so the world never terminates in a harsh line
	var edge_c := Color(0.16, 0.22, 0.20, 0.48).lerp(Color(0.03, 0.07, 0.11, 0.72), night_amt)
	view._draw_sim_polygon(
		PackedVector2Array([Vector2(0.0, 0.0), Vector2(0.95, 0.0), Vector2(0.95, H), Vector2(0.0, H)]),
		PackedColorArray([edge_c, Color(edge_c.r, edge_c.g, edge_c.b, 0.0), Color(edge_c.r, edge_c.g, edge_c.b, 0.0), edge_c])
	)
	var pil := _tex("prop_fenestrated_pillar.png")
	if pil != null:
		_draw_pivoted(view, pil, view.sim_to_screen(Vector2(0.18, H)), Vector2(1.45 * m, H * 1.02 * m), Vector2(0.5, 1.0), 0.0, Vector2.ONE, col, false)
	var fan := _tex("prop_lichen_fan.png")
	if fan != null:
		var asp := float(fan.get_width()) / maxf(1.0, float(fan.get_height()))
		var fh := 4.4
		_draw_pivoted(view, fan, view.sim_to_screen(Vector2(0.15, H - 1.6)), Vector2(fh * asp * m, fh * m), Vector2(0.25, 1.0), 0.12, Vector2.ONE, col, false)
	var drape := _tex("prop_mycelium_drape.png")
	if drape != null:
		var dasp := float(drape.get_width()) / maxf(1.0, float(drape.get_height()))
		var dw := 2.6
		_draw_pivoted(view, drape, view.sim_to_screen(Vector2(0.9, 0.0)), Vector2(dw * m, (dw / dasp) * m), Vector2(0.5, 0.02), 0.0, Vector2.ONE, col, false)
	var gy: float = float(view._ground_y_at(0.5))
	draw_organic_joint(view, Vector2(0.45, gy), 1.65, false, 0.96)


static func draw_east_bookend(view, W: float, H: float) -> void:
	var m: float = view.meter_to_pixels
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var col := Color(0.94, 0.96, 0.92, 0.96).lerp(Color(0.22, 0.34, 0.40, 0.96), night_amt * 0.74)
	var edge_c := Color(0.18, 0.25, 0.27, 0.42).lerp(Color(0.03, 0.07, 0.11, 0.72), night_amt)
	view._draw_sim_polygon(
		PackedVector2Array([Vector2(W - 1.1, 0.0), Vector2(W, 0.0), Vector2(W, H), Vector2(W - 1.1, H)]),
		PackedColorArray([Color(edge_c.r, edge_c.g, edge_c.b, 0.0), edge_c, edge_c, Color(edge_c.r, edge_c.g, edge_c.b, 0.0)])
	)
	var rad := _tex("prop_beach_radiolaria.png")
	if rad != null:
		var asp := float(rad.get_width()) / maxf(1.0, float(rad.get_height()))
		var rh := H * 0.96
		_draw_pivoted(view, rad, view.sim_to_screen(Vector2(W - 0.15, H)), Vector2(rh * asp * m * 0.65, rh * m), Vector2(0.5, 1.0), 0.0, Vector2.ONE, col, true)
	var gy: float = float(view._ground_y_at(W - 0.6))
	draw_organic_joint(view, Vector2(W - 0.55, gy), 1.65, true, 0.96)


# Return cohesive watercolor artifact texture when available, else null.
static func get_item_texture(shape: String, color_name: String, kind: String = "") -> Texture2D:
	if shape == "circle" and color_name == "red":
		return _tex("item_berry_red.png")
	if shape == "circle" and color_name == "blue":
		return _tex("item_ball_blue.png")
	if shape == "triangle" and color_name == "green":
		return _tex("item_herb_green.png")
	if shape == "star" and color_name == "blue":
		return _tex("item_chime_blue.png")
	if shape == "square" and color_name == "yellow" and kind == "food":
		return _tex("item_pod_yellow.png")
	if shape == "square" and color_name == "green":
		return _tex("item_cozy_cushion.png")
	return null


static func get_device_texture(device_key: String) -> Texture2D:
	match device_key:
		"pressure_plate", "place_plate":
			return _tex("device_pressure_plate.png")
		"berry_dispenser", "place_dispenser":
			return _tex("device_berry_dispenser.png")
		"wire":
			return _tex("icon_device_wire.png")
	return null


# Draw all 4 biome distant backdrops and signature flora with smooth visual seams.
static func draw_other_biomes_backdrop(view, H: float) -> void:
	if not view._is_biome_dressed_world():
		return
	var t: float = view._anim_time
	var m: float = view.meter_to_pixels
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var day_tint := Color(1.0, 0.99, 0.96, 1.0)
	var night_tint := Color(0.14, 0.25, 0.34, 1.0)
	var tint := day_tint.lerp(night_tint, night_amt * 0.88)

	var b_specs := [
		{"idx": 1, "tex": "bg_meadow.png"},
		{"idx": 2, "tex": "bg_forest.png"},
		{"idx": 3, "tex": "bg_beach.png"},
	]
	for spec in b_specs:
		var r: Array = view._biome_range(spec.idx)
		var x0: float = float(r[0]) - 2.6
		var x1: float = float(r[1]) + (0.6 if spec.idx == 3 else 2.6)
		var bg := _tex(spec.tex)
		if bg != null:
			var tsz := bg.get_size()
			var rect := Rect2(view.sim_to_screen(Vector2(x0, 0.0)), Vector2((x1 - x0) * m, H * m))
			view.draw_texture_rect_region(bg, rect, Rect2(Vector2.ZERO, tsz), tint)

	# Ground line estimate for midground biome props
	var ground_y: float = H - 2.2
	for s in view.topology_data.get("surfaces", []):
		if int(s.get("level", -1)) == 0 and not bool(s.get("is_ramp", false)):
			ground_y = minf(ground_y, float(s.get("y_start", ground_y)))

	# Meadow (biome 1): swaying Lamproderma / amber sporangia clusters rooted to exact floor
	var rm: Array = view._biome_range(1)
	var mx0 := float(rm[0])
	var mx1 := float(rm[1])
	var spor_tex := _tex("prop_meadow_sporangia.png")
	if spor_tex != null:
		var m_items := [
			{"x": mx0 + (mx1 - mx0) * 0.18, "h": 4.2, "ph": 0.3, "fx": false},
			{"x": mx0 + (mx1 - mx0) * 0.52, "h": 5.0, "ph": 1.8, "fx": true},
			{"x": mx0 + (mx1 - mx0) * 0.82, "h": 3.8, "ph": 3.0, "fx": false},
		]
		var aspect := float(spor_tex.get_width()) / maxf(1.0, float(spor_tex.get_height()))
		for it in m_items:
			var sz := Vector2(it.h * aspect * m, it.h * m)
			var sway := sin(t * 0.52 + it.ph) * 0.025 + sin(t * 0.23 + it.ph) * 0.012
			var gy: float = float(view._ground_y_at(it.x))
			var anchor: Vector2 = view.sim_to_screen(Vector2(it.x, gy + 0.18))
			var col := Color(0.98, 0.96, 0.90, 0.86).lerp(Color(0.42, 0.50, 0.52, 0.88), night_amt * 0.65)
			_draw_pivoted(view, spor_tex, anchor, sz, Vector2(0.5, 0.94), sway, Vector2.ONE, col, it.fx)
			if night_amt > 0.10:
				var p := 0.72 + 0.28 * sin(t * 0.65 + it.ph)
				draw_soft_glow(view, anchor + Vector2(0.0, -sz.y * 0.72).rotated(sway), sz.x * 1.15, Color(1.0, 0.86, 0.54, night_amt * 0.36 * p))

	# Forest (biome 2): lacy Dictyophora fungal veil arch rooted flush to floor
	var rf: Array = view._biome_range(2)
	var fx0 := float(rf[0])
	var fx1 := float(rf[1])
	var veil_tex := _tex("prop_forest_veil_arch.png")
	if veil_tex != null:
		var aspect := float(veil_tex.get_width()) / maxf(1.0, float(veil_tex.get_height()))
		var vh := 6.6
		var vw := vh * aspect
		var vcx := (fx0 + fx1) * 0.5
		var vgy: float = float(view._ground_y_at(vcx))
		var v_anchor: Vector2 = view.sim_to_screen(Vector2(vcx, vgy + 0.18))
		var col := Color(0.94, 0.95, 0.90, 0.90).lerp(Color(0.32, 0.44, 0.46, 0.92), night_amt * 0.68)
		_draw_pivoted(view, veil_tex, v_anchor, Vector2(vw * m, vh * m), Vector2(0.5, 0.96), 0.0, Vector2.ONE, col, false)
		if night_amt > 0.10:
			var p := 0.78 + 0.22 * sin(t * 0.49)
			draw_soft_glow(view, v_anchor + Vector2(0.0, -vh * m * 0.62), vw * m * 0.58, Color(0.96, 0.84, 0.52, night_amt * 0.32 * p))

	# Beach (biome 3): perforated ivory radiolarian spires + floating diatom discs
	var rb: Array = view._biome_range(3)
	var bx0 := float(rb[0])
	var bx1 := float(rb[1])
	var rad_tex := _tex("prop_beach_radiolaria.png")
	if rad_tex != null:
		var r_asp := float(rad_tex.get_width()) / maxf(1.0, float(rad_tex.get_height()))
		var r_items := [
			{"x": bx0 + (bx1 - bx0) * 0.22, "h": 5.8, "fx": false},
			{"x": bx0 + (bx1 - bx0) * 0.74, "h": 6.4, "fx": true},
		]
		for it in r_items:
			var sz := Vector2(it.h * r_asp * m, it.h * m)
			var rgy: float = float(view._ground_y_at(it.x))
			var anchor: Vector2 = view.sim_to_screen(Vector2(it.x, rgy + 0.22))
			var col := Color(0.96, 0.97, 0.94, 0.84).lerp(Color(0.36, 0.52, 0.56, 0.86), night_amt * 0.68)
			_draw_pivoted(view, rad_tex, anchor, sz, Vector2(0.5, 1.0), 0.0, Vector2.ONE, col, it.fx)
	var diatom_tex := _tex("prop_beach_diatom.png")
	if diatom_tex != null:
		var d_items := [
			{"x": bx0 + (bx1 - bx0) * 0.44, "y": H * 0.28, "sz": 2.9, "spd": 0.06, "ph": 0.5},
			{"x": bx0 + (bx1 - bx0) * 0.84, "y": H * 0.24, "sz": 2.2, "spd": -0.08, "ph": 2.1},
		]
		for d in d_items:
			var bob := sin(t * 0.38 + d.ph) * 0.18
			var center: Vector2 = view.sim_to_screen(Vector2(d.x, d.y + bob))
			var col := Color(0.98, 0.99, 0.95, 0.52).lerp(Color(0.54, 0.82, 0.84, 0.58), night_amt * 0.72)
			_draw_pivoted(view, diatom_tex, center, Vector2(d.sz * m, d.sz * m), Vector2(0.5, 0.5), t * d.spd + d.ph, Vector2.ONE, col, false)
			if night_amt > 0.12:
				draw_soft_glow(view, center, d.sz * m * 0.62, Color(0.62, 0.92, 0.90, night_amt * 0.24))


# Deterministic hash in [0, 1) for organic non-repeating variation.
static func _h01(idx: int, salt: int = 0) -> float:
	var n := float((idx * 1103515245 + salt * 12345 + 9173) & 0x7FFFFFFF)
	return fmod(n * 0.00001379, 1.0)


# Silky smooth radial glow using a cached 128x128 RGBA Gaussian texture (zero banding, CPU-cheap).
static func draw_soft_glow(canvas: CanvasItem, center: Vector2, radius: float, color: Color, _rings: int = 18) -> void:
	if color.a <= 0.002 or radius <= 1.0:
		return
	var tex := _get_glow_tex()
	var rect := Rect2(center - Vector2(radius, radius), Vector2(radius * 2.0, radius * 2.0))
	canvas.draw_texture_rect(tex, rect, false, color)


# Draw a texture pivoted around a normalized anchor, supporting horizontal flip.
static func _draw_pivoted(
	canvas: CanvasItem,
	tex: Texture2D,
	anchor_screen: Vector2,
	size_px: Vector2,
	pivot_norm: Vector2,
	angle_rad: float,
	scale_xy: Vector2,
	modulate: Color,
	flip_x: bool = false
) -> void:
	if tex == null:
		return
	var sx := -scale_xy.x if flip_x else scale_xy.x
	canvas.draw_set_transform(anchor_screen, angle_rad, Vector2(sx, scale_xy.y))
	var rect := Rect2(-size_px * pivot_norm, size_px)
	canvas.draw_texture_rect(tex, rect, false, modulate)
	canvas.draw_set_transform(Vector2.ZERO, 0.0, Vector2.ONE)


# Return warm local illumination [0..1] at a given sim coordinate from nearby
# nest glow, nautilus arch, and hanging seed-bells (for creature light response).
static func local_light_at(view, sim_pos: Vector2) -> float:
	if not has_assets():
		return 0.0
	var x1 := slice_end_x(view)
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var best := 0.0
	# Nest warmth
	var d_nest := sim_pos.distance_to(view.nest_center)
	best = maxf(best, clampf(1.0 - d_nest / 4.2, 0.0, 1.0) * (0.35 + 0.65 * float(view.nest_glow)))
	# Approximate main shelf bell / arch pools
	var shelf_y := float(view.world_bounds.y) * 0.55
	for s in view.topology_data.get("surfaces", []):
		if not bool(s.get("is_ramp", false)) and int(s.get("level", 0)) == 1 and float(s.get("x_start", 99.0)) < x1:
			shelf_y = float(s.get("y_start", shelf_y))
			var cx := (float(s.get("x_start", 0.0)) + float(s.get("x_end", 0.0))) * 0.5
			var d_arch := sim_pos.distance_to(Vector2(cx, shelf_y - 1.5))
			best = maxf(best, clampf(1.0 - d_arch / 5.2, 0.0, 1.0) * (0.3 + 0.7 * night_amt))
			break
	var bell_xs := [x1 * 0.29, x1 * 0.53]
	for bx in bell_xs:
		var d_bell := sim_pos.distance_to(Vector2(bx, shelf_y + 2.6))
		best = maxf(best, clampf(1.0 - d_bell / 3.8, 0.0, 1.0) * night_amt * 0.85)
	return clampf(best, 0.0, 1.0)


# Layer 1 & 2: distant mist, morning shafts, and asynchronously breathing flora.
static func draw_backdrop_and_midground(view, x0: float, x1: float, H: float) -> void:
	var t: float = view._anim_time
	var m: float = view.meter_to_pixels
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var mist_tex := _tex("bg_mist.png")
	if mist_tex != null:
		# Continuous soft base wash behind alpha-feathered biome overlaps (eliminates seam cracks)
		var base_w := float(view.world_bounds.x)
		var base_col := Color(0.84, 0.89, 0.84, 1.0).lerp(Color(0.08, 0.16, 0.22, 1.0), night_amt * 0.90)
		view.draw_rect(Rect2(view.sim_to_screen(Vector2(-1.0, 0.0)), Vector2((base_w + 2.0) * m, H * m)), base_col, true)
		var world_rect := Rect2(view.sim_to_screen(Vector2(x0 - 0.5, 0.0)), Vector2((x1 - x0 + 3.2) * m, H * m))
		var tsz := mist_tex.get_size()
		var par_shift := clampf(view.camera_scroll_x * 0.09, -tsz.x * 0.14, tsz.x * 0.14)
		var src_w := tsz.x * 0.84
		var src_x := clampf((tsz.x - src_w) * 0.5 + par_shift, 0.0, maxf(0.0, tsz.x - src_w))
		# Day: sunlit celadon-ivory. Night: deep velvety teal-indigo conservatory shadow.
		var day_tint := Color(1.0, 0.99, 0.95, 1.0)
		var night_tint := Color(0.14, 0.26, 0.34, 1.0)
		view.draw_texture_rect_region(mist_tex, world_rect, Rect2(src_x, 0.0, src_w, tsz.y), day_tint.lerp(night_tint, night_amt * 0.90))

		# Gentle diagonal daylight shafts (fade smoothly out into cool moon-haze at night)
		var shaft_alpha := (1.0 - night_amt * 0.85) * (0.09 + 0.022 * sin(t * 0.23))
		if shaft_alpha > 0.004:
			for s in range(3):
				var sx := x0 + (x1 - x0) * (0.24 + float(s) * 0.22) + sin(t * (0.14 + float(s) * 0.05) + float(s) * 1.9) * 0.32
				var sw := 1.5 + float(s % 2) * 1.0
				var pts := PackedVector2Array([
					view.sim_to_screen(Vector2(sx, 0.0)),
					view.sim_to_screen(Vector2(sx + sw, 0.0)),
					view.sim_to_screen(Vector2(sx + sw - 2.6, H * 0.95)),
					view.sim_to_screen(Vector2(sx - 2.6, H * 0.95)),
				])
				var top_col := Color(1.0, 0.97, 0.84, shaft_alpha * (1.0 - float(s) * 0.16))
				var bot_col := Color(1.0, 0.97, 0.84, 0.0)
				view.draw_polygon(pts, PackedColorArray([top_col, top_col, bot_col, bot_col]))
		elif night_amt > 0.25:
			# Faint cool teal moonlight veil filtering diagonally from upper center
			var moon_a := (night_amt - 0.25) * 0.065
			var mx := x0 + (x1 - x0) * 0.38
			var mpts := PackedVector2Array([
				view.sim_to_screen(Vector2(mx, 0.0)),
				view.sim_to_screen(Vector2(mx + 3.8, 0.0)),
				view.sim_to_screen(Vector2(mx + 1.2, H * 0.88)),
				view.sim_to_screen(Vector2(mx - 2.4, H * 0.88)),
			])
			var mc := Color(0.54, 0.78, 0.88, moon_a)
			view.draw_polygon(mpts, PackedColorArray([mc, mc, Color(mc.r, mc.g, mc.b, 0.0), Color(mc.r, mc.g, mc.b, 0.0)]))

	var ground_y: float = H - 2.2
	for s in view.topology_data.get("surfaces", []):
		if int(s.get("level", -1)) == 0 and not bool(s.get("is_ramp", false)):
			ground_y = minf(ground_y, float(s.get("y_start", ground_y)))

	var pillar_tex := _tex("prop_fenestrated_pillar.png")
	var fan_tex := _tex("prop_lichen_fan.png")
	var pod_tex := _tex("prop_bladder_pod.png")
	var far_tint := Color(0.86, 0.92, 0.89, 1.0).lerp(Color(0.16, 0.30, 0.38, 1.0), night_amt * 0.82)

	if pillar_tex != null:
		var bg_pillars := [
			{"x": x0 + (x1 - x0) * 0.16, "h": 5.9, "w": 1.32, "a": 0.44, "fx": false},
			{"x": x0 + (x1 - x0) * 0.67, "h": 4.8, "w": 1.12, "a": 0.46, "fx": true},
			{"x": x0 + (x1 - x0) * 0.88, "h": 6.4, "w": 1.48, "a": 0.50, "fx": false},
		]
		for bp in bg_pillars:
			var col := Color(far_tint.r, far_tint.g, far_tint.b, bp.a)
			_draw_pivoted(view, pillar_tex, view.sim_to_screen(Vector2(bp.x, ground_y + 0.15)), Vector2(bp.w * m, bp.h * m), Vector2(0.5, 1.0), 0.0, Vector2.ONE, col, bp.fx)

	# Asynchronous pleated celadon lichen-fans
	if fan_tex != null:
		var fans := [
			{"x": x0 + (x1 - x0) * 0.11, "y": ground_y + 0.10, "h": 4.9, "f1": 0.37, "f2": 0.19, "ph": 0.4, "a": 0.72, "fx": false},
			{"x": x0 + (x1 - x0) * 0.45, "y": ground_y + 0.10, "h": 3.5, "f1": 0.47, "f2": 0.23, "ph": 2.3, "a": 0.55, "fx": true},
			{"x": x0 + (x1 - x0) * 0.84, "y": ground_y - 2.8, "h": 5.6, "f1": 0.31, "f2": 0.17, "ph": 1.1, "a": 0.74, "fx": false},
		]
		for f in fans:
			var aspect := float(fan_tex.get_width()) / maxf(1.0, float(fan_tex.get_height()))
			var sz := Vector2(f.h * aspect * m, f.h * m)
			var sway := sin(t * f.f1 + f.ph) * 0.019 + sin(t * f.f2 + f.ph * 1.7) * 0.011
			var breath := Vector2(1.0 + sin(t * 0.53 + f.ph) * 0.012, 1.0 + sin(t * 0.61 + f.ph + 0.7) * 0.016)
			var col := Color(0.92, 0.96, 0.92, f.a).lerp(Color(0.20, 0.35, 0.42, f.a), night_amt * 0.78)
			_draw_pivoted(view, fan_tex, view.sim_to_screen(Vector2(f.x, f.y)), sz, Vector2(0.5, 1.0), sway, breath, col, f.fx)

	# Translucent ribbed bladder-pods (with gentle nocturnal cool-amber inner pulse)
	if pod_tex != null:
		var pods := [
			{"x": x0 + (x1 - x0) * 0.77, "y": ground_y + 0.12, "h": 5.2, "f1": 0.43, "f2": 0.21, "ph": 0.9, "a": 0.78, "fx": false},
			{"x": x0 + (x1 - x0) * 0.31, "y": ground_y + 0.12, "h": 2.9, "f1": 0.59, "f2": 0.29, "ph": 3.4, "a": 0.56, "fx": true},
		]
		for p in pods:
			var aspect := float(pod_tex.get_width()) / maxf(1.0, float(pod_tex.get_height()))
			var sz := Vector2(p.h * aspect * m, p.h * m)
			var sway := sin(t * p.f1 + p.ph) * 0.022 + sin(t * p.f2 + p.ph * 2.1) * 0.012
			var breath := Vector2(1.0 + sin(t * 0.71 + p.ph) * 0.018, 1.0 - sin(t * 0.71 + p.ph) * 0.012)
			var col := Color(0.98, 0.97, 0.92, p.a).lerp(Color(0.30, 0.46, 0.46, p.a), night_amt * 0.65)
			var anchor: Vector2 = view.sim_to_screen(Vector2(p.x, p.y))
			_draw_pivoted(view, pod_tex, anchor, sz, Vector2(0.5, 1.0), sway, breath, col, p.fx)
			if night_amt > 0.10:
				var pulse := 0.72 + 0.28 * sin(t * (0.48 + p.f2) + p.ph)
				var bulb_c := anchor + Vector2(0.0, -sz.y * 0.63).rotated(sway)
				draw_soft_glow(view, bulb_c, sz.x * 1.15, Color(0.68, 0.92, 0.78, night_amt * 0.28 * pulse), 16)


# Layer 3: iconic chambered spiral nautilus-pod arch with warm nocturnal core.
static func draw_nautilus_arch(view, cx: float, shelf_y: float, arch_w: float) -> void:
	var arch_tex := _tex("prop_nautilus_arch.png")
	if arch_tex == null:
		return
	var t: float = view._anim_time
	var m: float = view.meter_to_pixels
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var aspect := float(arch_tex.get_width()) / maxf(1.0, float(arch_tex.get_height()))
	var draw_w := maxf(arch_w * 1.18, 4.35)
	var draw_h := draw_w / aspect
	var center_screen: Vector2 = view.sim_to_screen(Vector2(cx, shelf_y - draw_h * 0.42))
	var pulse := 0.88 + 0.12 * sin(t * 0.47 + 0.6)

	# Warm outer glow halo (soft, intimate amber radiance at night)
	var glow_strength := (0.20 + night_amt * 0.72) * pulse
	draw_soft_glow(view, center_screen, draw_w * m * 0.72, Color(1.0, 0.86, 0.52, glow_strength), 22)

	var arch_rect := Rect2(
		view.sim_to_screen(Vector2(cx - draw_w * 0.5, shelf_y + 0.14 - draw_h)),
		Vector2(draw_w * m, draw_h * m)
	)
	var tint := Color(1.0, 0.99, 0.95, 1.0).lerp(Color(0.82, 0.76, 0.64, 1.0), night_amt * 0.34)
	view.draw_texture_rect(arch_tex, arch_rect, false, tint)

	# Internal spiral chamber warmth at dusk/night
	if night_amt > 0.08:
		var inner_c: Vector2 = view.sim_to_screen(Vector2(cx - draw_w * 0.08, shelf_y - draw_h * 0.40))
		draw_soft_glow(view, inner_c, draw_w * m * 0.30, Color(1.0, 0.91, 0.64, night_amt * 0.46 * pulse), 16)
		# Soft warm light spilled onto the moss immediately beneath the doorway
		var spill_c: Vector2 = view.sim_to_screen(Vector2(cx, shelf_y + 0.04))
		view._draw_ellipse(spill_c, draw_w * 0.48 * m, 0.32 * m, Color(1.0, 0.86, 0.52, night_amt * 0.24 * pulse))


# Gently swaying papery seed-bells with warm pools cast onto moss below at night.
static func draw_hanging_seedbells(view, x0: float, x1: float, shelf_y: float) -> void:
	var bell_tex := _tex("prop_hanging_seedbell.png")
	if bell_tex == null:
		return
	var t: float = view._anim_time
	var m: float = view.meter_to_pixels
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var aspect := float(bell_tex.get_width()) / maxf(1.0, float(bell_tex.get_height()))
	var bells := [
		{"x": x0 + (x1 - x0) * 0.14, "y": 0.0, "h": 2.15, "f1": 0.61, "f2": 0.27, "ph": 0.2, "fx": false},
		{"x": x0 + (x1 - x0) * 0.63, "y": 0.0, "h": 1.85, "f1": 0.79, "f2": 0.33, "ph": 1.9, "fx": true},
		{"x": x0 + (x1 - x0) * 0.72, "y": 0.0, "h": 2.38, "f1": 0.53, "f2": 0.23, "ph": 3.1, "fx": false},
		{"x": x0 + (x1 - x0) * 0.29, "y": shelf_y + 0.46, "h": 1.62, "f1": 0.67, "f2": 0.31, "ph": 0.8, "fx": true},
		{"x": x0 + (x1 - x0) * 0.53, "y": shelf_y + 0.46, "h": 1.78, "f1": 0.83, "f2": 0.37, "ph": 2.5, "fx": false},
	]
	for b in bells:
		var sz := Vector2(b.h * aspect * m, b.h * m)
		var sway := sin(t * b.f1 + b.ph) * 0.052 + sin(t * b.f2 + b.ph * 1.9) * 0.026
		var anchor: Vector2 = view.sim_to_screen(Vector2(b.x, b.y))
		var col := Color(1.0, 0.98, 0.93, 0.95).lerp(Color(0.92, 0.84, 0.68, 0.98), night_amt * 0.32)
		_draw_pivoted(view, bell_tex, anchor, sz, Vector2(0.5, 0.03), sway, Vector2.ONE, col, b.fx)
		if night_amt > 0.06:
			var pulse := 0.78 + 0.22 * sin(t * (0.55 + b.f2) + b.ph)
			var tip_off := Vector2(0.0, sz.y * 0.78).rotated(sway)
			draw_soft_glow(view, anchor + tip_off, sz.x * 1.35, Color(1.0, 0.84, 0.48, night_amt * 0.48 * pulse), 16)
			# Soft warm light pool falling onto the mossy walkway below
			if b.y > 0.5:
				var pool_c: Vector2 = view.sim_to_screen(Vector2(b.x + sin(sway) * 0.35, shelf_y + 4.3))
				draw_soft_glow(view, pool_c, 1.55 * m, Color(1.0, 0.82, 0.46, night_amt * 0.16 * pulse), 14)


# Shelf undersides: organic asymmetric mix of bracket-fungi variants + lacy mycelium drapes.
static func draw_shelf_fungi(view, sx_start: float, sx_end: float, slab_bottom_y: float) -> void:
	var tex_a := _tex("prop_bracket_cluster.png")
	var tex_b := _tex("prop_bracket_var_b.png")
	var drape_tex := _tex("prop_mycelium_drape.png")
	if tex_a == null and tex_b == null:
		return
	var t: float = view._anim_time
	var m: float = view.meter_to_pixels
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var base_mod := Color(0.98, 0.96, 0.90, 0.98).lerp(Color(0.32, 0.40, 0.44, 0.98), night_amt * 0.72)
	# Soft dark-umber shadow lip melting the straight slab bottom edge into hanging fungi
	var lip_top := Color(0.16, 0.11, 0.07, 0.50)
	var lip_bot := Color(0.16, 0.11, 0.07, 0.0)
	view.draw_polygon(
		PackedVector2Array([
			view.sim_to_screen(Vector2(sx_start, slab_bottom_y - 0.10)),
			view.sim_to_screen(Vector2(sx_end, slab_bottom_y - 0.10)),
			view.sim_to_screen(Vector2(sx_end, slab_bottom_y + 0.28)),
			view.sim_to_screen(Vector2(sx_start, slab_bottom_y + 0.28)),
		]),
		PackedColorArray([lip_top, lip_top, lip_bot, lip_bot])
	)

	var x := sx_start - 0.15
	var idx := int(floor(sx_start * 3.0))
	while x < sx_end - 0.25:
		var use_b := tex_b != null and (idx % 2 == 1 or _h01(idx, 11) > 0.58)
		var tex: Texture2D = tex_b if use_b else (tex_a if tex_a != null else tex_b)
		var w_m := 2.45 + _h01(idx, 3) * 1.15
		var seg_w := minf(w_m, (sx_end + 0.15) - x)
		if seg_w < 0.7:
			break
		var h_m := (1.12 + _h01(idx, 7) * 0.42) if use_b else (0.78 + _h01(idx, 5) * 0.28)
		var flip := _h01(idx, 19) > 0.5
		var tint_v := 0.92 + _h01(idx, 23) * 0.14
		var mod := Color(base_mod.r * tint_v, base_mod.g * tint_v, base_mod.b * tint_v, base_mod.a)
		var anchor: Vector2 = view.sim_to_screen(Vector2(x + seg_w * 0.5, slab_bottom_y - 0.08))
		_draw_pivoted(view, tex, anchor, Vector2(seg_w * m, h_m * m), Vector2(0.5, 0.0), 0.0, Vector2.ONE, mod, flip)

		# Interleave delicate swaying mycelium drapes between clusters
		if drape_tex != null and _h01(idx, 31) > 0.42:
			var dw := 1.45 + _h01(idx, 37) * 0.85
			var dh := dw * (float(drape_tex.get_height()) / maxf(1.0, float(drape_tex.get_width())))
			var ph := _h01(idx, 41) * TAU
			var sway := sin(t * (0.41 + _h01(idx, 43) * 0.22) + ph) * 0.032
			var d_col := Color(0.96, 0.95, 0.90, 0.86).lerp(Color(0.46, 0.60, 0.62, 0.80), night_amt * 0.62)
			var d_anchor: Vector2 = view.sim_to_screen(Vector2(x + seg_w * (0.35 + _h01(idx, 47) * 0.4), slab_bottom_y - 0.02))
			_draw_pivoted(view, drape_tex, d_anchor, Vector2(dw * m, dh * m), Vector2(0.5, 0.02), sway, Vector2.ONE, d_col, not flip)
			if night_amt > 0.15:
				var tip: Vector2 = d_anchor + Vector2(0.0, dh * m * 0.82).rotated(sway)
				draw_soft_glow(view, tip, 0.42 * m, Color(1.0, 0.86, 0.52, night_amt * 0.26), 12)

		x += w_m * (0.72 + _h01(idx, 29) * 0.22)
		idx += 1


# Organic mossy lichen cushion stamped at ramp landings, slab ends, and pillar bases.
static func draw_organic_joint(view, sim_pos: Vector2, width_m: float = 1.45, flip_x: bool = false, alpha: float = 0.96) -> void:
	var tex := _tex("prop_moss_joint.png")
	if tex == null:
		return
	var m: float = view.meter_to_pixels
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var aspect := float(tex.get_width()) / maxf(1.0, float(tex.get_height()))
	var h_m := width_m / maxf(0.5, aspect)
	var col := Color(0.96, 0.98, 0.92, alpha).lerp(Color(0.32, 0.42, 0.46, alpha), night_amt * 0.72)
	var anchor: Vector2 = view.sim_to_screen(sim_pos + Vector2(0.0, 0.14))
	_draw_pivoted(view, tex, anchor, Vector2(width_m * m, h_m * m), Vector2(0.5, 0.84), 0.0, Vector2.ONE, col, flip_x)


# Walkable velvet moss cap strip along any flat or angled surface.
static func draw_moss_strip(view, xs: float, ys: float, xe: float, ye: float) -> void:
	var moss_tex := _tex("strip_moss_conservatory.png")
	if moss_tex == null:
		return
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var col := Color(0.96, 0.98, 0.92, 0.98).lerp(Color(0.28, 0.38, 0.44, 0.98), night_amt * 0.76)
	var pts := PackedVector2Array([
		view.sim_to_screen(Vector2(xs - 0.08, ys - 0.30)),
		view.sim_to_screen(Vector2(xe + 0.08, ye - 0.30)),
		view.sim_to_screen(Vector2(xe + 0.08, ye + 0.18)),
		view.sim_to_screen(Vector2(xs - 0.08, ys + 0.18)),
	])
	var uvs := PackedVector2Array([
		Vector2(xs * 0.24, 0.0),
		Vector2(xe * 0.24, 0.0),
		Vector2(xe * 0.24, 1.0),
		Vector2(xs * 0.24, 1.0),
	])
	view.draw_colored_polygon(pts, col, uvs, moss_tex)


static func draw_ramp_spine(view, xs: float, ys: float, xe: float, ye: float) -> void:
	var ramp_tex := _tex("strip_ramp_spine.png")
	if ramp_tex == null:
		return
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var col := Color(0.98, 0.96, 0.90, 1.0).lerp(Color(0.32, 0.40, 0.46, 1.0), night_amt * 0.74)
	var p0: Vector2 = view.sim_to_screen(Vector2(xs, ys - 0.14))
	var p1: Vector2 = view.sim_to_screen(Vector2(xe, ye - 0.14))
	var dir := p1 - p0
	var length := dir.length()
	if length < 2.0:
		return
	var angle := dir.angle()
	var thickness: float = 0.72 * float(view.meter_to_pixels)
	var tex_sz := ramp_tex.get_size()
	view.draw_set_transform(p0, angle, Vector2.ONE)
	var dst := Rect2(-6.0, -thickness * 0.14, length + 12.0, thickness)
	var src := Rect2(0.0, 0.0, tex_sz.x * maxf(0.5, length / (thickness * 5.2)), tex_sz.y)
	view.draw_texture_rect_region(ramp_tex, dst, src, col)
	view.draw_set_transform(Vector2.ZERO, 0.0, Vector2.ONE)


static func draw_nest(view, center_sim: Vector2, radius_m: float) -> bool:
	var nest_tex := _tex("prop_nest_conservatory.png")
	if nest_tex == null:
		return false
	var m: float = view.meter_to_pixels
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var w := 2.0 * radius_m * 0.96
	var aspect := float(nest_tex.get_width()) / maxf(1.0, float(nest_tex.get_height()))
	var h := w / aspect
	# Soft warm-umber grounded shadow under nest bowl
	var sh_c: Vector2 = view.sim_to_screen(Vector2(center_sim.x, center_sim.y + 0.05))
	view._draw_ellipse(sh_c, w * 0.54 * m, 0.19 * m, Color(0.12, 0.08, 0.04, 0.24))
	view._draw_ellipse(sh_c, w * 0.44 * m, 0.12 * m, Color(0.10, 0.06, 0.03, 0.34))
	var rect := Rect2(
		view.sim_to_screen(Vector2(center_sim.x - w * 0.5, center_sim.y + 0.16 - h)),
		Vector2(w * m, h * m)
	)
	var tint := Color(1.0, 0.99, 0.95, 1.0).lerp(Color(0.56, 0.54, 0.50, 1.0), night_amt * 0.48)
	view.draw_texture_rect(nest_tex, rect, false, tint)
	return true


static func draw_pillar(view, rect_sim: Rect2) -> bool:
	var tex := _tex("prop_fenestrated_pillar.png")
	if tex == null:
		return false
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var tint := Color(0.95, 0.94, 0.89, 0.96).lerp(Color(0.30, 0.40, 0.46, 0.96), night_amt * 0.72)
	view._sprite("conservatory/prop_fenestrated_pillar.png", rect_sim, tint)
	# Soften pillar foot with mossy cushion
	draw_organic_joint(view, Vector2(rect_sim.get_center().x, rect_sim.end.y), 1.05, rect_sim.position.x > 6.0, 0.9)
	return true


# Soft airy watercolor foreground border strictly below level-0 walk line.
static func draw_foreground_flora(canvas: CanvasItem, view, x0: float, x1: float, y_top: float, band_h: float) -> bool:
	var tex := _tex("prop_fg_flora_soft.png")
	if tex == null:
		tex = _tex("prop_fg_flora.png")
	if tex == null:
		return false
	var t: float = view._anim_time
	var m: float = view.meter_to_pixels
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var base_col := Color(0.94, 0.96, 0.90, 0.92).lerp(Color(0.18, 0.30, 0.36, 0.90), night_amt * 0.78)
	var x := x0 - 0.3
	var idx := 0
	while x < x1 + 0.3:
		var seg_w := 4.4 + _h01(idx, 53) * 1.6
		var h_m := maxf(1.05, band_h * 0.82) * (0.85 + _h01(idx, 59) * 0.28)
		var ph := _h01(idx, 61) * TAU
		var breath := Vector2(1.0, 1.0 + sin(t * 0.45 + ph) * 0.025)
		var anchor: Vector2 = view.sim_to_screen(Vector2(x + seg_w * 0.5, y_top + band_h * 0.55))
		_draw_pivoted(canvas, tex, anchor, Vector2(seg_w * m, h_m * m), Vector2(0.5, 0.88), 0.0, breath, base_col, idx % 2 == 1)
		x += seg_w * 0.76
		idx += 1
	return true


# Distinct velvety teal-indigo night wash + soft edge vignette for TV comfort.
static func draw_night_atmosphere(view) -> void:
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	if night_amt <= 0.01:
		return
	var vp: Vector2 = view.get_viewport_rect().size
	if vp.x < 50.0 or vp.y < 50.0:
		return
	# Cool deep teal-indigo gradient (darker ceiling & ground edges, breathing center)
	var top_c := Color(0.03, 0.08, 0.12, night_amt * 0.52)
	var bot_c := Color(0.02, 0.06, 0.09, night_amt * 0.58)
	view.draw_polygon(
		PackedVector2Array([Vector2.ZERO, Vector2(vp.x, 0.0), Vector2(vp.x, vp.y), Vector2(0.0, vp.y)]),
		PackedColorArray([top_c, top_c, bot_c, bot_c])
	)
	# Soft cozy vignette strips at left & right edges
	var vw: float = vp.x * 0.18
	var edge_c := Color(0.02, 0.05, 0.08, night_amt * 0.40)
	var clear_c := Color(0.02, 0.05, 0.08, 0.0)
	view.draw_polygon(PackedVector2Array([Vector2.ZERO, Vector2(vw, 0.0), Vector2(vw, vp.y), Vector2(0.0, vp.y)]), PackedColorArray([edge_c, clear_c, clear_c, edge_c]))
	view.draw_polygon(PackedVector2Array([Vector2(vp.x - vw, 0.0), Vector2(vp.x, 0.0), Vector2(vp.x, vp.y), Vector2(vp.x - vw, vp.y)]), PackedColorArray([clear_c, edge_c, edge_c, clear_c]))


# Two-depth drifting spores & gentle nocturnal soil pearl-spore glow.
static func draw_ambient_spores_and_glow(view, x0: float, x1: float, H: float) -> void:
	var t: float = view._anim_time
	var night_amt := clampf(1.0 - float(view.day_illumination), 0.0, 1.0)
	var span := maxf(1.0, x1 - x0)

	# Far slow layer (tiny muted drifting pollen)
	var far_n := mini(60, int(ceil(float(SPORE_FAR_COUNT) * (span / 16.0))))
	for i in range(far_n):
		var fi := float(i)
		var speed := 0.006 + fmod(fi * 0.011, 0.009)
		var px := x0 + fmod(_h01(i, 71) + t * speed * 0.35 + sin(t * 0.23 + fi * 1.7) * 0.014 + 3.0, 1.0) * span
		var py := fmod(_h01(i, 73) - t * speed + 6.0, 1.0) * (H * 0.78) + 0.4
		var sp: Vector2 = view.sim_to_screen(Vector2(px, py))
		var pulse := 0.45 + 0.55 * sin(t * (0.55 + fmod(fi * 0.17, 0.45)) + fi * 2.3)
		view.draw_circle(sp, 1.3 + fmod(fi * 0.3, 1.0), Color(0.92, 0.96, 0.88, (0.12 + 0.16 * pulse) * (1.0 - night_amt * 0.45)))

	# Near gentle layer (occasional warm amber luminous spores at night)
	var near_n := mini(40, int(ceil(float(SPORE_NEAR_COUNT) * (span / 16.0))))
	for i in range(near_n):
		var fi := float(i)
		var speed := 0.011 + fmod(fi * 0.015, 0.014)
		var px := x0 + fmod(_h01(i, 83) + t * speed * 0.48 + sin(t * 0.31 + fi * 2.1) * 0.022 + 3.0, 1.0) * span
		var py := fmod(_h01(i, 89) - t * speed + 6.0, 1.0) * (H * 0.80) + 0.3
		var sp: Vector2 = view.sim_to_screen(Vector2(px, py))
		var pulse := 0.4 + 0.6 * sin(t * (0.72 + fmod(fi * 0.19, 0.5)) + fi * 1.9)
		var r := 1.8 + fmod(fi * 0.5, 1.5)
		if night_amt > 0.14:
			var is_teal := (i % 3 == 0)
			var col := Color(0.68, 0.94, 0.86, night_amt * 0.34 * pulse) if is_teal else Color(1.0, 0.86, 0.50, night_amt * 0.38 * pulse)
			draw_soft_glow(view, sp, r * 5.2, col, 10)
			view.draw_circle(sp, r * 0.95, Color(col.r, col.g, col.b, minf(0.85, (0.45 + 0.45 * night_amt) * pulse)))
		else:
			view.draw_circle(sp, r, Color(1.0, 0.98, 0.90, 0.18 + 0.20 * pulse))

	# Tiny pearl-spores gently shimmering inside the dark mycelium humus at night
	if night_amt > 0.10:
		var soil_n := mini(64, int(ceil(float(SOIL_GLOW_COUNT) * (span / 16.0))))
		for i in range(soil_n):
			var fi := float(i)
			var px := x0 + _h01(i, 97) * span
			var py := H - 0.30 - _h01(i, 101) * 1.25
			var sp: Vector2 = view.sim_to_screen(Vector2(px, py))
			var pulse := 0.35 + 0.65 * sin(t * (0.42 + fmod(fi * 0.13, 0.45)) + fi * 2.7)
			draw_soft_glow(view, sp, 11.0, Color(1.0, 0.84, 0.48, night_amt * 0.24 * pulse), 10)
			view.draw_circle(sp, 1.7, Color(1.0, 0.93, 0.72, night_amt * 0.65 * pulse))
