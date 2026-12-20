extends Node2D


const ConservatoryArt = preload("res://scripts/conservatory_art.gd")


func _draw() -> void:
	var parent = get_parent()
	if parent == null:
		return
	if parent.habitat_profile != "layered_habitat" and parent.habitat_profile != "multi_biome":
		return

	var W: float = parent.world_bounds.x
	var H: float = parent.world_bounds.y
	var surfaces: Array = parent.topology_data.get("surfaces", [])

	# Find maximum walk line y across all level 0 surfaces
	var max_l0_walk_y: float = 0.0
	for s in surfaces:
		if int(s.get("level", -1)) == 0:
			var ys: float = float(s.get("y_start", 0.0))
			var ye: float = float(s.get("y_end", 0.0))
			max_l0_walk_y = maxf(max_l0_walk_y, maxf(ys, ye))

	if max_l0_walk_y <= 0.0:
		max_l0_walk_y = 12.5

	# Band strictly below level 0 walk lines: from (max level-0 walk y) + 0.35 to H
	var min_allowed_y := max_l0_walk_y + 0.35
	var band_top_y := clampf(min_allowed_y, min_allowed_y, H)
	var band_h := maxf(0.0, H - band_top_y)
	if band_h <= 0.0:
		return

	var start_x := 0.0
	if ConservatoryArt.has_assets():
		var cons_end := ConservatoryArt.slice_end_x(parent)
		if ConservatoryArt.draw_foreground_flora(self, parent, 0.0, cons_end, band_top_y, band_h):
			if cons_end >= W:
				return
			start_x = cons_end

	var tex: Texture2D = parent._art("prop_foreground.png")
	if tex == null:
		return

	# Tiled every 6 m (several sprites side by side)
	var tile_m: float = 6.0
	var tex_sz := tex.get_size()
	var x: float = start_x
	while x < W:
		var this_w: float = minf(tile_m, W - x)
		var sim_p := Vector2(x, band_top_y)
		var screen_p: Vector2 = parent.sim_to_screen(sim_p)
		var screen_w: float = this_w * parent.meter_to_pixels
		var screen_h: float = band_h * parent.meter_to_pixels
		var screen_rect := Rect2(screen_p, Vector2(screen_w, screen_h))

		var src_rect := Rect2(Vector2.ZERO, tex_sz)
		if this_w < tile_m:
			src_rect.size.x = tex_sz.x * (this_w / tile_m)

		draw_texture_rect_region(tex, screen_rect, src_rect, Color(0.55, 0.6, 0.55))
		x += tile_m
