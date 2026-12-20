extends RefCounted

# Screen-space illustration: two rooted, gently woven organic stems curving into a clear
# arch, harmonized with the Symbiotic Conservatory watercolor palette.
# Preserves exact foot/radius placement, scoring geometry, and quiet resting silhouette.
const INK := Color("#4A3B2B")
const STEM_DARK := Color("#5F724E")
const STEM_LIGHT := Color("#8BA06D")
const LEAF_DARK := Color("#627858")
const LEAF_LIGHT := Color("#A2B783")
const LEAF_VEIN := Color("#D1DCBA")
const GOLD := Color("#E6B86A")
const ROSE := Color("#C9786E")
const CREAM := Color("#F5ECD7")
const MOSS_BASE := Color("#556648")


static func flower(c: CanvasItem, at: Vector2, r: float, hue: Color) -> void:
	for i in 5:
		var p := at + Vector2.UP.rotated(TAU * i / 5.0) * r * 0.56
		c.draw_circle(p, r * 0.52, INK, true, -1.0, true)
		c.draw_circle(p, r * 0.44, hue, true, -1.0, true)
	c.draw_circle(at, r * 0.34, GOLD, true, -1.0, true)
	c.draw_circle(at + Vector2(-1, -1), r * 0.14, CREAM)


static func _leaf(c: CanvasItem, origin: Vector2, axis: Vector2, length: float, half_w: float, col: Color) -> void:
	var tip := origin + axis * length
	var mid := (origin + tip) * 0.5
	var w := axis.orthogonal() * half_w
	var poly := PackedVector2Array([origin, mid + w, tip, mid - w, origin])
	c.draw_colored_polygon(poly, col)
	c.draw_polyline(poly, INK, maxf(1.0, length * 0.08), true)
	c.draw_line(origin, origin + axis * (length * 0.72), LEAF_VEIN, 1.1, true)


static func _bud(c: CanvasItem, at: Vector2, r: float, lit: bool, col: Color) -> void:
	if lit:
		c.draw_circle(at, r * 1.9, Color(0.95, 0.80, 0.46, 0.24))
	# Two cupped sepals cradling a small organic bud
	var sep_l := PackedVector2Array([at + Vector2(-r * 0.9, r * 0.4), at + Vector2(0.0, r * 1.05), at + Vector2(0.0, -r * 0.4)])
	var sep_r := PackedVector2Array([at + Vector2(r * 0.9, r * 0.4), at + Vector2(0.0, r * 1.05), at + Vector2(0.0, -r * 0.4)])
	c.draw_colored_polygon(sep_l, STEM_DARK)
	c.draw_colored_polygon(sep_r, STEM_DARK)
	c.draw_circle(at, r, INK, true, -1.0, true)
	c.draw_circle(at, r * 0.78, GOLD if lit else col, true, -1.0, true)
	c.draw_circle(at + Vector2(-r * 0.26, -r * 0.26), r * 0.24, CREAM)


static func arch(c: CanvasItem, foot: Vector2, radius: float, state: Dictionary, coats: Array, t: float) -> void:
	var r := radius
	var center := foot + Vector2.UP * r * 0.68
	var bloom := bool(state.get("bloom", false))
	var left := bool(state.get("left", false))
	var right := bool(state.get("right", false))

	# Two braided organic stems gently spiraling around the arch centerline.
	var stem_a := PackedVector2Array()
	var stem_b := PackedVector2Array()
	var segs := 36
	for i in range(segs + 1):
		var u := float(i) / float(segs)
		var ang := PI * u
		var radial := Vector2.LEFT.rotated(ang)
		var base_p := center + radial * r
		# Subtle root flare settling seamlessly to the ground line
		var root_drop := pow(absf(u - 0.5) * 2.0, 3.0) * r * 0.44
		base_p.y += root_drop
		var twist := sin(u * TAU * 2.2) * r * 0.055
		stem_a.append(base_p + radial * twist)
		stem_b.append(base_p - radial * twist)

	stem_a.insert(0, foot + Vector2(-r * 0.98, 1.0))
	stem_b.insert(0, foot + Vector2(-r * 0.98, 1.0))
	stem_a.append(foot + Vector2(r * 0.98, 1.0))
	stem_b.append(foot + Vector2(r * 0.98, 1.0))

	# Flattened grounded mossy root cushions hugging the ground line
	for side in [-1.0, 1.0]:
		var fp := foot + Vector2(side * r * 0.98, 1.0)
		var pts := PackedVector2Array()
		for k in range(12):
			var a := PI + PI * float(k) / 11.0
			pts.append(fp + Vector2(cos(a) * r * 0.28, sin(a) * r * 0.14))
		c.draw_colored_polygon(pts, MOSS_BASE)

	# Draw intertwined stems with soft sepia outlines
	c.draw_polyline(stem_a, INK, maxf(2.0, r * 0.15), true)
	c.draw_polyline(stem_a, STEM_DARK, maxf(1.2, r * 0.092), true)
	c.draw_polyline(stem_b, INK, maxf(2.0, r * 0.14), true)
	c.draw_polyline(stem_b, STEM_LIGHT, maxf(1.2, r * 0.082), true)

	# Sparse botanical leaves framing the clear opening + buds / opening blossoms
	for side in [-1.0, 1.0]:
		var lit := left if side < 0 else right
		for i in 4:
			var dir := Vector2.UP.rotated(side * (0.34 + 0.48 * i))
			var origin := center + dir * r * 0.98
			if i == 3:
				origin = foot + Vector2(side * r * 0.98, -r * 0.18)
			var axis := dir.rotated(side * -0.58)
			_leaf(c, origin, axis, r * (0.38 if i % 2 == 0 else 0.32), r * 0.125, LEAF_LIGHT if i % 2 else LEAF_DARK)

		var berry := center + Vector2(side * 0.72, -0.68) * r
		if bloom:
			var idx := 0 if side < 0 else 1
			flower(c, berry, r * 0.36, ROSE if coats.is_empty() else coats[idx % coats.size()])
		else:
			_bud(c, berry, r * 0.24, lit, ROSE)
			if not lit and not state.is_empty():
				var p := foot + Vector2(side * (1.68 + 0.08 * sin(t * 3.5)), -0.38) * r
				var arrow := PackedVector2Array([p + Vector2(side, -1) * r * 0.18, p, p + Vector2(side, 1) * r * 0.18])
				c.draw_polyline(arrow, INK, 5.0, true)
				c.draw_polyline(arrow, CREAM, 2.5, true)

	if bloom:
		flower(c, center + Vector2.UP * r, r * 0.40, CREAM)
		for i in 5:
			var p := center + Vector2.UP.rotated((i - 2) * 0.46) * r * (1.52 + 0.06 * sin(t * 2.6 + i))
			var star := Vector2.UP * (2.2 + 0.8 * sin(t * 2.6 + i))
			c.draw_line(p - star, p + star, CREAM, 1.6, true)
			c.draw_line(p - star.orthogonal(), p + star.orthogonal(), CREAM, 1.6, true)
