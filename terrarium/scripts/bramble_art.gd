extends RefCounted

# Screen-space illustration harmonized with the Symbiotic Conservatory palette.
# Physics and touch attribution live on the server.
const INK := Color("#4A3B2B")
const GOLD := Color("#E6B86A")
const ROSE := Color("#C9786E")
const CREAM := Color("#F5ECD7")


static func flower(c: CanvasItem, at: Vector2, r: float, hue: Color) -> void:
	for i in 5:
		var p := at + Vector2.UP.rotated(TAU * i / 5.0) * r * 0.58
		c.draw_circle(p, r * 0.57, INK, true, -1.0, true)
		c.draw_circle(p, r * 0.48, hue, true, -1.0, true)
	c.draw_circle(at, r * 0.38, GOLD, true, -1.0, true)
	c.draw_circle(at + Vector2(-1, -1), r * 0.16, CREAM)


static func arch(c: CanvasItem, foot: Vector2, radius: float, state: Dictionary, coats: Array, t: float) -> void:
	var r := radius
	var center := foot + Vector2.UP * r * 0.68
	var bloom := bool(state.get("bloom", false))
	var left := bool(state.get("left", false))
	var right := bool(state.get("right", false))
	var path := PackedVector2Array([foot + Vector2.LEFT * r])
	for i in 33:
		path.append(center + Vector2.LEFT.rotated(PI * i / 32.0) * r)
	path.append(foot + Vector2.RIGHT * r)
	c.draw_polyline(path, INK, r * 0.21, true)
	c.draw_polyline(path, Color("#7A8F63"), r * 0.132, true)
	for side in [-1.0, 1.0]:
		var lit := left if side < 0 else right
		for i in 5:
			var dir := Vector2.UP.rotated(side * (0.25 + 0.41 * i))
			var origin := center + dir * r
			if i == 4:
				origin = foot + Vector2(side, -0.18) * r
			var axis := dir.rotated(side * -0.52)
			var tip := origin + axis * r * 0.47
			var mid := (origin + tip) * 0.5
			var width := axis.orthogonal() * r * 0.15
			var leaf := PackedVector2Array([origin, mid + width, tip, mid - width, origin])
			c.draw_colored_polygon(leaf, Color("#9CB37B") if i % 2 else Color("#627858"))
			c.draw_polyline(leaf, INK, maxf(1, r * 0.04), true)
			c.draw_line(origin, mid, Color("#CBD7A8"), 1.2, true)
		var berry := center + Vector2(side * 0.74, -0.7) * r
		if bloom:
			var idx := 0 if side < 0 else 1
			flower(c, berry, r * 0.37, ROSE if coats.is_empty() else coats[idx % coats.size()])
		else:
			if lit:
				c.draw_circle(berry, r * 0.48, Color(0.95, 0.80, 0.46, 0.26))
			c.draw_circle(berry, r * 0.27, INK, true, -1.0, true)
			c.draw_circle(berry, r * 0.20, GOLD if lit else ROSE, true, -1.0, true)
			c.draw_circle(berry - Vector2.ONE * r * 0.067, r * 0.062, CREAM)
			if not lit and not state.is_empty():
				var p := foot + Vector2(side * (1.72 + 0.1 * sin(t * 4)), -0.38) * r
				var arrow := PackedVector2Array([p + Vector2(side, -1)*r*0.2, p, p + Vector2(side, 1)*r*0.2])
				c.draw_polyline(arrow, INK, 6, true)
				c.draw_polyline(arrow, CREAM, 3, true)
	if bloom:
		flower(c, center + Vector2.UP * r, r * 0.42, CREAM)
		for i in 5:
			var p := center + Vector2.UP.rotated((i-2)*0.46) * r * (1.58 + 0.08*sin(t*3+i))
			var star := Vector2.UP * (2.5 + sin(t*3+i))
			c.draw_line(p-star,p+star,CREAM,2,true)
			c.draw_line(p-star.orthogonal(),p+star.orthogonal(),CREAM,2,true)
