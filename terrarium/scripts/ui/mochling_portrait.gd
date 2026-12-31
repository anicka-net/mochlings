class_name MochlingPortrait
extends Control

const _BotanicalTheme = preload("res://scripts/ui/botanical_theme.gd")

## Reusable live Mochling portrait medallion / oval rendered from the actual
## creature sprite layers + expressed genetic coat color & pattern allele.

const _BODY_ADULT_PATH := "res://art/creature/part_bodyhead.png"
const _BODY_JUV_PATH := "res://art/creature/part_bodyhead_juvenile.png"
const _EAR_PATH := "res://art/creature/part_ear.png"
const _PATTERN_PATHS := {
	"spotted": "res://art/creature/part_pattern_mask.png",
	"saddle": "res://art/creature/part_pattern_saddle.png",
	"starry": "res://art/creature/part_pattern_starry.png",
	"striped": "res://art/creature/part_pattern_striped.png",
}

static var _tex_cache: Dictionary = {}

var coat_color: Color = Color("#9CDCB4")
var pattern_name: String = "spotted"
var is_juvenile: bool = false
var energy_ratio: float = 1.0
var is_selected: bool = false
var is_sleeping: bool = false
var is_hovered: bool = false
var night_factor: float = 0.0
var show_vitality_ring: bool = true


func _ready() -> void:
	mouse_entered.connect(func() -> void:
		is_hovered = true
		queue_redraw()
	)
	mouse_exited.connect(func() -> void:
		is_hovered = false
		queue_redraw()
	)


func configure_from_actor(actor: Dictionary, selected: bool, nf: float) -> void:
	var st = actor.get("state", {})
	var st_dict: Dictionary = st if st is Dictionary else {}
	var app = st_dict.get("appearance", actor.get("appearance", {}))
	var app_dict: Dictionary = app if app is Dictionary else {}
	var lineage = actor.get("lineage", {})
	var lin_dict: Dictionary = lineage if lineage is Dictionary else {}
	var lin_traits = lin_dict.get("traits", {})
	var lin_traits_dict: Dictionary = lin_traits if lin_traits is Dictionary else {}

	var coat_hex := ""
	for candidate in [
		app_dict.get("base_color", ""),
		app_dict.get("coat_hex", ""),
		app_dict.get("primary_color", ""),
		lin_traits_dict.get("coat", ""),
		actor.get("coat_hex", ""),
	]:
		var s := str(candidate).strip_edges()
		if not s.is_empty() and Color.html_is_valid(s):
			coat_hex = s
			break
	if coat_hex.is_empty():
		coat_hex = "#9CDCB4"
	coat_color = Color(coat_hex)

	var pat_raw = app_dict.get("pattern", app_dict.get("pattern_type", actor.get("pattern", "spotted")))
	pattern_name = str(pat_raw).to_lower()

	var stage := str(lin_dict.get("stage", actor.get("life_stage", actor.get("stage", "adult")))).to_lower()
	is_juvenile = (stage == "juvenile" or stage == "baby" or stage == "hatchling")

	var body = st_dict.get("body", actor.get("body", {}))
	if body is Dictionary:
		energy_ratio = clampf(float(body.get("energy", 1.0)), 0.0, 1.0)
	else:
		energy_ratio = clampf(float(actor.get("energy", 1.0)), 0.0, 1.0)
	is_sleeping = bool(st_dict.get("is_sleeping", actor.get("is_sleeping", false)))
	is_selected = selected
	night_factor = clampf(nf, 0.0, 1.0)
	queue_redraw()


static func _get_tex(path: String) -> Texture2D:
	if _tex_cache.has(path):
		return _tex_cache[path]
	var tex: Texture2D = null
	if ResourceLoader.exists(path):
		tex = load(path) as Texture2D
	if tex == null:
		var abs_path := ProjectSettings.globalize_path(path)
		if FileAccess.file_exists(abs_path):
			var img := Image.load_from_file(abs_path)
			if img != null and not img.is_empty():
				tex = ImageTexture.create_from_image(img)
	_tex_cache[path] = tex
	return tex


func _draw() -> void:
	var tok := _BotanicalTheme.tokens(night_factor)
	var center := size * 0.5
	var radius := minf(size.x, size.y) * 0.5 - 2.0
	if radius <= 4.0:
		return

	# Soft medallion background
	var bg_col: Color = tok["bg_card"]
	if is_hovered and not is_selected:
		bg_col = tok["bg_hover"]
	draw_circle(center, radius, bg_col)

	# Subtle botanical inner tint
	var inner_tint: Color = coat_color.lerp(bg_col, 0.78)
	draw_circle(center, radius - 2.5, inner_tint)

	# Render actual sprite layers at their true natural aspect ratio inside the medallion
	var body_tex := _get_tex(_BODY_JUV_PATH if is_juvenile else _BODY_ADULT_PATH)
	var ear_tex := _get_tex(_EAR_PATH)

	var tint := coat_color.lerp(Color.WHITE, 0.08)
	if is_sleeping:
		tint = tint.lerp(Color(0.75, 0.80, 0.92), 0.20)

	if body_tex != null:
		var b_aspect := float(body_tex.get_height()) / maxf(1.0, float(body_tex.get_width()))
		var bw := radius * 1.54
		var bh := bw * b_aspect
		var sprite_rect := Rect2(center - Vector2(bw * 0.50, bh * 0.44), Vector2(bw, bh))
		if ear_tex != null:
			var e_aspect := float(ear_tex.get_width()) / maxf(1.0, float(ear_tex.get_height()))
			var eh := radius * 0.66
			var ew := eh * e_aspect
			var ear_pos := Vector2(sprite_rect.position.x + bw * 0.52 - ew * 0.5, sprite_rect.position.y - eh * 0.48)
			draw_texture_rect(ear_tex, Rect2(ear_pos, Vector2(ew, eh)), false, tint.darkened(0.08))
		draw_texture_rect(body_tex, sprite_rect, false, tint)
		# Warm glossy dark eye + soft rosy cheek + tiny smile-seam aligned cleanly to the head
		var p_eye := sprite_rect.position + Vector2(bw * 0.78, bh * 0.46)
		var p_er := maxf(2.1, radius * 0.115)
		draw_circle(p_eye + Vector2(-p_er * 0.8, p_er * 1.05), p_er * 0.95, Color(0.92, 0.50, 0.46, 0.36))
		if is_sleeping:
			draw_line(p_eye + Vector2(-p_er, 0.3), p_eye + Vector2(p_er, 0.1), Color("#2B1F1B"), 1.5, true)
		else:
			draw_circle(p_eye, p_er, Color("#241915"))
			draw_circle(p_eye + Vector2(p_er * 0.32, -p_er * 0.35), p_er * 0.34, Color(1.0, 0.99, 0.94, 0.95))
	else:
		# Clean fallback silhouette in headless/minimal environments without art
		draw_circle(center + Vector2(0, 2), radius * 0.52, tint)
		draw_circle(center + Vector2(radius * 0.22, -1), radius * 0.10, Color(0.16, 0.28, 0.26))

	# Outer rim
	var rim_col: Color = tok["border_accent"] if (is_selected or is_hovered) else tok["border"]
	var rim_w: float = 2.6 if is_selected else 1.5
	draw_arc(center, radius, 0.0, TAU, 40, rim_col, rim_w, true)

	# Subtle vitality arc on the outer edge
	if show_vitality_ring:
		var vit_col: Color = tok["accent_moss"] if energy_ratio > 0.30 else tok["accent_warn"]
		var start_a := -PI * 0.5
		var end_a := start_a + TAU * clampf(energy_ratio, 0.05, 1.0)
		draw_arc(center, radius - 2.6, start_a, end_a, 32, vit_col, 2.0, true)

	# Quiet sleep dot badge
	if is_sleeping:
		var badge_pos := center + Vector2(radius * 0.65, -radius * 0.65)
		draw_circle(badge_pos, 5.0, tok["bg_panel"])
		draw_arc(badge_pos, 5.0, 0.0, TAU, 16, tok["accent_amber"], 1.2, true)
		draw_circle(badge_pos, 2.0, tok["accent_amber"])
