extends PanelContainer

signal viewer_toggled(is_active: bool)

# Episodic engram memory bank visualizer (F2).
# Science register: shown only on request, same panel language as the science overlay.
# Content comes verbatim from the backend's recent_engrams; the cue icon is drawn from the
# observable shape/colour words of the decoded perceptual cue only.

var is_visible_viewer: bool = false
var _last_engram_count: int = 0
var _last_signature: String = ""
var _last_state: Dictionary = {}

@onready var lbl_header: Label = $VBox/HeaderLabel
@onready var scroll_box: ScrollContainer = $VBox/Scroll
@onready var container_cards: VBoxContainer = $VBox/Scroll/CardsContainer

const SHAPES := ["circle", "square", "triangle", "star"]
const COLORS := ["red", "blue", "green", "yellow"]
const ACCENT := Color("#2A9D8F")
const ACTIVE := Color("#E9C46A")
const TEXT_DIM := Color("#9AA5A0")
const BAR_HUNGER := Color("#E63946")
const BAR_ENERGY := Color("#F4A261")


func _ready() -> void:
	visible = is_visible_viewer
	var style := StyleBoxFlat.new()
	style.bg_color = Color(0.06, 0.09, 0.11, 0.92)
	style.border_color = ACCENT
	style.set_border_width_all(2)
	style.set_corner_radius_all(12)
	style.shadow_color = Color(0, 0, 0, 0.45)
	style.shadow_size = 12
	style.content_margin_left = 14
	style.content_margin_right = 14
	style.content_margin_top = 12
	style.content_margin_bottom = 12
	add_theme_stylebox_override("panel", style)
	if scroll_box:
		scroll_box.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	if container_cards:
		container_cards.add_theme_constant_override("separation", 6)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F2:
			toggle_viewer()


func engram_count() -> int:
	return _last_engram_count


func toggle_viewer() -> void:
	is_visible_viewer = not is_visible_viewer
	visible = is_visible_viewer
	_last_signature = ""
	viewer_toggled.emit(is_visible_viewer)
	if visible:
		update_memories(_last_state)


func update_memories(state: Dictionary) -> void:
	_last_state = state
	var recent_engrams: Array = state.get("recent_engrams", [])
	_last_engram_count = recent_engrams.size()
	if not visible:
		return

	var moch: Dictionary = state.get("mochling", {})
	var mem_count := int(moch.get("memory_bank_count", 0))
	var retrieved_ids := []
	for r in moch.get("retrieved_memories", []):
		if r is Dictionary and r.has("id"):
			retrieved_ids.append(str(r["id"]))

	if lbl_header:
		var actor: Dictionary = state.get("inspected_actor", {})
		var subject := "%s [%s]\n" % [actor.get("name", ""), actor.get("id", "")] if not actor.is_empty() else ""
		lbl_header.text = subject + "Episodic memory  ·  %d stored  ·  %d recalled now" % [mem_count, retrieved_ids.size()]

	# Rebuild cards only when content changes (keeps scroll position and avoids per-frame churn).
	var signature := JSON.stringify([recent_engrams, retrieved_ids])
	if signature == _last_signature or not container_cards:
		return
	_last_signature = signature

	for child in container_cards.get_children():
		child.queue_free()

	if recent_engrams.is_empty():
		var empty_lbl := Label.new()
		empty_lbl.text = "No memories yet.\nMemories form when the Mochling acts on an object."
		empty_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		empty_lbl.add_theme_color_override("font_color", TEXT_DIM)
		empty_lbl.add_theme_font_size_override("font_size", 12)
		container_cards.add_child(empty_lbl)
		return

	for eng in recent_engrams:
		container_cards.add_child(_build_card(eng, str(eng.get("id", "")) in retrieved_ids))


func _build_card(eng: Dictionary, is_active: bool) -> Control:
	var eid: String = str(eng.get("id", ""))
	var cue: String = str(eng.get("cue", "object"))
	var action: String = str(eng.get("action", "")).to_upper()
	var out: Dictionary = eng.get("outcome", {})
	var status: String = str(out.get("status", ""))
	var d_hunger := float(out.get("delta_hunger", 0.0))
	var d_energy := float(out.get("delta_energy", 0.0))
	var salience := float(eng.get("salience", 0.0))
	var ret_count := int(eng.get("retrieval_count", 0))

	var card := PanelContainer.new()
	card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var cs := StyleBoxFlat.new()
	cs.bg_color = Color(1, 1, 1, 0.045) if not is_active else Color(0.91, 0.77, 0.42, 0.10)
	cs.set_corner_radius_all(6)
	cs.border_width_left = 3
	cs.border_color = ACTIVE if is_active else Color(ACCENT, 0.55)
	cs.content_margin_left = 8
	cs.content_margin_right = 10
	cs.content_margin_top = 6
	cs.content_margin_bottom = 6
	card.add_theme_stylebox_override("panel", cs)

	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 8)
	card.add_child(row)

	row.add_child(_cue_icon(cue))

	var col := VBoxContainer.new()
	col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	col.add_theme_constant_override("separation", 1)
	row.add_child(col)

	var title := Label.new()
	title.text = "%s  %s" % [action, cue]
	title.add_theme_font_size_override("font_size", 13)
	title.add_theme_color_override("font_color", ACTIVE if is_active else Color("#E6ECE8"))
	title.clip_text = true
	col.add_child(title)

	var detail := Label.new()
	detail.text = _humanize_status(status) + ("   ·   recalled now" if is_active else "")
	detail.add_theme_font_size_override("font_size", 11)
	detail.add_theme_color_override("font_color", TEXT_DIM)
	detail.clip_text = true
	col.add_child(detail)

	var meters := HBoxContainer.new()
	meters.add_theme_constant_override("separation", 8)
	meters.add_child(_delta_meter("H", d_hunger, BAR_HUNGER))
	meters.add_child(_delta_meter("E", d_energy, BAR_ENERGY))
	col.add_child(meters)

	var side := VBoxContainer.new()
	side.custom_minimum_size = Vector2(78, 0)
	side.add_theme_constant_override("separation", 1)
	row.add_child(side)
	var id_num := eid.trim_prefix("eng_").lstrip("0")
	if id_num == "":
		id_num = "0"
	side.add_child(_small_label("#" + id_num, HORIZONTAL_ALIGNMENT_RIGHT))
	side.add_child(_small_label("sal %.2f" % salience, HORIZONTAL_ALIGNMENT_RIGHT))
	side.add_child(_small_label("recalled %d×" % ret_count, HORIZONTAL_ALIGNMENT_RIGHT))
	return card


func _small_label(text: String, align: HorizontalAlignment) -> Label:
	var l := Label.new()
	l.text = text
	l.horizontal_alignment = align
	l.add_theme_font_size_override("font_size", 10)
	l.add_theme_color_override("font_color", TEXT_DIM)
	return l


func _humanize_status(status: String) -> String:
	if status == "":
		return "outcome unknown"
	if status.begins_with("rejected_"):
		return "rejected: " + status.trim_prefix("rejected_").replace("_", " ")
	return status.replace("_", " ")


# Signed change meter: centre line at 0, bar grows left (decrease) or right (increase); full width = |Δ| 1.0.
func _delta_meter(label: String, delta: float, col: Color) -> Control:
	var box := HBoxContainer.new()
	box.add_theme_constant_override("separation", 4)
	box.add_child(_small_label("Δ%s %+.2f" % [label, delta], HORIZONTAL_ALIGNMENT_LEFT))
	var bar := Control.new()
	bar.custom_minimum_size = Vector2(36, 12)
	bar.draw.connect(func() -> void:
		var w := bar.size.x
		var mid := w * 0.5
		var y := bar.size.y * 0.5
		bar.draw_rect(Rect2(0, y - 2, w, 4), Color(1, 1, 1, 0.08))
		var len := clampf(absf(delta), 0.0, 1.0) * mid
		var x0 := mid if delta >= 0.0 else mid - len
		bar.draw_rect(Rect2(x0, y - 2, len, 4), col)
		bar.draw_line(Vector2(mid, y - 4), Vector2(mid, y + 4), Color(1, 1, 1, 0.35), 1.0)
	)
	box.add_child(bar)
	return box


func _cue_icon(cue: String) -> Control:
	var shape := ""
	var color_name := ""
	for word in cue.split(" "):
		if word in SHAPES:
			shape = word
		elif word in COLORS:
			color_name = word
	var holder := CenterContainer.new()
	holder.custom_minimum_size = Vector2(34, 34)
	var terr = get_node_or_null("../TerrariumView")
	if shape != "" and color_name != "" and terr and terr.has_method("_art"):
		var tex: Texture2D = terr._art("obj_" + shape + ".png")
		if tex != null:
			var atlas := AtlasTexture.new()
			atlas.atlas = tex
			var cw := tex.get_width() / 4.0
			atlas.region = Rect2(COLORS.find(color_name) * cw, 0, cw, tex.get_height())
			var tr := TextureRect.new()
			tr.texture = atlas
			tr.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
			tr.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
			tr.custom_minimum_size = Vector2(30, 30)
			holder.add_child(tr)
			return holder
	var dot := Label.new()
	dot.text = "·"
	dot.add_theme_color_override("font_color", TEXT_DIM)
	holder.add_child(dot)
	return holder
