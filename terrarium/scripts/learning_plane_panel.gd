extends PanelContainer

signal plane_toggled(is_active: bool)

# Learning plane decision timeline (F3). Developer telemetry, MVP-0.14 slice 2.
# Strictly read-only: renders the protocol v1.4 learning_plane view verbatim.
# Verb rows show raw probabilities (dim, thin bar) against post-mask
# probabilities (accent, thick bar); decision summaries keep the proposed
# brain selection even when validation clamped execution (docs/learning_plane.md).
# No privileged labels ever appear here: the panel reuses only observables
# and science telemetry that already crossed the IPC boundary.

var is_visible_plane: bool = false

var _last_signature: String = ""
var _last_state: Dictionary = {}
var _decision_count: int = 0
var _rendered_cards: int = 0
var _decision_texts: Array = []
var _engram_text: String = ""
var _consolidation_texts: Array = []
var _note_text: String = ""
var _built_ui: bool = false
var _lbl_header: Label
var _scroll_box: ScrollContainer
var _cards: VBoxContainer

const InspectorStyle = preload("res://scripts/inspector_panel_style.gd")

const ACCENT := Color("#2A9D8F")
const ACTIVE := Color("#E9C46A")
const TEXT_DIM := Color("#9AA5A0")
const TEXT_MAIN := Color("#E6ECE8")
const WARN := Color("#E76F51")
const BAR_MAX_PX := 46.0
const FLAT_EPSILON := 0.05
const VERBS := ["look", "approach", "retreat", "eat", "wait"]
const LEGACY_NOTE := "This server predates protocol v1.4; update the backend to see the learning plane."
const FLAT_NOTE := "Flat probability trace: no strong preference this tick. Honest data, not a story."


func _ready() -> void:
	_build_ui()
	visible = is_visible_plane
	_apply_viewport_layout()
	if not get_viewport().size_changed.is_connected(_apply_viewport_layout):
		get_viewport().size_changed.connect(_apply_viewport_layout)


func _apply_viewport_layout(viewport_size: Vector2 = Vector2.ZERO) -> void:
	var vp: Vector2 = viewport_size if viewport_size != Vector2.ZERO else get_viewport_rect().size
	if vp.x <= 0.0 or vp.y <= 0.0:
		return
	var max_bottom: float = maxf(offset_top + 120.0, vp.y - 118.0)
	if offset_bottom > max_bottom:
		offset_bottom = max_bottom


# Frosted instrument look shared with the memory viewer: same panel language,
# same dim science typography. Children are built in code so the scene keeps
# a single hidden PanelContainer node.
func _build_ui() -> void:
	if _built_ui:
		return
	_built_ui = true
	add_theme_stylebox_override("panel", InspectorStyle.make_panel_stylebox())

	var vbox := VBoxContainer.new()
	vbox.name = "VBox"
	add_child(vbox)

	_lbl_header = Label.new()
	_lbl_header.name = "HeaderLabel"
	_lbl_header.text = "Learning plane"
	_lbl_header.add_theme_font_size_override("font_size", 14)
	vbox.add_child(_lbl_header)

	_scroll_box = ScrollContainer.new()
	_scroll_box.name = "Scroll"
	_scroll_box.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_scroll_box.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	InspectorStyle.style_scrollbar(_scroll_box)
	vbox.add_child(_scroll_box)

	_cards = VBoxContainer.new()
	_cards.name = "CardsContainer"
	_cards.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_cards.add_theme_constant_override("separation", 6)
	_scroll_box.add_child(_cards)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F3:
			toggle_plane()


func toggle_plane() -> void:
	is_visible_plane = not is_visible_plane
	visible = is_visible_plane
	_last_signature = ""
	plane_toggled.emit(is_visible_plane)
	if visible:
		update_learning_plane(_last_state)


func update_learning_plane(state: Dictionary) -> void:
	_last_state = state
	var plane_raw = state.get("learning_plane", null)
	var has_plane: bool = plane_raw is Dictionary
	var plane := _plane_of(state)
	var decisions: Array = _array_of(plane.get("decision_history", []))
	var engram: Dictionary = _dict_of(plane.get("last_engram_write", null))
	var consolidations: Array = _array_of(plane.get("consolidation_events", []))
	_decision_count = decisions.size()
	if not visible or not _built_ui:
		return
	var actor: Dictionary = state.get("inspected_actor", {})
	var subject := "%s [%s]\n" % [actor.get("name", ""), actor.get("id", "")] if not actor.is_empty() else ""
	var signature := JSON.stringify([actor, plane])
	if signature == _last_signature:
		return
	_last_signature = signature
	_decision_texts = []
	_consolidation_texts = []
	_engram_text = ""
	_note_text = ""
	_rendered_cards = 0
	for child in _cards.get_children():
		child.queue_free()

	if not has_plane:
		_note_text = LEGACY_NOTE
		if _lbl_header:
			_lbl_header.text = subject + "Learning plane"
		_cards.add_child(_note_label(LEGACY_NOTE))
		return

	if _lbl_header:
		var noun := "consolidation" if consolidations.size() == 1 else "consolidations"
		_lbl_header.text = subject + "Learning plane  ·  %d decisions  ·  %d %s" % [decisions.size(), consolidations.size(), noun]

	if decisions.is_empty() and engram.is_empty() and consolidations.is_empty():
		_note_text = "No learning telemetry yet in this timeline."
		_cards.add_child(_note_label(_note_text))
		return

	for d in decisions:
		_decision_texts.append(_decision_summary(d))
		_cards.add_child(_decision_card(d))
	if not engram.is_empty():
		_engram_text = _engram_summary(engram)
		_cards.add_child(_engram_card(_engram_text))
	for c in consolidations:
		_consolidation_texts.append(_consolidation_summary(c))
		_cards.add_child(_consolidation_card(str(_consolidation_texts.back())))
	if not decisions.is_empty() and _is_flat_trace(decisions.back()):
		_note_text = FLAT_NOTE
		_cards.add_child(_note_label(FLAT_NOTE))


# Accessors used by the main scene wiring and the headless validator.
func decision_count() -> int:
	return _decision_count


func rendered_card_count() -> int:
	return _rendered_cards


func decision_text(i: int) -> String:
	if i >= 0 and i < _decision_texts.size():
		return str(_decision_texts[i])
	return ""


func engram_write_text() -> String:
	return _engram_text


func consolidation_text(i: int) -> String:
	if i >= 0 and i < _consolidation_texts.size():
		return str(_consolidation_texts[i])
	return ""


func plane_note_text() -> String:
	return _note_text


# One summary line per decision. VERB and target keep the proposed brain
# selection; the humanized status shows what the validator did with it.
func _decision_summary(d: Dictionary) -> String:
	var mode := "exploit"
	if bool(d.get("exploration_fired", false)):
		mode = "exploratory"
	var wrote := _safe_str(d.get("memory_written", ""))
	if wrote == "":
		wrote = "none"
	var summary := "T%d  %s %s  ·  %s  ·  %s  ·  recalled %d  ·  wrote %s" % [
		int(d.get("tick", 0)),
		_safe_str(d.get("selected_verb", "wait")).to_upper(),
		_safe_str(d.get("target_id", "")),
		_humanize_status(_safe_str(d.get("action_status", ""))),
		mode,
		_array_of(d.get("retrieved_memories", [])).size(),
		wrote,
	]
	var exec_source: String = _safe_str(d.get("execution_source", ""))
	if exec_source in ["physiology", "family"]:
		var exec_verb := "WAIT"
		var exec_act = d.get("executed_action", null)
		if exec_act is Dictionary:
			exec_verb = _safe_str(exec_act.get("verb", "wait")).to_upper()
		summary += "  ·  executed: %s (%s)" % [exec_verb, exec_source]
	return summary


func _decision_card(d: Dictionary) -> Control:
	var card := PanelContainer.new()
	card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var cs := StyleBoxFlat.new()
	cs.bg_color = Color(1, 1, 1, 0.045)
	cs.set_corner_radius_all(6)
	cs.border_width_left = 3
	var rejected: bool = _safe_str(d.get("action_status", "")).begins_with("rejected_")
	cs.border_color = WARN if rejected else Color(ACCENT, 0.55)
	cs.content_margin_left = 8
	cs.content_margin_right = 10
	cs.content_margin_top = 6
	cs.content_margin_bottom = 6
	card.add_theme_stylebox_override("panel", cs)

	var col := VBoxContainer.new()
	col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	col.add_theme_constant_override("separation", 2)
	card.add_child(col)

	var title := Label.new()
	title.text = _decision_summary(d)
	title.add_theme_font_size_override("font_size", 12)
	title.add_theme_color_override("font_color", TEXT_MAIN)
	title.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	col.add_child(title)

	var raw_probs := _dict_of(d.get("raw_verb_probs", {}))
	var post_probs := _dict_of(d.get("post_mask_verb_probs", {}))
	for verb in _verb_keys(raw_probs, post_probs):
		col.add_child(_verb_row(str(verb), _float_of(raw_probs.get(verb, 0.0)), _float_of(post_probs.get(verb, 0.0))))
	_rendered_cards += 1
	return card


# Raw (dim, thin) vs post-mask (accent, thick) probability bars, verbatim
# from the telemetry: the panel never rescales or editorializes them.
func _verb_row(verb: String, raw: float, post: float) -> Control:
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 6)
	var name_lbl := Label.new()
	name_lbl.text = verb
	name_lbl.custom_minimum_size = Vector2(58, 14)
	name_lbl.add_theme_font_size_override("font_size", 10)
	name_lbl.add_theme_color_override("font_color", TEXT_DIM)
	row.add_child(name_lbl)
	var raw_bar := ColorRect.new()
	raw_bar.color = Color(ACCENT, 0.35)
	raw_bar.custom_minimum_size = Vector2(clampf(raw, 0.0, 1.0) * BAR_MAX_PX, 3)
	row.add_child(raw_bar)
	var post_bar := ColorRect.new()
	post_bar.color = ACCENT
	post_bar.custom_minimum_size = Vector2(clampf(post, 0.0, 1.0) * BAR_MAX_PX, 6)
	row.add_child(post_bar)
	return row


# The backend vocabulary can change (debug_overlay falls back to five verbs
# only when keys are missing); rows follow whatever the telemetry supplies.
func _verb_keys(raw: Dictionary, post: Dictionary) -> Array:
	var keys: Array = []
	for verb in raw.keys():
		if not keys.has(verb):
			keys.append(verb)
	for verb in post.keys():
		if not keys.has(verb):
			keys.append(verb)
	if keys.is_empty():
		return VERBS
	keys.sort()
	return keys


func _engram_summary(w: Dictionary) -> String:
	return "T%d  %s %s  ·  %s  ·  %s  ·  h %+.2f e %+.2f r %.2f s %.2f" % [
		int(w.get("tick", 0)),
		_safe_str(w.get("action_verb", "")).to_upper(),
		_safe_str(w.get("target_id", "")),
		_safe_str(w.get("cue", "")),
		_humanize_status(_safe_str(w.get("outcome_status", ""))),
		_float_of(w.get("delta_hunger", 0.0)),
		_float_of(w.get("delta_energy", 0.0)),
		_float_of(w.get("reward", 0.0)),
		_float_of(w.get("salience", 0.0)),
	]


func _engram_card(text: String) -> Control:
	var card := PanelContainer.new()
	card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var cs := StyleBoxFlat.new()
	cs.bg_color = Color(0.91, 0.77, 0.42, 0.10)
	cs.set_corner_radius_all(6)
	cs.border_width_left = 3
	cs.border_color = ACTIVE
	cs.content_margin_left = 8
	cs.content_margin_right = 10
	cs.content_margin_top = 6
	cs.content_margin_bottom = 6
	card.add_theme_stylebox_override("panel", cs)
	var lbl := Label.new()
	lbl.text = text
	lbl.add_theme_font_size_override("font_size", 12)
	lbl.add_theme_color_override("font_color", TEXT_MAIN)
	lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	card.add_child(lbl)
	_rendered_cards += 1
	return card


func _consolidation_summary(c: Dictionary) -> String:
	return "NIGHT  T%d  #%d  ·  merged %d  ·  consolidated %d  ·  pruned %d  ·  bank %d" % [
		int(c.get("tick", 0)),
		int(c.get("consolidation_index", 0)),
		int(c.get("merged_count", 0)),
		int(c.get("consolidated_count", 0)),
		int(c.get("pruned_count", 0)),
		int(c.get("remaining_count", 0)),
	]


func _consolidation_card(text: String) -> Control:
	var card := PanelContainer.new()
	card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var cs := StyleBoxFlat.new()
	cs.bg_color = Color(1, 1, 1, 0.03)
	cs.set_corner_radius_all(6)
	cs.border_width_left = 3
	cs.border_color = Color(ACCENT, 0.35)
	cs.content_margin_left = 8
	cs.content_margin_right = 10
	cs.content_margin_top = 6
	cs.content_margin_bottom = 6
	card.add_theme_stylebox_override("panel", cs)
	var lbl := Label.new()
	lbl.text = text
	lbl.add_theme_font_size_override("font_size", 12)
	lbl.add_theme_color_override("font_color", TEXT_DIM)
	lbl.clip_text = true
	card.add_child(lbl)
	_rendered_cards += 1
	return card


# A trace with no spread is honest boring data: caption it, never story it.
func _is_flat_trace(d: Dictionary) -> bool:
	var probs := _dict_of(d.get("post_mask_verb_probs", {}))
	var verb_list: Array = probs.keys()
	if verb_list.is_empty():
		verb_list = VERBS
	var values: Array = []
	for verb in verb_list:
		values.append(_float_of(probs.get(verb, 0.0)))
	if values.is_empty():
		return false
	return float(values.max()) - float(values.min()) < FLAT_EPSILON


func _note_label(text: String) -> Label:
	var lbl := Label.new()
	lbl.text = text
	lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	lbl.add_theme_font_size_override("font_size", 11)
	lbl.add_theme_color_override("font_color", TEXT_DIM)
	return lbl


func _plane_of(state: Dictionary) -> Dictionary:
	var plane = state.get("learning_plane", null)
	if plane is Dictionary:
		return plane
	return {}


func _array_of(v) -> Array:
	if v is Array:
		return v
	return []


func _dict_of(v) -> Dictionary:
	if v is Dictionary:
		return v
	return {}


func _float_of(v) -> float:
	if v is float or v is int:
		return float(v)
	return 0.0


func _safe_str(v) -> String:
	if v == null:
		return ""
	return str(v)


func _humanize_status(status: String) -> String:
	if status == "":
		return "outcome unknown"
	if status.begins_with("rejected_"):
		return "rejected: " + status.trim_prefix("rejected_").replace("_", " ")
	return status.replace("_", " ")
