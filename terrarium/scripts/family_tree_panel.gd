extends PanelContainer

# FamilyTreePanel: cozy mossy-stone Family Tree & Morph Codex panel.
#
# Tab 1 (Family Tree) renders every live Mochling plus archived records from
# the authoritative world state, grouped into generation rows, with Select
# (live) and Restore (archived) actions.
# Tab 2 (Morph Codex) is purely observational: it tracks which coat morphs
# the player has actually seen in this world. Zero hidden scores, zero
# privileged simulation data, zero invented narrative.
#
# Architectural invariants:
# - Presentation-only: nothing here recomputes or mutates simulation truth.
# - Emits select_actor_requested / restore_actor_requested; main.gd routes
#   them through the typed command path (never fabricates success).

signal select_actor_requested(mochling_id: String)
signal restore_actor_requested(mochling_id: String)

const PATTERN_TYPES := ["dappled", "striped", "saddle", "starry"]
const EAR_TYPES := ["tuft", "round", "floppy"]
const TAIL_TYPES := ["puff", "slim", "curled"]

const COL_BG := Color(0.11, 0.145, 0.12, 0.96)
const COL_BORDER := Color("#5B6D54")
const COL_CARD_BG := Color(0.145, 0.175, 0.15, 0.85)
const COL_TEXT := Color("#EBE4D4")
const COL_TEXT_DIM := Color("#8E9488")
const COL_TEXT_SOFT := Color("#C9C4B6")
const COL_GOLD := Color("#DFAC5A")
const COL_MOSS_GOLD := Color("#D9C27A")
const COL_SWATCH_BORDER := Color(0.0, 0.0, 0.0, 0.45)

var _active_tab: String = "tree"
var _selected_id: String = ""
var _world_id: String = ""
# Session-scoped codex discovery sets; reset only via clear_codex() or a
# world_id change, so morphs stay discovered across panel close/reopen.
var _discovered_patterns: Dictionary = {}
var _discovered_ears: Dictionary = {}
var _discovered_tails: Dictionary = {}
var _discovered_coats: Dictionary = {}

var _lbl_title: Label = null
var _btn_tab_tree: Button = null
var _btn_tab_codex: Button = null
var _btn_close: Button = null
var _tree_tab: Control = null
var _tree_rows: VBoxContainer = null
var _codex_tab: Control = null
var _codex_rows: VBoxContainer = null
var _tree_signature: String = ""
var _codex_signature: String = ""
var _tree_node_count: int = 0


func _init() -> void:
	name = "FamilyTreePanel"
	visible = false
	custom_minimum_size = Vector2(560, 380)

	var style := StyleBoxFlat.new()
	style.bg_color = COL_BG
	style.border_color = COL_BORDER
	style.set_border_width_all(1)
	style.set_corner_radius_all(10)
	style.shadow_color = Color(0.0, 0.0, 0.0, 0.40)
	style.shadow_size = 12
	style.content_margin_left = 14
	style.content_margin_right = 14
	style.content_margin_top = 10
	style.content_margin_bottom = 10
	add_theme_stylebox_override("panel", style)

	var vbox := VBoxContainer.new()
	vbox.name = "RootVBox"
	vbox.add_theme_constant_override("separation", 8)
	add_child(vbox)

	# --- Header: title, tab toggles, close ---
	var header := HBoxContainer.new()
	header.name = "HeaderRow"
	header.add_theme_constant_override("separation", 8)
	vbox.add_child(header)

	_lbl_title = Label.new()
	_lbl_title.name = "LblTitle"
	_lbl_title.text = "Family Tree & Morph Codex"
	_lbl_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_title.add_theme_color_override("font_color", COL_TEXT)
	_lbl_title.add_theme_font_size_override("font_size", 14)
	header.add_child(_lbl_title)

	var tab_group := ButtonGroup.new()
	_btn_tab_tree = _make_tab_button("Family Tree", tab_group)
	_btn_tab_tree.name = "BtnTabTree"
	_btn_tab_tree.set_pressed_no_signal(true)
	_btn_tab_tree.toggled.connect(func(on: bool) -> void:
		if on:
			_set_active_tab("tree"))
	header.add_child(_btn_tab_tree)

	_btn_tab_codex = _make_tab_button("Morph Codex", tab_group)
	_btn_tab_codex.name = "BtnTabCodex"
	_btn_tab_codex.toggled.connect(func(on: bool) -> void:
		if on:
			_set_active_tab("codex"))
	header.add_child(_btn_tab_codex)

	_btn_close = Button.new()
	_btn_close.name = "BtnClose"
	_btn_close.text = "Close"
	_btn_close.custom_minimum_size = Vector2(64, 24)
	_btn_close.pressed.connect(func() -> void: visible = false)
	header.add_child(_btn_close)

	# --- Tab 1: Family Tree ---
	_tree_tab = VBoxContainer.new()
	_tree_tab.name = "TreeTab"
	_tree_tab.size_flags_vertical = Control.SIZE_EXPAND_FILL
	vbox.add_child(_tree_tab)

	var tree_scroll := ScrollContainer.new()
	tree_scroll.name = "TreeScroll"
	tree_scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	tree_scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_tree_tab.add_child(tree_scroll)

	_tree_rows = VBoxContainer.new()
	_tree_rows.name = "TreeRows"
	_tree_rows.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_tree_rows.add_theme_constant_override("separation", 10)
	tree_scroll.add_child(_tree_rows)

	# --- Tab 2: Morph Codex ---
	_codex_tab = VBoxContainer.new()
	_codex_tab.name = "CodexTab"
	_codex_tab.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_codex_tab.visible = false
	vbox.add_child(_codex_tab)

	var codex_scroll := ScrollContainer.new()
	codex_scroll.name = "CodexScroll"
	codex_scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	codex_scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_codex_tab.add_child(codex_scroll)

	_codex_rows = VBoxContainer.new()
	_codex_rows.name = "CodexRows"
	_codex_rows.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_codex_rows.add_theme_constant_override("separation", 8)
	codex_scroll.add_child(_codex_rows)


func _make_tab_button(text: String, group: ButtonGroup) -> Button:
	var b := Button.new()
	b.text = text
	b.toggle_mode = true
	b.button_group = group
	b.custom_minimum_size = Vector2(0, 24)
	b.tooltip_text = "Switch panel tab"
	return b


func _make_label(text: String, color: Color, font_size: int) -> Label:
	var l := Label.new()
	l.text = text
	l.add_theme_color_override("font_color", color)
	l.add_theme_font_size_override("font_size", font_size)
	return l


# --- Public API ---------------------------------------------------------------

func open_panel(tab: String = "tree") -> void:
	visible = true
	_set_active_tab(tab)


func get_active_tab() -> String:
	return _active_tab


func get_tree_node_count() -> int:
	return _tree_node_count


func get_codex_summary() -> Dictionary:
	return {
		"patterns": _category_summary(PATTERN_TYPES, _discovered_patterns),
		"ears": _category_summary(EAR_TYPES, _discovered_ears),
		"tails": _category_summary(TAIL_TYPES, _discovered_tails),
		"coats": {"count": _discovered_coats.size(), "colors": _discovered_coats.keys()},
	}


func clear_codex() -> void:
	_discovered_patterns.clear()
	_discovered_ears.clear()
	_discovered_tails.clear()
	_discovered_coats.clear()
	_codex_signature = ""


func update_from_state(world_state: Dictionary, selected_id: String = "") -> void:
	var incoming_world_id := str(world_state.get("world_id", ""))
	if incoming_world_id != _world_id:
		_world_id = incoming_world_id
		clear_codex()
	_selected_id = selected_id

	var records := _collect_records(world_state)
	for rec in records:
		_discover_morphs(rec)

	_rebuild_tree(records)
	_rebuild_codex()


# --- Data collection (authoritative state only) -------------------------------

func _collect_records(world_state: Dictionary) -> Array:
	var records: Array = []
	var live_list = world_state.get("mochlings", [])
	if live_list is Array:
		for env in live_list:
			if not (env is Dictionary):
				continue
			var st: Dictionary = env.get("state", {}) if env.get("state") is Dictionary else {}
			var lin: Dictionary = env.get("lineage", {}) if env.get("lineage") is Dictionary else {}
			records.append({
				"id": str(env.get("id", "")),
				"name": str(env.get("name", env.get("id", ""))),
				"archived": false,
				"generation": int(lin.get("generation", 0)),
				"parent_ids": _string_ids(lin.get("parent_ids", [])),
				"appearance": st.get("appearance", {}) if st.get("appearance") is Dictionary else {},
			})

	# Archived records: new "entries" shape, with the current "actors" shape as
	# a compatibility fallback. Both are authoritative server data.
	var family = world_state.get("family", null)
	if family is Dictionary:
		var archive = family.get("archive", null)
		if archive is Dictionary:
			for entries_key in ["entries", "actors"]:
				var entries = archive.get(entries_key, null)
				if entries is Array:
					for entry in entries:
						if not (entry is Dictionary):
							continue
						var rec_id := str(entry.get("id", ""))
						if rec_id.is_empty() or _has_record(records, rec_id):
							continue
						records.append({
							"id": rec_id,
							"name": str(entry.get("name", rec_id)),
							"archived": true,
							"generation": int(entry.get("generation", 0)),
							"parent_ids": _string_ids(entry.get("parent_ids", [])),
							"appearance": _entry_appearance(entry),
						})
					break
	return records


func _has_record(records: Array, rec_id: String) -> bool:
	for rec in records:
		if str(rec.get("id", "")) == rec_id:
			return true
	return false


func _entry_appearance(entry: Dictionary) -> Dictionary:
	for container_key in ["appearance", "state"]:
		var container = entry.get(container_key, null)
		if container is Dictionary and container.get("appearance", null) is Dictionary:
			return container.get("appearance")
		if container_key == "appearance" and container is Dictionary:
			return container
	var traits = entry.get("traits", null)
	if traits is Dictionary:
		return traits
	return {}


func _string_ids(raw) -> Array:
	var out: Array = []
	if raw is Array:
		for v in raw:
			out.append(str(v))
	return out


# --- Codex discovery (purely observational) -----------------------------------

func _discover_morphs(rec: Dictionary) -> void:
	var app: Dictionary = rec.get("appearance", {})
	var pattern := str(app.get("pattern_type", "dappled"))
	if pattern in PATTERN_TYPES:
		_discovered_patterns[pattern] = true
	var ear := str(app.get("ear_shape", "tuft"))
	if ear in EAR_TYPES:
		_discovered_ears[ear] = true
	var tail := str(app.get("tail_shape", "puff"))
	if tail in TAIL_TYPES:
		_discovered_tails[tail] = true
	var coat_hex := _coats_hex(app.get("base_color", null))
	if not coat_hex.is_empty():
		_discovered_coats[coat_hex] = true


func _coats_hex(raw) -> String:
	if raw is Color:
		return ("#" + raw.to_html(false)).to_upper()
	if raw is String and Color.html_is_valid(raw):
		return raw.to_upper()
	if raw is Array and raw.size() >= 3:
		var c := Color(float(raw[0]), float(raw[1]), float(raw[2]))
		return ("#" + c.to_html(false)).to_upper()
	return ""


func _parse_coat_color(raw, default_col: Color) -> Color:
	var hex := _coats_hex(raw)
	if not hex.is_empty() and Color.html_is_valid(hex):
		return Color(hex)
	return default_col


func _category_summary(known: Array, discovered: Dictionary) -> Dictionary:
	var found: Array = []
	for k in known:
		if discovered.has(k):
			found.append(k)
	return {"count": found.size(), "total": known.size(), "discovered": found}


# --- Tab switching ------------------------------------------------------------

func _set_active_tab(tab: String) -> void:
	_active_tab = "codex" if tab == "codex" else "tree"
	_tree_tab.visible = _active_tab == "tree"
	_codex_tab.visible = _active_tab == "codex"
	if _btn_tab_tree:
		_btn_tab_tree.set_pressed_no_signal(_active_tab == "tree")
	if _btn_tab_codex:
		_btn_tab_codex.set_pressed_no_signal(_active_tab == "codex")


# --- Tab 1: Family Tree rendering ----------------------------------------------

func _record_trait_line(rec: Dictionary) -> String:
	var app: Dictionary = rec.get("appearance", {})
	var pattern := str(app.get("pattern_type", "dappled"))
	var ear := str(app.get("ear_shape", "tuft"))
	var tail := str(app.get("tail_shape", "puff"))
	return "%s · %s · %s" % [pattern, ear, tail]


func _rebuild_tree(records: Array) -> void:
	var sig := JSON.stringify([records, _selected_id])
	if sig == _tree_signature:
		return
	_tree_signature = sig

	for child in _tree_rows.get_children():
		_tree_rows.remove_child(child)
		child.queue_free()
	_tree_node_count = 0

	if records.is_empty():
		_tree_rows.add_child(_make_label("No Mochlings in this habitat yet.", COL_TEXT_DIM, 11))
		return

	var names_by_id: Dictionary = {}
	for rec in records:
		names_by_id[str(rec.get("id", ""))] = str(rec.get("name", ""))

	var by_generation: Dictionary = {}
	for rec in records:
		var gen := int(rec.get("generation", 0))
		if not by_generation.has(gen):
			by_generation[gen] = []
		by_generation[gen].append(rec)

	var generations: Array = by_generation.keys()
	generations.sort()

	for gen in generations:
		var row := HBoxContainer.new()
		row.name = "GenRowG%d" % int(gen)
		row.add_theme_constant_override("separation", 10)
		_tree_rows.add_child(row)

		var gen_lbl := _make_label("G%d" % int(gen), COL_MOSS_GOLD, 12)
		gen_lbl.custom_minimum_size = Vector2(30, 0)
		row.add_child(gen_lbl)

		var cards := HBoxContainer.new()
		cards.name = "CardsG%d" % int(gen)
		cards.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		cards.add_theme_constant_override("separation", 8)
		row.add_child(cards)

		for rec in by_generation[gen]:
			cards.add_child(_make_tree_card(rec, names_by_id))
			_tree_node_count += 1


func _make_tree_card(rec: Dictionary, names_by_id: Dictionary) -> PanelContainer:
	var rec_id := str(rec.get("id", ""))
	var is_archived: bool = bool(rec.get("archived", false))
	var is_selected := (rec_id == _selected_id and not is_archived)

	var card := PanelContainer.new()
	card.name = "Card_" + rec_id
	card.set_meta("mochling_id", rec_id)
	card.set_meta("archived", is_archived)

	var card_style := StyleBoxFlat.new()
	card_style.bg_color = COL_CARD_BG
	card_style.border_color = COL_GOLD if is_selected else COL_BORDER
	card_style.set_border_width_all(2 if is_selected else 1)
	card_style.set_corner_radius_all(8)
	card_style.content_margin_left = 9
	card_style.content_margin_right = 9
	card_style.content_margin_top = 7
	card_style.content_margin_bottom = 7
	card.add_theme_stylebox_override("panel", card_style)

	var hbox := HBoxContainer.new()
	hbox.add_theme_constant_override("separation", 8)
	card.add_child(hbox)

	var app: Dictionary = rec.get("appearance", {})
	var swatch := ColorRect.new()
	swatch.custom_minimum_size = Vector2(14, 14)
	swatch.color = _parse_coat_color(app.get("base_color", null), COL_TEXT_SOFT)
	swatch.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	var sw_style := StyleBoxFlat.new()
	sw_style.bg_color = COL_SWATCH_BORDER
	sw_style.set_corner_radius_all(3)
	swatch.add_theme_stylebox_override("panel", sw_style)
	hbox.add_child(swatch)

	var info := VBoxContainer.new()
	info.add_theme_constant_override("separation", 1)
	info.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	hbox.add_child(info)

	var rec_name := str(rec.get("name", rec_id))
	var name_lbl := _make_label(rec_name + (" (archived)" if is_archived else ""),
		COL_GOLD if is_selected else COL_TEXT, 12)
	name_lbl.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	info.add_child(name_lbl)
	info.add_child(_make_label(_record_trait_line(rec), COL_TEXT_SOFT, 10))
	info.add_child(_make_label(_parent_line(rec, names_by_id), COL_TEXT_DIM, 10))

	var btn := Button.new()
	btn.text = "Restore" if is_archived else "Select"
	btn.custom_minimum_size = Vector2(64, 22)
	btn.tooltip_text = "Return this archived Mochling to the habitat" if is_archived \
		else "Select this Mochling in the inspector"
	btn.pressed.connect(func() -> void:
		if is_archived:
			restore_actor_requested.emit(rec_id)
		else:
			select_actor_requested.emit(rec_id))
	hbox.add_child(btn)
	return card


func _parent_line(rec: Dictionary, names_by_id: Dictionary) -> String:
	var parent_ids: Array = rec.get("parent_ids", [])
	if parent_ids.is_empty():
		return "Founder"
	var names: Array = []
	for pid in parent_ids:
		var pname := str(names_by_id.get(pid, pid))
		names.append(pname if not pname.is_empty() else pid)
	if names.size() == 1:
		return "from: %s" % names[0]
	return "from: %s" % " & ".join(names)


# --- Tab 2: Morph Codex rendering (observational, no hidden scores) -----------

func _rebuild_codex() -> void:
	var sig := JSON.stringify([_discovered_patterns, _discovered_ears, _discovered_tails, _discovered_coats])
	if sig == _codex_signature:
		return
	_codex_signature = sig

	for child in _codex_rows.get_children():
		_codex_rows.remove_child(child)
		child.queue_free()

	_codex_rows.add_child(_make_label(
		"Morphs observed in this habitat. Purely observational.", COL_TEXT_DIM, 10))

	_codex_rows.add_child(_make_codex_section("Coat Patterns", PATTERN_TYPES, _discovered_patterns))
	_codex_rows.add_child(_make_codex_section("Ear Shapes", EAR_TYPES, _discovered_ears))
	_codex_rows.add_child(_make_codex_section("Tail Shapes", TAIL_TYPES, _discovered_tails))
	_codex_rows.add_child(_make_coat_swatch_section())


func _make_codex_section(title: String, known: Array, discovered: Dictionary) -> VBoxContainer:
	var section := VBoxContainer.new()
	section.name = "Codex" + title.replace(" ", "")
	section.add_theme_constant_override("separation", 3)

	var found: int = _category_summary(known, discovered)["count"]
	section.add_child(_make_label("%s  %d / %d" % [title, found, known.size()], COL_TEXT, 12))

	var chips := FlowContainer.new()
	chips.add_theme_constant_override("h_separation", 8)
	chips.add_theme_constant_override("v_separation", 4)
	section.add_child(chips)

	for k in known:
		if discovered.has(k):
			var chip := _make_label(k, COL_MOSS_GOLD, 11)
			chip.add_theme_font_size_override("font_size", 11)
			chips.add_child(chip)
		else:
			var undiscovered := _make_label("???", COL_TEXT_DIM, 11)
			chips.add_child(undiscovered)
	return section


func _make_coat_swatch_section() -> VBoxContainer:
	var section := VBoxContainer.new()
	section.name = "CodexCoatSwatches"
	section.add_theme_constant_override("separation", 3)

	var coats: Array = _discovered_coats.keys()
	coats.sort()
	section.add_child(_make_label("Observed Coat Swatches  %d" % coats.size(), COL_TEXT, 12))

	var row := FlowContainer.new()
	row.add_theme_constant_override("h_separation", 8)
	row.add_theme_constant_override("v_separation", 4)
	section.add_child(row)

	if coats.is_empty():
		row.add_child(_make_label("None observed yet.", COL_TEXT_DIM, 11))
		return section

	for hex in coats:
		var chip := HBoxContainer.new()
		chip.add_theme_constant_override("separation", 4)
		var sw := ColorRect.new()
		sw.custom_minimum_size = Vector2(18, 18)
		sw.color = Color(hex)
		var sw_style := StyleBoxFlat.new()
		sw_style.bg_color = COL_SWATCH_BORDER
		sw_style.set_corner_radius_all(3)
		sw.add_theme_stylebox_override("panel", sw_style)
		chip.add_child(sw)
		chip.add_child(_make_label(hex, COL_TEXT_SOFT, 10))
		row.add_child(chip)
	return section
