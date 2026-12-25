extends Control

const BotanicalTheme = preload("res://scripts/ui/botanical_theme.gd")
const MochlingPortrait = preload("res://scripts/ui/mochling_portrait.gd")
const ConservatoryArt = preload("res://scripts/conservatory_art.gd")

## Naturalist's Field Journal (right-hand slide-over botanical notebook)
## Consolidates 4 coherent tabs:
##   1. Creature  - live genetic portrait, traits, physiology, nest/archive, observations
##   2. Memories  - explicit split: Internal Episodic Memory vs Persistent Scrapbook
##   3. Family    - multigenerational lineage, pairing, population cap, full tree & collection
##   4. Field Lab - Passive Observation (real decision/action/adapter telemetry + trace tools)
##                  clearly separated from Experimental Manipulations (Control Lab)

signal closed()
signal tab_changed(tab_name: String)
signal creature_selected(actor_id: String)
signal rename_requested(actor_id: String, current_name: String)
signal guide_to_nest_requested()
signal pair_requested(parent_a: String, parent_b: String)
signal set_max_creatures_requested(cap: int)
signal open_family_tree_requested()
signal open_collection_requested()
signal archive_selected_requested(actor_id: String)
signal toggle_pause_requested()
signal step_requested()
signal speed_requested(mult: float)
signal open_science_overlay_requested()
signal open_memory_viewer_requested()
signal open_learning_plane_requested()
signal open_lab_notebook_requested()
signal open_control_lab_requested()
signal open_explanation_card_requested()
signal restore_body_baseline_requested()

const TABS := ["creature", "memories", "family", "lab"]
const TAB_LABELS := {
	"creature": "Creature",
	"memories": "Memories",
	"family": "Family",
	"lab": "Field Lab",
}
const MEM_PAGE_SIZE := 6

var night_factor: float = 0.0
var _applied_nf: float = -1.0
var active_tab: String = "creature"
var is_open: bool = false

var _selected_id: String = ""
var _selected_actor: Dictionary = {}
var _all_actors: Array = []
var _actor_names: Dictionary = {}
var _last_state: Dictionary = {}
var _mem_page: int = 0
var _scrapbook_entries: Array = []
var _seen_event_keys: Dictionary = {}

# UI structure
var _root_panel: PanelContainer = null
var _tab_buttons: Dictionary = {}
var _btn_close: Button = null
var _subtitle_lbl: Label = null
var _pages: Dictionary = {}

# Creature tab widgets
var _c_portrait: MochlingPortrait = null
var _c_name_lbl: Label = null
var _c_meta_lbl: Label = null
var _c_coat_swatch: ColorRect = null
var _c_coat_lbl: Label = null
var _c_traits_lbl: Label = null
var _c_phys_lbl: Label = null
var _c_obs_lbl: Label = null
var _c_pair_status_lbl: Label = null
var _btn_guide_nest: Button = null
var _btn_pair_now: Button = null
var _btn_archive: Button = null
var _pair_candidates: Array = []

# Memories tab widgets
var _m_episodic_header: Label = null
var _m_episodic_vbox: VBoxContainer = null
var _m_page_lbl: Label = null
var _btn_mem_prev: Button = null
var _btn_mem_next: Button = null
var _m_scrapbook_vbox: VBoxContainer = null

# Family tab widgets
var _f_summary_lbl: Label = null
var _f_cap_lbl: Label = null
var _f_lineage_vbox: VBoxContainer = null
var _current_cap: int = 6

# Field Lab tab widgets
var _l_model_lbl: Label = null
var _l_decision_lbl: Label = null
var _l_rejection_lbl: Label = null
var _l_scores_lbl: Label = null
var _l_retrieval_lbl: Label = null
var _l_phys_hist_lbl: Label = null
var _l_manip_banner: PanelContainer = null
var _l_btn_pause: Button = null


func _ready() -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	visible = false
	_build_ui()
	apply_theme(0.0, true)


func _process(_delta: float) -> void:
	if visible:
		_layout_panel()


func _layout_panel() -> void:
	if _root_panel == null:
		return
	var vp := get_viewport_rect().size
	if vp.x <= 10.0 or vp.y <= 10.0:
		return
	var panel_w := clampf(vp.x * 0.47, 430.0, 600.0)
	var top_m := 60.0
	var bot_m := 80.0
	_root_panel.position = Vector2(vp.x - panel_w - 14.0, top_m)
	_root_panel.size = Vector2(panel_w, maxf(320.0, vp.y - top_m - bot_m))


func open_tab(tab_name: String = "") -> void:
	if not tab_name.is_empty() and tab_name in TABS:
		active_tab = tab_name
	is_open = true
	visible = true
	_layout_panel()
	_refresh_tab_visibility()
	tab_changed.emit(active_tab)


func close_journal() -> void:
	if not is_open:
		return
	is_open = false
	visible = false
	closed.emit()


func toggle_journal(tab_name: String = "") -> void:
	if is_open and (tab_name.is_empty() or tab_name == active_tab):
		close_journal()
	else:
		open_tab(tab_name if not tab_name.is_empty() else active_tab)


func _build_ui() -> void:
	_root_panel = PanelContainer.new()
	_root_panel.name = "FieldJournalPanel"
	add_child(_root_panel)

	var outer := VBoxContainer.new()
	outer.add_theme_constant_override("separation", 8)
	_root_panel.add_child(outer)

	# Top tab row + close button
	var top_row := HBoxContainer.new()
	top_row.add_theme_constant_override("separation", 4)
	outer.add_child(top_row)

	for t in TABS:
		var btn := Button.new()
		btn.text = TAB_LABELS[t]
		btn.add_theme_font_size_override("font_size", 12)
		var t_key := str(t)
		btn.pressed.connect(func() -> void:
			active_tab = t_key
			_refresh_tab_visibility()
			tab_changed.emit(active_tab)
		)
		top_row.add_child(btn)
		_tab_buttons[t_key] = btn

	var spacer := Control.new()
	spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	top_row.add_child(spacer)

	_btn_close = Button.new()
	_btn_close.custom_minimum_size = Vector2(28, 28)
	_btn_close.tooltip_text = "Close Field Journal (Esc / J)"
	_btn_close.pressed.connect(close_journal)
	top_row.add_child(_btn_close)

	# Journal header subtitle
	_subtitle_lbl = Label.new()
	_subtitle_lbl.text = "Naturalist's Field Journal"
	_subtitle_lbl.add_theme_font_size_override("font_size", 15)
	outer.add_child(_subtitle_lbl)

	outer.add_child(HSeparator.new())

	# Scrollable page body
	var scroll := ScrollContainer.new()
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	outer.add_child(scroll)

	var page_stack := VBoxContainer.new()
	page_stack.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	page_stack.add_theme_constant_override("separation", 10)
	scroll.add_child(page_stack)

	_pages["creature"] = _build_creature_page()
	_pages["memories"] = _build_memories_page()
	_pages["family"] = _build_family_page()
	_pages["lab"] = _build_lab_page()

	for k in TABS:
		page_stack.add_child(_pages[k])

	_refresh_tab_visibility()


func _build_creature_page() -> VBoxContainer:
	var page := VBoxContainer.new()
	page.add_theme_constant_override("separation", 10)

	# Hero portrait + identity
	var top := HBoxContainer.new()
	top.add_theme_constant_override("separation", 14)
	page.add_child(top)

	_c_portrait = MochlingPortrait.new()
	_c_portrait.custom_minimum_size = Vector2(88, 88)
	top.add_child(_c_portrait)

	var info := VBoxContainer.new()
	info.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	info.add_theme_constant_override("separation", 4)
	top.add_child(info)

	var name_row := HBoxContainer.new()
	name_row.add_theme_constant_override("separation", 6)
	info.add_child(name_row)

	_c_name_lbl = Label.new()
	_c_name_lbl.text = "Mochling"
	_c_name_lbl.add_theme_font_size_override("font_size", 18)
	name_row.add_child(_c_name_lbl)

	var btn_ren := Button.new()
	btn_ren.text = "Rename"
	btn_ren.add_theme_font_size_override("font_size", 11)
	btn_ren.pressed.connect(func() -> void:
		if not _selected_id.is_empty():
			rename_requested.emit(_selected_id, str(_selected_actor.get("name", _selected_id)))
	)
	name_row.add_child(btn_ren)

	_c_meta_lbl = Label.new()
	_c_meta_lbl.text = "Adult · Founder"
	_c_meta_lbl.add_theme_font_size_override("font_size", 12)
	info.add_child(_c_meta_lbl)

	var swatch_row := HBoxContainer.new()
	swatch_row.add_theme_constant_override("separation", 8)
	info.add_child(swatch_row)

	_c_coat_swatch = ColorRect.new()
	_c_coat_swatch.custom_minimum_size = Vector2(18, 18)
	swatch_row.add_child(_c_coat_swatch)

	_c_coat_lbl = Label.new()
	_c_coat_lbl.text = "Coat: #9CDCB4"
	_c_coat_lbl.add_theme_font_size_override("font_size", 12)
	swatch_row.add_child(_c_coat_lbl)

	# Physiology & Traits section
	_c_phys_lbl = _add_section_label(page, "Current Body State", "Energy: — · Hunger: — · Fatigue: — · Curiosity: —")
	_c_traits_lbl = _add_section_label(page, "Expressed & Inherited Traits", "Metabolism: 1.00x · Recovery: 1.00x")
	_c_obs_lbl = _add_section_label(page, "Recorded Behavioural Observations", "Observing habitat interactions…")

	# Care & Nesting actions
	_c_pair_status_lbl = Label.new()
	_c_pair_status_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_c_pair_status_lbl.add_theme_font_size_override("font_size", 12)
	page.add_child(_c_pair_status_lbl)

	var actions := HBoxContainer.new()
	actions.add_theme_constant_override("separation", 8)
	page.add_child(actions)

	_btn_guide_nest = Button.new()
	_btn_guide_nest.text = "Guide to Nest"
	_btn_guide_nest.pressed.connect(func() -> void: guide_to_nest_requested.emit())
	actions.add_child(_btn_guide_nest)

	_btn_pair_now = Button.new()
	_btn_pair_now.text = "Pair Mochlings"
	_btn_pair_now.disabled = true
	_btn_pair_now.pressed.connect(func() -> void:
		if _pair_candidates.size() >= 2:
			pair_requested.emit(str(_pair_candidates[0]), str(_pair_candidates[1]))
	)
	actions.add_child(_btn_pair_now)

	_btn_archive = Button.new()
	_btn_archive.text = "Archive"
	_btn_archive.pressed.connect(func() -> void:
		if not _selected_id.is_empty():
			archive_selected_requested.emit(_selected_id)
	)
	actions.add_child(_btn_archive)

	return page


func _build_memories_page() -> VBoxContainer:
	var page := VBoxContainer.new()
	page.add_theme_constant_override("separation", 10)

	# 1. Internal Episodic Memory (live neural bank)
	var ep_row := HBoxContainer.new()
	ep_row.add_theme_constant_override("separation", 8)
	page.add_child(ep_row)

	_m_episodic_header = Label.new()
	_m_episodic_header.text = "Internal Episodic Memory (Live Engram Bank)"
	_m_episodic_header.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_m_episodic_header.add_theme_font_size_override("font_size", 13)
	ep_row.add_child(_m_episodic_header)

	var btn_full_mem := Button.new()
	btn_full_mem.text = "Engram Cards (F2)"
	btn_full_mem.add_theme_font_size_override("font_size", 11)
	btn_full_mem.pressed.connect(func() -> void: open_memory_viewer_requested.emit())
	ep_row.add_child(btn_full_mem)

	_m_episodic_vbox = VBoxContainer.new()
	_m_episodic_vbox.add_theme_constant_override("separation", 5)
	page.add_child(_m_episodic_vbox)

	# Pagination controls
	var pager := HBoxContainer.new()
	pager.add_theme_constant_override("separation", 8)
	page.add_child(pager)

	_btn_mem_prev = Button.new()
	_btn_mem_prev.text = "◀ Older"
	_btn_mem_prev.pressed.connect(func() -> void:
		_mem_page = maxi(0, _mem_page - 1)
		_refresh_memories_tab()
	)
	pager.add_child(_btn_mem_prev)

	_m_page_lbl = Label.new()
	_m_page_lbl.text = "Page 1"
	_m_page_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_m_page_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	pager.add_child(_m_page_lbl)

	_btn_mem_next = Button.new()
	_btn_mem_next.text = "Newer ▶"
	_btn_mem_next.pressed.connect(func() -> void:
		_mem_page += 1
		_refresh_memories_tab()
	)
	pager.add_child(_btn_mem_next)

	page.add_child(HSeparator.new())

	# 2. Persistent Scrapbook (explicitly distinguished from neural memory)
	var sb_title := Label.new()
	sb_title.text = "Persistent Habitat Scrapbook (Historical Archive)"
	sb_title.add_theme_font_size_override("font_size", 13)
	page.add_child(sb_title)

	var sb_note := Label.new()
	sb_note.text = "Recorded from actual habitat events. Archived entries here are historical records and may no longer reside in the creature's active neural memory."
	sb_note.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	sb_note.add_theme_font_size_override("font_size", 11)
	page.add_child(sb_note)

	_m_scrapbook_vbox = VBoxContainer.new()
	_m_scrapbook_vbox.add_theme_constant_override("separation", 6)
	page.add_child(_m_scrapbook_vbox)

	return page


func _build_family_page() -> VBoxContainer:
	var page := VBoxContainer.new()
	page.add_theme_constant_override("separation", 10)

	_f_summary_lbl = Label.new()
	_f_summary_lbl.text = "Habitat Population & Lineage"
	_f_summary_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	page.add_child(_f_summary_lbl)

	# Cap & action controls
	var cap_row := HBoxContainer.new()
	cap_row.add_theme_constant_override("separation", 6)
	page.add_child(cap_row)

	_f_cap_lbl = Label.new()
	_f_cap_lbl.text = "Habitat capacity: 2 / 6"
	_f_cap_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	cap_row.add_child(_f_cap_lbl)

	var btn_minus := Button.new()
	btn_minus.text = "−"
	btn_minus.custom_minimum_size = Vector2(28, 26)
	btn_minus.pressed.connect(func() -> void:
		set_max_creatures_requested.emit(maxi(2, _current_cap - 1))
	)
	cap_row.add_child(btn_minus)

	var btn_plus := Button.new()
	btn_plus.text = "+"
	btn_plus.custom_minimum_size = Vector2(28, 26)
	btn_plus.pressed.connect(func() -> void:
		set_max_creatures_requested.emit(mini(12, _current_cap + 1))
	)
	cap_row.add_child(btn_plus)

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 8)
	page.add_child(btn_row)

	var btn_tree := Button.new()
	btn_tree.text = "Full Family Tree & Codex"
	btn_tree.pressed.connect(func() -> void: open_family_tree_requested.emit())
	btn_row.add_child(btn_tree)

	var btn_col := Button.new()
	btn_col.text = "Archived Collection"
	btn_col.pressed.connect(func() -> void: open_collection_requested.emit())
	btn_row.add_child(btn_col)

	page.add_child(HSeparator.new())

	_f_lineage_vbox = VBoxContainer.new()
	_f_lineage_vbox.add_theme_constant_override("separation", 6)
	page.add_child(_f_lineage_vbox)

	return page


func _build_lab_page() -> VBoxContainer:
	var page := VBoxContainer.new()
	page.add_theme_constant_override("separation", 10)

	# --- ZONE A: PASSIVE OBSERVATION ---
	var zone_a := Label.new()
	zone_a.text = "PASSIVE OBSERVATION · REAL TELEMETRY"
	zone_a.add_theme_font_size_override("font_size", 11)
	page.add_child(zone_a)

	# Simulation pace controls
	var pace_row := HBoxContainer.new()
	pace_row.add_theme_constant_override("separation", 6)
	page.add_child(pace_row)

	_l_btn_pause = Button.new()
	_l_btn_pause.text = "Pause"
	_l_btn_pause.pressed.connect(func() -> void: toggle_pause_requested.emit())
	pace_row.add_child(_l_btn_pause)

	var btn_step := Button.new()
	btn_step.text = "Step"
	btn_step.pressed.connect(func() -> void: step_requested.emit())
	pace_row.add_child(btn_step)

	for mult in [1.0, 2.0, 4.0]:
		var sb := Button.new()
		sb.text = "%dx" % int(mult)
		var m := float(mult)
		sb.pressed.connect(func() -> void: speed_requested.emit(m))
		pace_row.add_child(sb)

	_l_model_lbl = _add_section_label(page, "Active Model & Adapters", "Waiting for telemetry…")
	_l_decision_lbl = _add_section_label(page, "Latest Decision (Proposed → Executed)", "No decision recorded yet.")
	_l_rejection_lbl = _add_section_label(page, "Validation / Override Status", "—")
	_l_scores_lbl = _add_section_label(page, "Raw Action / Target Scores & Masks", "Reported only when emitted by backend (raw scores, not calibrated probabilities).")
	_l_retrieval_lbl = _add_section_label(page, "Retrieved Episodic Memories & Biases", "None retrieved on last tick.")
	_l_phys_hist_lbl = _add_section_label(page, "Physiology & Recent Outcome", "—")

	# Deep passive diagnostic panels
	var diag_grid := HFlowContainer.new()
	diag_grid.add_theme_constant_override("h_separation", 6)
	diag_grid.add_theme_constant_override("v_separation", 6)
	page.add_child(diag_grid)

	_add_small_btn(diag_grid, "Decision Card", func() -> void: open_explanation_card_requested.emit())
	_add_small_btn(diag_grid, "Science Overlay (F1)", func() -> void: open_science_overlay_requested.emit())
	_add_small_btn(diag_grid, "Learning Timeline (F3)", func() -> void: open_learning_plane_requested.emit())
	_add_small_btn(diag_grid, "Lab Notebook & Export (N)", func() -> void: open_lab_notebook_requested.emit())

	page.add_child(HSeparator.new())

	# --- ZONE B: EXPERIMENTAL MANIPULATIONS (explicitly separated) ---
	_l_manip_banner = PanelContainer.new()
	page.add_child(_l_manip_banner)

	var mv := VBoxContainer.new()
	mv.add_theme_constant_override("separation", 6)
	_l_manip_banner.add_child(mv)

	var m_title := Label.new()
	m_title.text = "EXPERIMENTAL MANIPULATIONS (DIRECT INTERVENTION)"
	m_title.add_theme_font_size_override("font_size", 11)
	mv.add_child(m_title)

	var m_note := Label.new()
	m_note.text = "Directly modifies physiological state or steering internals. Separate from ordinary caretaker interactions."
	m_note.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	m_note.add_theme_font_size_override("font_size", 11)
	mv.add_child(m_note)

	var m_row := HBoxContainer.new()
	m_row.add_theme_constant_override("separation", 8)
	mv.add_child(m_row)

	_add_small_btn(m_row, "Open Control Lab (C)", func() -> void: open_control_lab_requested.emit())
	_add_small_btn(m_row, "Restore Body Baseline", func() -> void: restore_body_baseline_requested.emit())

	return page


func _add_section_label(parent: Node, title: String, initial_body: String) -> Label:
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 2)
	parent.add_child(box)

	var t := Label.new()
	t.text = title
	t.add_theme_font_size_override("font_size", 12)
	box.add_child(t)

	var body := Label.new()
	body.text = initial_body
	body.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	body.add_theme_font_size_override("font_size", 12)
	box.add_child(body)
	return body


func _add_small_btn(parent: Node, label: String, cb: Callable) -> Button:
	var b := Button.new()
	b.text = label
	b.add_theme_font_size_override("font_size", 11)
	b.pressed.connect(cb)
	parent.add_child(b)
	return b


func _refresh_tab_visibility() -> void:
	for k in TABS:
		if _pages.has(k):
			(_pages[k] as Control).visible = (k == active_tab)
		if _tab_buttons.has(k):
			var btn: Button = _tab_buttons[k]
			btn.add_theme_stylebox_override("normal", BotanicalTheme.make_tab_style(night_factor, k == active_tab, k == "lab"))
			btn.add_theme_stylebox_override("hover", BotanicalTheme.make_tab_style(night_factor, true, k == "lab"))
	if _root_panel != null:
		_root_panel.add_theme_stylebox_override(
			"panel",
			BotanicalTheme.make_panel_box(night_factor, 14, 1, 14, 12, false, active_tab == "lab")
		)
	if _subtitle_lbl != null:
		var cname := BotanicalTheme.display_name_for(_selected_actor, _actor_names) if not _selected_actor.is_empty() else ""
		if active_tab == "lab":
			_subtitle_lbl.text = "Field Lab · %s" % (cname if not cname.is_empty() else "Observatory")
		else:
			_subtitle_lbl.text = "Naturalist's Field Journal · %s" % (cname if not cname.is_empty() else "Habitat")


func update_from_world_state(state: Dictionary, selected_id: String, paused: bool) -> void:
	_last_state = state
	_selected_id = selected_id
	if _l_btn_pause != null:
		_l_btn_pause.text = "Resume" if paused else "Pause"

	if state.get("mochlings") is Array and not (state["mochlings"] as Array).is_empty():
		_all_actors = state["mochlings"]
	elif state.get("population") is Dictionary and state["population"].get("actors") is Array:
		_all_actors = state["population"]["actors"]
	else:
		_all_actors = []
	_actor_names = BotanicalTheme.build_actor_name_map(state, _all_actors)
	_selected_actor = {}
	for a in _all_actors:
		if a is Dictionary and str(a.get("id", "")) == _selected_id:
			_selected_actor = a
			break
	if _selected_actor.is_empty() and not _all_actors.is_empty() and _all_actors[0] is Dictionary:
		_selected_actor = _all_actors[0]
		_selected_id = str(_selected_actor.get("id", ""))

	_ingest_scrapbook_events(state)

	if not visible:
		return

	_refresh_tab_visibility()
	_refresh_creature_tab()
	_refresh_memories_tab()
	_refresh_family_tab()
	_refresh_lab_tab()


func _ingest_scrapbook_events(state: Dictionary) -> void:
	var events = state.get("care_events", [])
	if not (events is Array):
		return
	for ev in events:
		if not (ev is Dictionary):
			continue
		var key := "%s:%s:%s" % [str(ev.get("seq", ev.get("tick", ""))), str(ev.get("type", "")), str(ev.get("actor_id", ""))]
		if _seen_event_keys.has(key):
			continue
		_seen_event_keys[key] = true
		_scrapbook_entries.push_front({
			"tick": int(ev.get("tick", state.get("tick", 0))),
			"actor_id": str(ev.get("actor_id", "")),
			"kind": str(ev.get("type", ev.get("kind", "event"))),
			"summary": str(ev.get("summary", ev.get("detail", ev.get("type", "Habitat event")))),
		})
		if _scrapbook_entries.size() > 40:
			_scrapbook_entries.pop_back()


func _refresh_creature_tab() -> void:
	if _selected_actor.is_empty():
		return
	var st = _selected_actor.get("state", {})
	var st_dict: Dictionary = st if st is Dictionary else {}
	var lin = _selected_actor.get("lineage", {})
	var lin_dict: Dictionary = lin if lin is Dictionary else {}
	var lin_traits = lin_dict.get("traits", {})
	var lin_traits_dict: Dictionary = lin_traits if lin_traits is Dictionary else {}

	_c_portrait.configure_from_actor(_selected_actor, true, night_factor)
	var cname := BotanicalTheme.display_name_for(_selected_actor, _actor_names)
	_c_name_lbl.text = cname
	var stage := str(lin_dict.get("stage", _selected_actor.get("life_stage", _selected_actor.get("stage", "adult")))).capitalize()
	var gen := int(lin_dict.get("generation", _selected_actor.get("generation", 0)))
	var age_s := float(lin_dict.get("age_seconds", _selected_actor.get("age_seconds", _selected_actor.get("age", 0.0))))
	_c_meta_lbl.text = "%s · %s · Age %.0fs" % [stage, ("Founder" if gen <= 0 else "Gen %d" % gen), age_s]

	var app = st_dict.get("appearance", _selected_actor.get("appearance", {}))
	var app_dict: Dictionary = app if app is Dictionary else {}
	var coat_hex := ""
	for cand in [app_dict.get("base_color", ""), app_dict.get("coat_hex", ""), lin_traits_dict.get("coat", ""), _selected_actor.get("coat_hex", "")]:
		var s := str(cand).strip_edges()
		if not s.is_empty() and Color.html_is_valid(s):
			coat_hex = s
			break
	if coat_hex.is_empty():
		coat_hex = "#9CDCB4"
	var pat := str(app_dict.get("pattern", app_dict.get("pattern_type", _selected_actor.get("pattern", "spotted")))).capitalize()
	_c_coat_swatch.color = Color(coat_hex)
	_c_coat_lbl.text = "Coat: %s (%s)" % [pat, coat_hex]

	var body = st_dict.get("body", _selected_actor.get("body", {}))
	if body is Dictionary and not body.is_empty():
		_c_phys_lbl.text = "Energy %.0f%% · Hunger %.0f%% · Fatigue %.0f%% · Curiosity %.0f%%" % [
			float(body.get("energy", 0.0)) * 100.0,
			float(body.get("hunger", 0.0)) * 100.0,
			float(body.get("fatigue", 0.0)) * 100.0,
			float(body.get("curiosity", 0.0)) * 100.0,
		]
	else:
		_c_phys_lbl.text = "Waiting for body state…"

	var traits = lin_traits_dict if not lin_traits_dict.is_empty() else _selected_actor.get("traits", _selected_actor.get("genetics", {}))
	if traits is Dictionary and not traits.is_empty():
		var parts: Array = []
		for k in ["metabolic_rate", "metabolism", "fatigue_recovery", "recovery", "curiosity_bias"]:
			if traits.has(k) and (traits[k] is float or traits[k] is int):
				var nice := str(k).replace("metabolic_rate", "Metabolism").replace("fatigue_recovery", "Recovery").capitalize()
				parts.append("%s: %.2fx" % [nice, float(traits[k])])
		_c_traits_lbl.text = " · ".join(parts) if not parts.is_empty() else "Expressed founder baseline traits"
	else:
		_c_traits_lbl.text = "Expressed founder baseline traits"

	var dbg = _selected_actor.get("debug_telemetry", _selected_actor.get("debug", {}))
	var motor_st := str(st_dict.get("motor_mode", dbg.get("motor_state", _selected_actor.get("motor_state", "idle")) if dbg is Dictionary else "idle"))
	var sleeping := bool(st_dict.get("is_sleeping", _selected_actor.get("is_sleeping", false)))
	_c_obs_lbl.text = "Currently observed: %s%s" % [motor_st, (" (sleeping)" if sleeping else "")]

	# Authoritative family/pair readiness & exact unmet reasons from state["family"]
	var fam = _last_state.get("family", {})
	_pair_candidates = []
	var pair_reason_txt := "Guide two rested adult Mochlings to the nest to pair."
	if fam is Dictionary and not fam.is_empty():
		var cap: int = int(fam.get("cap", fam.get("max_creatures", 6)))
		var cnt: int = int(fam.get("count", _all_actors.size()))
		var pending = fam.get("pending_birth", null)
		if cnt >= cap:
			pair_reason_txt = "Cannot pair: habitat population at cap (%d/%d)." % [cnt, cap]
		elif pending is Dictionary and not pending.is_empty():
			var sec_rem := float(pending.get("seconds_remaining", 0.0))
			pair_reason_txt = "Cannot pair: birth already pending (%.1fs remaining)." % sec_rem
		elif fam.get("pairs") is Array and not (fam["pairs"] as Array).is_empty():
			var chosen: Dictionary = {}
			for p in fam["pairs"]:
				if p is Dictionary and bool(p.get("ready", false)):
					chosen = p
					break
			if chosen.is_empty() and fam["pairs"][0] is Dictionary:
				chosen = fam["pairs"][0]
			if bool(chosen.get("ready", false)) and chosen.get("parent_ids") is Array:
				_pair_candidates = chosen["parent_ids"]
				pair_reason_txt = "Mochlings are ready to pair at the nest!"
			else:
				var reasons_raw = chosen.get("reasons", [])
				var reasons: Array = []
				if reasons_raw is Array:
					for r in reasons_raw:
						reasons.append(str(r))
				pair_reason_txt = "Cannot pair yet: " + (", ".join(reasons) if not reasons.is_empty() else "conditions not met")
		elif fam.get("ready_pairs") is Array and not (fam["ready_pairs"] as Array).is_empty():
			_pair_candidates = fam["ready_pairs"][0]
			pair_reason_txt = str(fam.get("status_text", "Ready to pair at the nest!"))
		elif fam.has("status_text"):
			pair_reason_txt = str(fam["status_text"])

	pair_reason_txt = BotanicalTheme.humanize_actor_ids(pair_reason_txt, _actor_names)
	_btn_pair_now.disabled = _pair_candidates.size() < 2
	_btn_pair_now.tooltip_text = pair_reason_txt
	_c_pair_status_lbl.text = pair_reason_txt


func _refresh_memories_tab() -> void:
	if _m_episodic_vbox == null:
		return
	for c in _m_episodic_vbox.get_children():
		c.queue_free()

	var mems: Array = []
	if _selected_actor.get("recent_engrams") is Array and not (_selected_actor["recent_engrams"] as Array).is_empty():
		mems = _selected_actor["recent_engrams"]
	else:
		var mb = _selected_actor.get("memory_bank", _last_state.get("memory_bank", {}))
		if mb is Dictionary and mb.get("engrams") is Array:
			mems = mb["engrams"]
		elif _selected_actor.get("memories") is Array:
			mems = _selected_actor["memories"]

	var total := mems.size()
	var total_pages := maxi(1, int(ceil(float(total) / float(MEM_PAGE_SIZE))))
	_mem_page = clampi(_mem_page, 0, total_pages - 1)
	_m_episodic_header.text = "Internal Episodic Memory (%d live engrams)" % total
	_m_page_lbl.text = "Page %d / %d" % [_mem_page + 1, total_pages]
	_btn_mem_prev.disabled = _mem_page <= 0
	_btn_mem_next.disabled = _mem_page >= total_pages - 1

	if total == 0:
		var empty := Label.new()
		empty.text = "No episodic engrams stored in neural memory yet."
		empty.add_theme_font_size_override("font_size", 12)
		_m_episodic_vbox.add_child(empty)
	else:
		var start_idx := _mem_page * MEM_PAGE_SIZE
		var end_idx := mini(total, start_idx + MEM_PAGE_SIZE)
		for i in range(start_idx, end_idx):
			var m = mems[i]
			var card := PanelContainer.new()
			card.add_theme_stylebox_override("panel", BotanicalTheme.make_panel_box(night_factor, 8, 1, 8, 6, true))
			var row := HBoxContainer.new()
			row.add_theme_constant_override("separation", 8)
			var lbl := Label.new()
			lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
			lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
			lbl.add_theme_font_size_override("font_size", 11)
			var cue_txt := ""
			if m is Dictionary:
				var sum_txt := BotanicalTheme.humanize_actor_ids(str(m.get("summary", m.get("label", m.get("action", "engram")))), _actor_names)
				cue_txt = sum_txt.to_lower()
				var val_raw = m.get("valence", null)
				if val_raw == null:
					val_raw = m.get("reward", null)
				if val_raw == null and m.get("outcome") is Dictionary:
					val_raw = (m["outcome"] as Dictionary).get("reward", 0.0)
				var tick_raw = m.get("tick", m.get("timestamp", null))
				if tick_raw == null and m.get("metadata") is Dictionary:
					tick_raw = (m["metadata"] as Dictionary).get("timestamp", null)
				lbl.text = "• %s  (val=%.2f, tick=%s)" % [
					sum_txt,
					float(val_raw if val_raw != null else 0.0),
					str(tick_raw) if tick_raw != null else "?",
				]
			else:
				cue_txt = str(m).to_lower()
				lbl.text = "• %s" % BotanicalTheme.humanize_actor_ids(str(m), _actor_names)
			var icon_tex := _conservatory_icon_for_cue(cue_txt)
			if icon_tex != null:
				var tr := TextureRect.new()
				tr.texture = icon_tex
				tr.custom_minimum_size = Vector2(24, 24)
				tr.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
				tr.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
				row.add_child(tr)
			row.add_child(lbl)
			card.add_child(row)
			_m_episodic_vbox.add_child(card)

	# Persistent Scrapbook cards
	for c in _m_scrapbook_vbox.get_children():
		c.queue_free()
	var filtered: Array = []
	for e in _scrapbook_entries:
		if e["actor_id"].is_empty() or e["actor_id"] == _selected_id:
			filtered.append(e)
	if filtered.is_empty():
		var no_sb := Label.new()
		no_sb.text = "No archived scrapbook moments recorded in this session yet."
		no_sb.add_theme_font_size_override("font_size", 11)
		_m_scrapbook_vbox.add_child(no_sb)
	else:
		for i in range(mini(6, filtered.size())):
			var entry: Dictionary = filtered[i]
			var card := PanelContainer.new()
			card.add_theme_stylebox_override("panel", BotanicalTheme.make_card_box(night_factor, 8, 10, 6))
			var lbl := Label.new()
			lbl.text = "[t=%d] %s" % [int(entry["tick"]), BotanicalTheme.humanize_actor_ids(str(entry["summary"]), _actor_names)]
			lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
			lbl.add_theme_font_size_override("font_size", 11)
			card.add_child(lbl)
			_m_scrapbook_vbox.add_child(card)


func _refresh_family_tab() -> void:
	if _f_lineage_vbox == null:
		return
	var fam = _last_state.get("family", {})
	_current_cap = int(fam.get("max_creatures", 6)) if fam is Dictionary else 6
	_f_cap_lbl.text = "Habitat capacity: %d / %d" % [_all_actors.size(), _current_cap]
	_f_summary_lbl.text = "%d living Mochlings in habitat. Click any Mochling below to focus." % _all_actors.size()

	for c in _f_lineage_vbox.get_children():
		c.queue_free()

	for a in _all_actors:
		if not (a is Dictionary):
			continue
		var aid := str(a.get("id", ""))
		var row := HBoxContainer.new()
		row.add_theme_constant_override("separation", 8)
		_f_lineage_vbox.add_child(row)

		var p := MochlingPortrait.new()
		p.custom_minimum_size = Vector2(34, 34)
		p.show_vitality_ring = false
		p.configure_from_actor(a, aid == _selected_id, night_factor)
		row.add_child(p)

		var lin = a.get("lineage", {})
		var parents = lin.get("parent_ids", lin.get("parents", a.get("parent_ids", a.get("parents", [])))) if lin is Dictionary else a.get("parent_ids", a.get("parents", []))
		var parent_names: Array = []
		if parents is Array:
			for pid in parents:
				var ps := str(pid)
				parent_names.append(str(_actor_names.get(ps, ps)))
		var parent_txt := "Founder" if parent_names.is_empty() else ("Parents: " + ", ".join(parent_names))
		var stage_lbl := str(lin.get("stage", a.get("life_stage", "adult")) if lin is Dictionary else a.get("life_stage", "adult")).capitalize()
		var btn := Button.new()
		btn.text = "%s (%s · %s)" % [BotanicalTheme.display_name_for(a, _actor_names), stage_lbl, parent_txt]
		btn.alignment = HORIZONTAL_ALIGNMENT_LEFT
		btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		btn.add_theme_font_size_override("font_size", 11)
		var target := aid
		btn.pressed.connect(func() -> void:
			creature_selected.emit(target)
		)
		row.add_child(btn)


func _refresh_lab_tab() -> void:
	var st = _selected_actor.get("state", {})
	var st_dict: Dictionary = st if st is Dictionary else {}
	var dbg = _selected_actor.get("debug_telemetry", _selected_actor.get("debug", {}))
	if not (dbg is Dictionary):
		dbg = _last_state.get("debug", {})
	if not (dbg is Dictionary):
		dbg = {}

	var ckpt := str(_last_state.get("checkpoint_id", dbg.get("checkpoint_id", "explicit")))
	var speech_adpt := str(dbg.get("speech_adapter", _last_state.get("speech_adapter", "bundled")))
	var motor_adpt := str(dbg.get("motor_adapter", _last_state.get("motor_adapter", "bundled")))
	_l_model_lbl.text = "Checkpoint: %s\nSpeech: %s · Motor: %s" % [ckpt, speech_adpt, motor_adpt]

	var prop_act := str(dbg.get("proposed_action", dbg.get("proposed_verb", "—")))
	var prop_tgt := str(dbg.get("proposed_target", dbg.get("proposed_target_id", "none")))
	var exec_act := str(dbg.get("executed_action", dbg.get("executed_verb", dbg.get("last_action", "—"))))
	var exec_tgt := str(dbg.get("executed_target", dbg.get("executed_target_id", "none")))
	_l_decision_lbl.text = "Proposed: %s (%s)\nExecuted: %s (%s)" % [prop_act, prop_tgt, exec_act, exec_tgt]

	var rej := str(dbg.get("rejection_reason", dbg.get("action_status", "accepted")))
	_l_rejection_lbl.text = rej

	var raw_scores = dbg.get("action_scores", dbg.get("raw_scores", null))
	if raw_scores is Dictionary and not raw_scores.is_empty():
		var parts: Array = []
		for k in raw_scores.keys():
			parts.append("%s: %.3f" % [str(k), float(raw_scores[k])])
		_l_scores_lbl.text = "Raw scores (uncalibrated): " + " · ".join(parts)
	else:
		_l_scores_lbl.text = "No raw action scores emitted on this tick. Use Science Overlay (F1) or Decision Card for full event trace."

	var ret = dbg.get("retrieved_memories", dbg.get("memory_hits", []))
	if ret is Array and not ret.is_empty():
		_l_retrieval_lbl.text = "%d retrieved engram(s) on last cognition tick." % ret.size()
	else:
		_l_retrieval_lbl.text = "No episodic memory retrieval reported on last tick."

	var body = st_dict.get("body", _selected_actor.get("body", {}))
	var tick := int(_last_state.get("tick", 0))
	if body is Dictionary and not body.is_empty():
		_l_phys_hist_lbl.text = "Tick %d · E=%.3f · H=%.3f · F=%.3f · C=%.3f" % [
			tick,
			float(body.get("energy", 0.0)),
			float(body.get("hunger", 0.0)),
			float(body.get("fatigue", 0.0)),
			float(body.get("curiosity", 0.0)),
		]


func apply_theme(nf: float, force: bool = false) -> void:
	var clamped := clampf(nf, 0.0, 1.0)
	if not force and absf(clamped - _applied_nf) < 0.02:
		return
	night_factor = clamped
	_applied_nf = clamped
	var tok := BotanicalTheme.tokens(night_factor)
	theme = BotanicalTheme.build_theme(night_factor)

	if _btn_close != null:
		_btn_close.icon = BotanicalTheme.make_svg_icon("close", tok["text_primary"], 16)
		_btn_close.icon_alignment = HORIZONTAL_ALIGNMENT_CENTER
	if _l_manip_banner != null:
		var warn_sb := BotanicalTheme.make_panel_box(night_factor, 10, 1, 10, 8, true)
		warn_sb.border_color = tok["accent_warn"]
		_l_manip_banner.add_theme_stylebox_override("panel", warn_sb)
	if _c_portrait != null:
		_c_portrait.night_factor = night_factor
		_c_portrait.queue_redraw()
	_refresh_tab_visibility()


func _conservatory_icon_for_cue(cue: String) -> Texture2D:
	if cue.contains("red circle") or cue.contains("berry"):
		return ConservatoryArt.get_item_texture("circle", "red", "food")
	if cue.contains("blue circle") or cue.contains("ball"):
		return ConservatoryArt.get_item_texture("circle", "blue", "toy")
	if cue.contains("green triangle") or cue.contains("herb") or cue.contains("mint"):
		return ConservatoryArt.get_item_texture("triangle", "green", "food")
	if cue.contains("blue star") or cue.contains("chime"):
		return ConservatoryArt.get_item_texture("star", "blue", "toy")
	if cue.contains("yellow square") or cue.contains("pod"):
		return ConservatoryArt.get_item_texture("square", "yellow", "food")
	if cue.contains("green square") or cue.contains("cushion"):
		return ConservatoryArt.get_item_texture("square", "green", "toy")
	return null
