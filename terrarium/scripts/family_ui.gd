extends PanelContainer

# FamilyUI: Compact family and lineage panel for the normal Godot view.
# Displays:
# - Selected actor's lineage, stage, age, and expressed inherited traits
# - World-level family goal: pairing status between founders, unmet reasons,
#   or pending timer / cap status
# - Bounded recent family events (pairing, birth)
#
# Architectural invariants:
# - Presentation-only: authoritative simulation truth is never recomputed or invented here.
# - No privileged labels / no fake narrative / no invented fertility / no fake success on click.
# - Hidden whenever F1 / F2 / F3 inspector panels are open.
# - Emits pair_mochlings_requested(parent_a, parent_b) to main, which adds player_seq via _send_command.

signal pair_mochlings_requested(parent_a: String, parent_b: String)
signal guide_to_nest_requested()
signal set_max_creatures_requested(max_creatures: int)
signal open_family_tree_requested()

var _lbl_header: Label = null
var _lbl_stage_age: Label = null
var _lbl_parents: Label = null
var _lbl_traits: Label = null
var _lbl_provenance: Label = null

var _sep_family: HSeparator = null
var _lbl_pairing_header: Label = null
var _btn_family_tree: Button = null
var _pair_picker: OptionButton = null
var _lbl_pair_status: Label = null
var _btn_guide: Button = null
var _btn_pair: Button = null
var _actor_names_by_id: Dictionary = {}
var _selected_pair_key: String = ""
var _last_pairs_snapshot: Array = []
var _lbl_cap: Label = null
var _btn_cap_dec: Button = null
var _btn_cap_inc: Button = null
var _current_cap: int = 6
var _min_cap: int = 2
var _max_cap: int = 12
var _lbl_pending: Label = null
var _lbl_ack_error: Label = null
var _lbl_events: Label = null

var _current_pair_parents: Array = []
var _cached_actor_id: String = ""
var _has_data: bool = false
var _moss_accent_tex: Texture2D = null


func _load_moss_accent() -> Texture2D:
	var p := "res://art/ui/panel_corner_moss.svg"
	if not FileAccess.file_exists(p):
		return null
	var svg_text := FileAccess.get_file_as_string(p)
	if svg_text.is_empty():
		return null
	var img := Image.new()
	if img.load_svg_from_string(svg_text, 1.0) != OK:
		return null
	return ImageTexture.create_from_image(img)


func _draw() -> void:
	if _moss_accent_tex != null:
		draw_texture_rect(_moss_accent_tex, Rect2(Vector2(size.x - 46.0, 1.0), Vector2(40.0, 20.0)), false, Color(1.0, 1.0, 1.0, 0.78))

# Bottom clearance: the open Talk bar (plus its chip/fact strip) occupies the
# bottom ~112 px of the window. The panel must always end above vp.y - 118 so
# it never tucks behind the bar, even on 800p windows.
const BOTTOM_CLEARANCE_PX := 118.0


func _process(_delta: float) -> void:
	var vp := get_viewport_rect().size
	if vp.y >= 240.0:
		clamp_above_bottom_limit(vp.y - BOTTOM_CLEARANCE_PX)


# Clamp the panel so its bottom edge stays above `limit_y` (the top of the
# Talk bar strip plus margin). The panel container insists on its natural
# content height, so the clamp shifts the whole panel up first; it only
# shrinks (with clipping) when the panel alone is taller than the available
# strip. Runs after the parent's layout pass each frame, so external
# repositioning is re-clamped continuously.
func clamp_above_bottom_limit(limit_y: float) -> void:
	if limit_y <= 0.0:
		return
	if position.y + size.y > limit_y:
		if size.y <= limit_y:
			position.y = limit_y - size.y
		else:
			position.y = 0.0
			size.y = limit_y
			clip_contents = true
	elif clip_contents and size.y < limit_y:
		# Room again: restore the natural content height and stop clipping.
		var natural_h := get_combined_minimum_size().y
		if natural_h <= limit_y:
			size.y = natural_h
			clip_contents = false


func _init() -> void:
	name = "FamilyUI"
	visible = false
	position = Vector2(16, 210)
	size = Vector2(280, 220)
	custom_minimum_size = Vector2(280, 220)

	var style = StyleBoxFlat.new()
	style.bg_color = Color(0.11, 0.14, 0.115, 0.90)
	style.border_color = Color(0.36, 0.44, 0.34, 0.92)
	style.set_border_width_all(1)
	style.border_width_top = 2
	style.set_corner_radius_all(8)
	style.shadow_color = Color(0.0, 0.0, 0.0, 0.32)
	style.shadow_size = 6
	style.content_margin_left = 11
	style.content_margin_top = 9
	style.content_margin_right = 11
	style.content_margin_bottom = 9
	add_theme_stylebox_override("panel", style)
	_moss_accent_tex = _load_moss_accent()

	var vbox = VBoxContainer.new()
	vbox.name = "VBox"
	vbox.add_theme_constant_override("separation", 3)
	add_child(vbox)

	_lbl_header = Label.new()
	_lbl_header.name = "LblHeader"
	_lbl_header.text = "Lineage & Traits"
	_lbl_header.add_theme_color_override("font_color", Color("#E8E2D2"))
	_lbl_header.add_theme_font_size_override("font_size", 13)
	vbox.add_child(_lbl_header)

	var hs1 = HSeparator.new()
	var hs_style1 = StyleBoxLine.new()
	hs_style1.color = Color(0.29, 0.337, 0.282, 0.6)
	hs1.add_theme_stylebox_override("separator", hs_style1)
	vbox.add_child(hs1)

	_lbl_stage_age = Label.new()
	_lbl_stage_age.name = "LblStageAge"
	_lbl_stage_age.add_theme_color_override("font_color", Color("#D8D3C4"))
	_lbl_stage_age.add_theme_font_size_override("font_size", 11)
	vbox.add_child(_lbl_stage_age)

	_lbl_parents = Label.new()
	_lbl_parents.name = "LblParents"
	_lbl_parents.add_theme_color_override("font_color", Color("#C9C4B6"))
	_lbl_parents.add_theme_font_size_override("font_size", 11)
	vbox.add_child(_lbl_parents)

	_lbl_traits = Label.new()
	_lbl_traits.name = "LblTraits"
	_lbl_traits.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_traits.add_theme_color_override("font_color", Color("#BFD6CE"))
	_lbl_traits.add_theme_font_size_override("font_size", 11)
	vbox.add_child(_lbl_traits)

	_lbl_provenance = Label.new()
	_lbl_provenance.name = "LblProvenance"
	_lbl_provenance.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_provenance.add_theme_color_override("font_color", Color("#B0AB9E"))
	_lbl_provenance.add_theme_font_size_override("font_size", 10)
	vbox.add_child(_lbl_provenance)

	_sep_family = HSeparator.new()
	var hs_style2 = StyleBoxLine.new()
	hs_style2.color = Color(0.29, 0.337, 0.282, 0.6)
	_sep_family.add_theme_stylebox_override("separator", hs_style2)
	vbox.add_child(_sep_family)

	var pair_header_row = HBoxContainer.new()
	pair_header_row.name = "PairHeaderRow"
	pair_header_row.add_theme_constant_override("separation", 6)
	vbox.add_child(pair_header_row)

	_lbl_pairing_header = Label.new()
	_lbl_pairing_header.name = "LblPairingHeader"
	_lbl_pairing_header.text = "Family & Pairing"
	_lbl_pairing_header.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_pairing_header.add_theme_color_override("font_color", Color("#E8E2D2"))
	_lbl_pairing_header.add_theme_font_size_override("font_size", 12)
	pair_header_row.add_child(_lbl_pairing_header)

	_btn_family_tree = Button.new()
	_btn_family_tree.name = "BtnFamilyTree"
	_btn_family_tree.text = "Tree & Codex"
	_btn_family_tree.custom_minimum_size = Vector2(0, 22)
	_btn_family_tree.tooltip_text = "Open the Family Tree & Morph Codex panel"
	_btn_family_tree.pressed.connect(func() -> void: open_family_tree_requested.emit())
	pair_header_row.add_child(_btn_family_tree)

	_pair_picker = OptionButton.new()
	_pair_picker.name = "PairPicker"
	_pair_picker.visible = false
	_pair_picker.clip_text = true
	_pair_picker.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	_pair_picker.custom_minimum_size = Vector2(0, 22)
	_pair_picker.add_theme_font_size_override("font_size", 11)
	_pair_picker.tooltip_text = "Choose which two adult Mochlings to pair"
	_pair_picker.item_selected.connect(_on_pair_picker_selected)
	vbox.add_child(_pair_picker)

	_lbl_pair_status = Label.new()
	_lbl_pair_status.name = "LblPairStatus"
	_lbl_pair_status.add_theme_color_override("font_color", Color("#D8D3C4"))
	_lbl_pair_status.add_theme_font_size_override("font_size", 11)
	_lbl_pair_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	vbox.add_child(_lbl_pair_status)

	_btn_guide = Button.new()
	_btn_guide.name = "BtnGuide"
	_btn_guide.text = "Call to Nest"
	_btn_guide.disabled = true
	_btn_guide.visible = false
	_btn_guide.custom_minimum_size = Vector2(0, 22)
	_btn_guide.tooltip_text = "Player assistance: call adult founders to walk to the nest"
	_btn_guide.pressed.connect(_on_btn_guide_pressed)
	vbox.add_child(_btn_guide)

	_btn_pair = Button.new()
	_btn_pair.name = "BtnPair"
	_btn_pair.text = "Pair Mochlings"
	_btn_pair.disabled = true
	_btn_pair.custom_minimum_size = Vector2(0, 24)
	_btn_pair.pressed.connect(_on_btn_pair_pressed)
	vbox.add_child(_btn_pair)

	var cap_row = HBoxContainer.new()
	cap_row.name = "CapRow"
	cap_row.add_theme_constant_override("separation", 4)
	_lbl_cap = Label.new()
	_lbl_cap.name = "LblCap"
	_lbl_cap.text = "Max Mochlings: -- / 6"
	_lbl_cap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_cap.add_theme_color_override("font_color", Color("#C9C4B6"))
	_lbl_cap.add_theme_font_size_override("font_size", 11)
	cap_row.add_child(_lbl_cap)

	_btn_cap_dec = Button.new()
	_btn_cap_dec.name = "BtnCapDec"
	_btn_cap_dec.text = "-"
	_btn_cap_dec.custom_minimum_size = Vector2(24, 20)
	_btn_cap_dec.tooltip_text = "Decrease maximum Mochlings allowed in habitat"
	_btn_cap_dec.pressed.connect(func() -> void:
		if _current_cap > _min_cap:
			set_max_creatures_requested.emit(_current_cap - 1)
	)
	cap_row.add_child(_btn_cap_dec)

	_btn_cap_inc = Button.new()
	_btn_cap_inc.name = "BtnCapInc"
	_btn_cap_inc.text = "+"
	_btn_cap_inc.custom_minimum_size = Vector2(24, 20)
	_btn_cap_inc.tooltip_text = "Increase maximum Mochlings allowed in habitat"
	_btn_cap_inc.pressed.connect(func() -> void:
		if _current_cap < _max_cap:
			set_max_creatures_requested.emit(_current_cap + 1)
	)
	cap_row.add_child(_btn_cap_inc)
	vbox.add_child(cap_row)

	_lbl_pending = Label.new()
	_lbl_pending.name = "LblPending"
	_lbl_pending.add_theme_color_override("font_color", Color(0.92, 0.78, 0.45))
	_lbl_pending.add_theme_font_size_override("font_size", 11)
	_lbl_pending.visible = false
	vbox.add_child(_lbl_pending)

	_lbl_ack_error = Label.new()
	_lbl_ack_error.name = "LblAckError"
	_lbl_ack_error.add_theme_color_override("font_color", Color(0.95, 0.45, 0.45))
	_lbl_ack_error.add_theme_font_size_override("font_size", 11)
	_lbl_ack_error.visible = false
	_lbl_ack_error.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	vbox.add_child(_lbl_ack_error)

	_lbl_events = Label.new()
	_lbl_events.name = "LblEvents"
	_lbl_events.add_theme_color_override("font_color", Color(0.65, 0.75, 0.78))
	_lbl_events.add_theme_font_size_override("font_size", 10)
	_lbl_events.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	vbox.add_child(_lbl_events)


func clear_lineage() -> void:
	_cached_actor_id = ""
	_lbl_stage_age.text = "Stage: -- | Age: --"
	_lbl_parents.text = "Parents: --"
	_lbl_traits.text = "Traits: --"
	_lbl_provenance.text = ""
	_lbl_provenance.visible = false


func clear_all() -> void:
	_has_data = false
	clear_lineage()
	_current_pair_parents.clear()
	_selected_pair_key = ""
	_last_pairs_snapshot.clear()
	_actor_names_by_id.clear()
	if _pair_picker:
		_pair_picker.clear()
		_pair_picker.visible = false
	_lbl_pair_status.text = ""
	if _btn_guide:
		_btn_guide.disabled = true
		_btn_guide.visible = false
	_btn_pair.disabled = true
	_lbl_pending.visible = false
	_lbl_pending.text = ""
	_lbl_ack_error.visible = false
	_lbl_ack_error.text = ""
	_lbl_events.text = ""


func show_ack_error(msg: String) -> void:
	if msg.is_empty():
		_lbl_ack_error.visible = false
		_lbl_ack_error.text = ""
	else:
		_lbl_ack_error.visible = true
		_lbl_ack_error.text = "Pair rejected: %s" % msg


func has_family_data() -> bool:
	return _has_data


func update_family_ui(projected_state: Dictionary) -> void:
	_has_data = false
	show_ack_error("")
	if projected_state.is_empty():
		clear_all()
		return

	_actor_names_by_id.clear()
	var moch_list = projected_state.get("mochlings", [])
	if moch_list is Array:
		for m in moch_list:
			if m is Dictionary:
				var mid := str(m.get("id", ""))
				var mname := str(m.get("name", mid))
				if not mid.is_empty():
					_actor_names_by_id[mid] = mname if not mname.is_empty() else mid

	# Handle actor lineage
	var inspected = projected_state.get("inspected_actor", null)
	var actor_id: String = ""
	if inspected is Dictionary and not inspected.is_empty():
		actor_id = str(inspected.get("id", ""))

	# Clear ack error on actor selection switch
	if _cached_actor_id != actor_id:
		_cached_actor_id = actor_id
		_lbl_ack_error.visible = false
		_lbl_ack_error.text = ""

	var lineage_val = null
	if inspected is Dictionary and inspected.has("lineage"):
		lineage_val = inspected.get("lineage")
	elif projected_state.has("inspected_lineage"):
		lineage_val = projected_state.get("inspected_lineage")

	if lineage_val is Dictionary and not lineage_val.is_empty():
		_has_data = true
		_update_lineage(lineage_val)
	else:
		clear_lineage()

	var care_val = projected_state.get("care", null)
	# Handle world family state
	var family_val = projected_state.get("family", null)
	if family_val is Dictionary and not family_val.is_empty():
		_has_data = true
		_update_family(family_val, care_val)
	else:
		_current_pair_parents.clear()
		_lbl_pair_status.text = ""
		if _btn_guide:
			_btn_guide.disabled = true
			_btn_guide.visible = false
		_btn_pair.disabled = true
		_lbl_pending.visible = false
		_lbl_pending.text = ""
		_lbl_events.text = ""


func _update_lineage(lineage: Dictionary) -> void:
	var stage: String = str(lineage.get("stage", "--"))
	var age_raw = lineage.get("age_seconds", null)
	var age_str: String = "--"
	if age_raw is float or age_raw is int:
		age_str = "%.1fs" % float(age_raw)
	var gen_raw = lineage.get("generation", null)
	var gen_str: String = "G%s" % str(gen_raw) if gen_raw != null else ""

	if gen_str.is_empty():
		_lbl_stage_age.text = "Stage: %s | Age: %s" % [stage, age_str]
	else:
		_lbl_stage_age.text = "Stage: %s (%s) | Age: %s" % [stage, gen_str, age_str]

	var parents_raw = lineage.get("parent_ids", [])
	if parents_raw is Array and not parents_raw.is_empty():
		var p_list: Array = []
		for p in parents_raw:
			p_list.append(str(p))
		_lbl_parents.text = "Parents: %s" % ", ".join(p_list)
	else:
		_lbl_parents.text = "Parents: none (founder)"

	var traits_raw = lineage.get("traits", null)
	if traits_raw is Dictionary and not traits_raw.is_empty():
		var coat_str = str(traits_raw.get("coat", "--"))
		var meta_raw = traits_raw.get("metabolic_rate", null)
		var fat_raw = traits_raw.get("fatigue_recovery", null)
		var meta_str = "%.3fx" % float(meta_raw) if (meta_raw is float or meta_raw is int) else "--"
		var fat_str = "%.3fx" % float(fat_raw) if (fat_raw is float or fat_raw is int) else "--"
		_lbl_traits.text = "Coat: %s | Metabolism: %s | Recovery: %s" % [coat_str, meta_str, fat_str]
	else:
		_lbl_traits.text = "Traits: --"

	var inh_raw = lineage.get("inheritance", null)
	if inh_raw is Dictionary and not inh_raw.is_empty():
		var parts: Array = []
		for k in ["coat_base", "metabolic_rate", "fatigue_recovery"]:
			if not inh_raw.has(k):
				continue
			var locus = inh_raw[k]
			if locus is Dictionary and locus.get("alleles") is Array:
				var origins: Array = []
				for allele in locus["alleles"]:
					if allele is Dictionary and allele.get("origin_parent_id") != null:
						origins.append("%s[%s]=%s" % [str(allele["origin_parent_id"]), str(allele.get("origin_allele_index", "?")), str(allele.get("value", "?"))])
				if not origins.is_empty():
					parts.append("%s: %s" % [str(k).replace("coat_base", "coat").replace("metabolic_rate", "metabolism").replace("fatigue_recovery", "recovery"), " + ".join(origins)])
			elif locus is String:
				parts.append("%s: %s" % [str(k), locus])
		_lbl_provenance.text = "Inherited alleles:\n%s" % "\n".join(parts)
		_lbl_provenance.visible = not parts.is_empty()
	else:
		_lbl_provenance.text = ""
		_lbl_provenance.visible = false


func _update_family(family: Dictionary, care_val = null) -> void:
	var cap: int = int(family.get("cap", 6))
	var count: int = int(family.get("count", 0))
	_current_cap = cap
	_min_cap = int(family.get("min_cap", 2))
	_max_cap = int(family.get("max_cap", 12))
	if _lbl_cap:
		_lbl_cap.text = "Max Mochlings: %d / %d" % [count, cap]
	if _btn_cap_dec:
		_btn_cap_dec.disabled = _current_cap <= _min_cap
	if _btn_cap_inc:
		_btn_cap_inc.disabled = _current_cap >= _max_cap

	# Pending birth
	var pending = family.get("pending_birth", null)
	var has_pending: bool = (pending is Dictionary and not pending.is_empty())
	if has_pending:
		var sec_rem = float(pending.get("seconds_remaining", 0.0))
		var is_ceremony = bool(pending.get("ceremony", false))
		if is_ceremony:
			_lbl_pending.text = "Weaving a new life: in %.1fs" % sec_rem
		else:
			_lbl_pending.text = "Birth pending: in %.1fs" % sec_rem
		_lbl_pending.visible = true
	else:
		_lbl_pending.visible = false
		_lbl_pending.text = ""

	# Check population cap
	var guiding_raw = family.get("guiding_actor_ids", [])
	var is_guiding: bool = (guiding_raw is Array and not guiding_raw.is_empty())
	if count >= cap:
		_lbl_pair_status.text = "Population at cap (%d/%d)" % [count, cap]
		if _pair_picker:
			_pair_picker.visible = false
		if _btn_guide:
			_btn_guide.disabled = true
			_btn_guide.visible = false
		_btn_pair.disabled = true
		_current_pair_parents.clear()
	elif has_pending:
		_lbl_pair_status.text = "Birth pending..."
		if _pair_picker:
			_pair_picker.visible = false
		if _btn_guide:
			_btn_guide.disabled = true
			_btn_guide.visible = false
		_btn_pair.disabled = true
		_current_pair_parents.clear()
	else:
		# Authoritative pairs check (supports multi-generation adult pair selection)
		var pairs_raw = family.get("pairs", [])
		var valid_pairs: Array = []
		if pairs_raw is Array:
			for p in pairs_raw:
				if p is Dictionary and p.get("parent_ids") is Array and p["parent_ids"].size() == 2:
					valid_pairs.append(p)
		_last_pairs_snapshot = valid_pairs
		if not valid_pairs.is_empty():
			var chosen_idx := _sync_pair_picker(valid_pairs)
			var chosen_pair: Dictionary = valid_pairs[chosen_idx]
			var is_ready = bool(chosen_pair.get("ready", false))
			var p_ids = chosen_pair.get("parent_ids", [])
			_current_pair_parents = p_ids if p_ids is Array else []
			if is_ready:
				_lbl_pair_status.text = "Mochlings ready to pair"
				if _btn_guide:
					_btn_guide.disabled = true
					_btn_guide.visible = false
				_btn_pair.disabled = false
			else:
				var reasons_raw = chosen_pair.get("reasons", [])
				var reasons: Array = []
				var needs_nest_help := false
				var needs_body_care := false
				if reasons_raw is Array:
					for r in reasons_raw:
						var rs := str(r)
						reasons.append(rs)
						if "nest" in rs or "separation" in rs:
							needs_nest_help = true
						if "energy" in rs or "hunger" in rs or "fatigue" in rs:
							needs_body_care = true
				var r_text = ", ".join(reasons) if not reasons.is_empty() else "Conditions not met"
				var guiding_paused_by := ""
				if is_guiding and care_val is Dictionary:
					var care_actors = care_val.get("actors", [])
					if care_actors is Array:
						for crow in care_actors:
							if crow is Dictionary and str(crow.get("mochling_id", "")) in guiding_raw:
								var ex = crow.get("exhaustion", {})
								var rs = crow.get("rest", {})
								if ex is Dictionary and bool(ex.get("active", false)):
									guiding_paused_by = "exhaustion"
									break
								elif rs is Dictionary and bool(rs.get("active", false)):
									guiding_paused_by = "fatigue rest"
				var hint := ""
				if is_guiding and not guiding_paused_by.is_empty() and needs_nest_help:
					hint = " (Guiding paused by %s)" % guiding_paused_by
				elif is_guiding and needs_nest_help and needs_body_care:
					hint = " (Guiding to nest — use Hand Feed below)"
				elif is_guiding and not needs_nest_help and needs_body_care:
					hint = " (In nest — use Hand Feed below)"
				elif is_guiding:
					hint = " (Guiding to nest...)"
				elif needs_nest_help and needs_body_care:
					hint = " (Use Call to Nest & Hand Feed)"
				elif needs_nest_help:
					hint = " (Click Call to Nest)"
				elif needs_body_care:
					hint = " (Use Hand Feed below)"
				_lbl_pair_status.text = "Cannot pair: %s%s" % [r_text, hint]
				if _btn_guide:
					_btn_guide.visible = true
					_btn_guide.text = "Guiding to Nest..." if is_guiding else "Call to Nest"
					_btn_guide.disabled = is_guiding
				_btn_pair.disabled = true
		else:
			if _pair_picker:
				_pair_picker.visible = false
			_lbl_pair_status.text = "No pair candidate"
			if _btn_guide:
				_btn_guide.disabled = true
				_btn_guide.visible = false
			_btn_pair.disabled = true
			_current_pair_parents.clear()

	# Bounded recent events
	var events_raw = family.get("events", [])
	if events_raw is Array and not events_raw.is_empty():
		var recent_strs: Array = []
		# Display up to 3 most recent events in reverse order
		var count_events = events_raw.size()
		var start_idx = maxi(0, count_events - 3)
		for i in range(count_events - 1, start_idx - 1, -1):
			var ev = events_raw[i]
			if ev is Dictionary:
				var kind = str(ev.get("kind", ""))
				var t = float(ev.get("sim_time", 0.0))
				if kind == "birth":
					var c_id = str(ev.get("child_id", "child"))
					recent_strs.append("[%.1fs] Birth: %s" % [t, c_id])
				elif kind == "pairing":
					var p_ids = ev.get("parent_ids", [])
					var p_str = "%s & %s" % [str(p_ids[0]), str(p_ids[1])] if (p_ids is Array and p_ids.size() >= 2) else "parents"
					recent_strs.append("[%.1fs] Paired: %s" % [t, p_str])
				else:
					recent_strs.append("[%.1fs] %s" % [t, kind])
		_lbl_events.text = "Recent:\n" + "\n".join(recent_strs)
	else:
		_lbl_events.text = ""


func _on_btn_pair_pressed() -> void:
	# Client must not fabricate birth events or success status on click
	if not _btn_pair.disabled and _current_pair_parents.size() == 2:
		_btn_pair.disabled = true
		pair_mochlings_requested.emit(str(_current_pair_parents[0]), str(_current_pair_parents[1]))


func _on_btn_guide_pressed() -> void:
	if _btn_guide and not _btn_guide.disabled:
		_btn_guide.disabled = true
		guide_to_nest_requested.emit()


func get_stage_age_text() -> String:
	return _lbl_stage_age.text if _lbl_stage_age else ""


func get_parents_text() -> String:
	return _lbl_parents.text if _lbl_parents else ""


func get_traits_text() -> String:
	return _lbl_traits.text if _lbl_traits else ""


func get_provenance_text() -> String:
	return _lbl_provenance.text if _lbl_provenance else ""


func get_pair_status_text() -> String:
	return _lbl_pair_status.text if _lbl_pair_status else ""


func is_pair_button_disabled() -> bool:
	return _btn_pair.disabled if _btn_pair else true


func is_guide_button_disabled() -> bool:
	return _btn_guide.disabled if _btn_guide else true


func get_pending_text() -> String:
	return _lbl_pending.text if _lbl_pending else ""


func get_ack_error_text() -> String:
	return _lbl_ack_error.text if _lbl_ack_error else ""


func get_events_text() -> String:
	return _lbl_events.text if _lbl_events else ""


func get_pair_picker() -> OptionButton:
	return _pair_picker


func _pair_key(parent_ids: Array) -> String:
	return "%s+%s" % [str(parent_ids[0]), str(parent_ids[1])]


func _display_actor_name(aid: String) -> String:
	if _actor_names_by_id.has(aid):
		return str(_actor_names_by_id[aid])
	return aid


func _sync_pair_picker(valid_pairs: Array) -> int:
	var chosen_idx := -1
	if not _selected_pair_key.is_empty():
		for i in range(valid_pairs.size()):
			if _pair_key(valid_pairs[i]["parent_ids"]) == _selected_pair_key:
				chosen_idx = i
				break
	if chosen_idx < 0:
		# Default to the first ready pair if any, else pairs[0]
		for i in range(valid_pairs.size()):
			if bool(valid_pairs[i].get("ready", false)):
				chosen_idx = i
				break
		if chosen_idx < 0:
			chosen_idx = 0
		_selected_pair_key = _pair_key(valid_pairs[chosen_idx]["parent_ids"])

	if _pair_picker != null:
		_pair_picker.visible = valid_pairs.size() > 1
		if valid_pairs.size() > 1:
			var needs_rebuild := (_pair_picker.item_count != valid_pairs.size())
			var labels: Array[String] = []
			for i in range(valid_pairs.size()):
				var p: Dictionary = valid_pairs[i]
				var pids: Array = p["parent_ids"]
				var a_name := _display_actor_name(str(pids[0]))
				var b_name := _display_actor_name(str(pids[1]))
				var ready_tag := " [ready]" if bool(p.get("ready", false)) else ""
				var lbl := "Pair: %s + %s%s" % [a_name, b_name, ready_tag]
				labels.append(lbl)
				if not needs_rebuild and _pair_picker.get_item_text(i) != lbl:
					needs_rebuild = true
			if needs_rebuild:
				_pair_picker.clear()
				for i in range(valid_pairs.size()):
					_pair_picker.add_item(labels[i], i)
					_pair_picker.set_item_metadata(i, _pair_key(valid_pairs[i]["parent_ids"]))
			if _pair_picker.selected != chosen_idx:
				_pair_picker.select(chosen_idx)
	return chosen_idx


func _on_pair_picker_selected(index: int) -> void:
	if index < 0 or index >= _last_pairs_snapshot.size():
		return
	var p: Dictionary = _last_pairs_snapshot[index]
	var pids: Array = p.get("parent_ids", [])
	if pids.size() == 2:
		_selected_pair_key = _pair_key(pids)
		_current_pair_parents = pids
		var is_ready := bool(p.get("ready", false))
		_btn_pair.disabled = not is_ready
		if is_ready:
			_lbl_pair_status.text = "Mochlings ready to pair"
		else:
			var reasons_raw = p.get("reasons", [])
			var r_strs: Array = []
			if reasons_raw is Array:
				for r in reasons_raw:
					r_strs.append(str(r))
			_lbl_pair_status.text = "Cannot pair: %s" % (", ".join(r_strs) if not r_strs.is_empty() else "Conditions not met")
