extends PanelContainer

signal rename_requested(mochling_id: String, current_name: String)

# CareCard: Compact care card for the normal Godot game.
# Presentation-only component reflecting projected actor body state,
# motor/sleep state, memory count, and optional top-level ecology regrowth countdown.
# Strict invariants:
# - Body telemetry is read-only; naming emits a separate metadata request.
# - Hidden whenever F1 / F2 / F3 inspector panels are open.

var _lbl_actor: Label = null
var _lbl_energy: Label = null
var _lbl_hunger: Label = null
var _lbl_fatigue: Label = null
var _lbl_motor: Label = null
var _lbl_memories: Label = null
var _lbl_ecology: Label = null
var _lbl_profile: Label = null
var _lbl_traits: Label = null
var _lbl_warning: Label = null
var _lbl_diagnostic: Label = null
var _is_exhausted_state: bool = false

var _cached_actor_id: String = ""
var _actor_name: String = ""
var _rename_button: Button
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
		draw_texture_rect(_moss_accent_tex, Rect2(Vector2(size.x - 46.0, size.y - 22.0), Vector2(40.0, 20.0)), false, Color(1.0, 1.0, 1.0, 0.75))


func _init() -> void:
	name = "CareCard"
	visible = false
	position = Vector2(16, 40)
	size = Vector2(280, 160)
	custom_minimum_size = Vector2(280, 160)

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
	vbox.add_theme_constant_override("separation", 4)
	add_child(vbox)

	_lbl_actor = Label.new()
	_lbl_actor.name = "LblActor"
	_lbl_actor.add_theme_color_override("font_color", Color(0.95, 0.95, 0.98))
	_lbl_actor.add_theme_font_size_override("font_size", 14)
	var identity_row := HBoxContainer.new()
	vbox.add_child(identity_row)
	_lbl_actor.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_actor.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	identity_row.add_child(_lbl_actor)
	_rename_button = Button.new()
	_rename_button.text = "Rename"
	_rename_button.tooltip_text = "Give this Mochling a name"
	_rename_button.pressed.connect(func(): rename_requested.emit(_cached_actor_id, _actor_name))
	identity_row.add_child(_rename_button)

	var hs = HSeparator.new()
	var hs_style = StyleBoxLine.new()
	hs_style.color = Color(0.36, 0.44, 0.34, 0.55)
	hs.add_theme_stylebox_override("separator", hs_style)
	vbox.add_child(hs)

	var grid = GridContainer.new()
	grid.columns = 2
	grid.add_theme_constant_override("h_separation", 12)
	grid.add_theme_constant_override("v_separation", 2)
	vbox.add_child(grid)

	_lbl_energy = _create_val_label("LblEnergy", grid, "Energy:")
	_lbl_hunger = _create_val_label("LblHunger", grid, "Hunger:")
	_lbl_fatigue = _create_val_label("LblFatigue", grid, "Fatigue:")

	_lbl_motor = Label.new()
	_lbl_motor.name = "LblMotor"
	_lbl_motor.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_motor.add_theme_color_override("font_color", Color(0.85, 0.88, 0.9))
	_lbl_motor.add_theme_font_size_override("font_size", 12)
	vbox.add_child(_lbl_motor)

	# Body-gate warning: explains low energy and nonlethal exhaustion. Text comes
	# from the authoritative care view; the card never infers a reason itself.
	_lbl_warning = Label.new()
	_lbl_warning.name = "LblWarning"
	_lbl_warning.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_warning.add_theme_color_override("font_color", Color(0.93, 0.76, 0.42))
	_lbl_warning.add_theme_font_size_override("font_size", 11)
	_lbl_warning.visible = false
	vbox.add_child(_lbl_warning)

	# Observed gameplay diagnostic (read-only): distinguishes why an organism did
	# not eat, did not move, or is not pair-ready without claiming intentions.
	_lbl_diagnostic = Label.new()
	_lbl_diagnostic.name = "LblDiagnostic"
	_lbl_diagnostic.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_diagnostic.add_theme_color_override("font_color", Color(0.76, 0.85, 0.88))
	_lbl_diagnostic.add_theme_font_size_override("font_size", 11)
	_lbl_diagnostic.visible = false
	vbox.add_child(_lbl_diagnostic)

	_lbl_memories = Label.new()
	_lbl_memories.name = "LblMemories"
	_lbl_memories.add_theme_color_override("font_color", Color(0.85, 0.88, 0.9))
	_lbl_memories.add_theme_font_size_override("font_size", 12)
	vbox.add_child(_lbl_memories)

	_lbl_ecology = Label.new()
	_lbl_ecology.name = "LblEcology"
	_lbl_ecology.add_theme_color_override("font_color", Color(0.72, 0.86, 0.78))
	_lbl_ecology.add_theme_font_size_override("font_size", 11)
	_lbl_ecology.visible = false
	vbox.add_child(_lbl_ecology)

	_lbl_profile = Label.new()
	_lbl_profile.name = "LblProfile"
	_lbl_profile.add_theme_color_override("font_color", Color(0.65, 0.75, 0.78))
	_lbl_profile.add_theme_font_size_override("font_size", 11)
	_lbl_profile.visible = false
	vbox.add_child(_lbl_profile)

	# WS-5 heritable personality trait chips: compact genome-derived labels
	# (Curious / Reflective, Bold / Cautious, Social / Independent, Balanced).
	# Read-only text from the authoritative care view; never inferred here.
	_lbl_traits = Label.new()
	_lbl_traits.name = "LblTraits"
	_lbl_traits.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_traits.add_theme_color_override("font_color", Color(0.83, 0.78, 0.9))
	_lbl_traits.add_theme_font_size_override("font_size", 11)
	_lbl_traits.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	_lbl_traits.visible = false
	vbox.add_child(_lbl_traits)


func _format_energy_text(raw_val) -> String:
	if not (raw_val is float or raw_val is int):
		return "--"
	var v := float(raw_val)
	var word := "lively" if v >= 0.70 else ("steady" if v >= 0.40 else ("low" if v >= 0.18 else "exhausted"))
	return "%.1f%% (%s)" % [v * 100.0, word]


func _format_hunger_text(raw_val) -> String:
	if not (raw_val is float or raw_val is int):
		return "--"
	var v := float(raw_val)
	var word := "well-fed" if v < 0.30 else ("peckish" if v < 0.60 else ("hungry" if v < 0.85 else "very hungry"))
	return "%.1f%% (%s)" % [v * 100.0, word]


func _format_fatigue_text(raw_val) -> String:
	if not (raw_val is float or raw_val is int):
		return "--"
	var v := float(raw_val)
	var word := "rested" if v < 0.35 else ("tiring" if v < 0.65 else "drowsy")
	return "%.1f%% (%s)" % [v * 100.0, word]


func _create_val_label(p_name: String, parent: Node, title: String) -> Label:
	var lbl_title = Label.new()
	lbl_title.text = title
	lbl_title.add_theme_color_override("font_color", Color(0.65, 0.75, 0.78))
	lbl_title.add_theme_font_size_override("font_size", 12)
	parent.add_child(lbl_title)

	var val_lbl = Label.new()
	val_lbl.name = p_name
	val_lbl.add_theme_color_override("font_color", Color(0.9, 0.92, 0.95))
	val_lbl.add_theme_font_size_override("font_size", 12)
	parent.add_child(val_lbl)
	return val_lbl


func clear_card() -> void:
	_cached_actor_id = ""
	_rename_button.disabled = true
	_lbl_actor.text = "No creature selected"
	_lbl_energy.text = "--"
	_lbl_hunger.text = "--"
	_lbl_fatigue.text = "--"
	_lbl_motor.text = "State: --"
	_lbl_memories.text = "Memories: 0"
	_lbl_ecology.visible = false
	_lbl_ecology.text = ""
	_lbl_profile.visible = false
	_lbl_profile.text = ""
	if _lbl_traits:
		_lbl_traits.visible = false
		_lbl_traits.text = ""
	_lbl_warning.visible = false
	_lbl_warning.text = ""
	if _lbl_diagnostic:
		_lbl_diagnostic.visible = false
		_lbl_diagnostic.text = ""
	_is_exhausted_state = false


func update_care_card(projected_state: Dictionary) -> void:
	if projected_state.is_empty():
		clear_card()
		return

	# Determine actor identity
	var inspected = projected_state.get("inspected_actor", null)
	var actor_id: String = ""
	var actor_name: String = ""

	if inspected is Dictionary and not inspected.is_empty():
		actor_id = str(inspected.get("id", ""))
		actor_name = str(inspected.get("name", actor_id))
	elif projected_state.has("mochlings"):
		var raw_list = projected_state.get("mochlings")
		if raw_list is Array and raw_list.is_empty():
			clear_card()
			return

	var raw_state = projected_state.get("mochling", {})
	var m_state: Dictionary = raw_state if raw_state is Dictionary else {}
	if m_state.is_empty():
		clear_card()
		return

	if actor_id.is_empty():
		# Legacy snapshot: actor name/id not explicitly enveloped
		actor_id = "primary"
		actor_name = "Mochling"

	if _cached_actor_id != actor_id:
		_cached_actor_id = actor_id

	_actor_name = actor_name
	_rename_button.disabled = actor_id == "primary"
	_lbl_actor.text = "%s [%s]" % [actor_name, actor_id]

	# Body state
	var raw_body = m_state.get("body", {})
	var body: Dictionary = raw_body if raw_body is Dictionary else {}
	var raw_energy = body.get("energy", null)
	var raw_hunger = body.get("hunger", null)
	var raw_fatigue = body.get("fatigue", null)

	_lbl_energy.text = _format_energy_text(raw_energy)
	_lbl_hunger.text = _format_hunger_text(raw_hunger)
	_lbl_fatigue.text = _format_fatigue_text(raw_fatigue)

	var is_sleeping: bool = bool(m_state.get("is_sleeping", false))
	var is_resting: bool = bool(m_state.get("is_resting", false))
	var is_exhausted: bool = bool(m_state.get("is_exhausted", false))
	var exhausted_ticks: int = int(m_state.get("exhausted_ticks", 0))
	# Authoritative release transition from the backend decision history. A merely
	# low energy number (or a legacy profile with no gate) is NOT recovery.
	var released: bool = bool(m_state.get("recovered_from_exhaustion", false))
	var motor_mode: String = str(m_state.get("motor_mode", "idle"))
	var rest_ticks: int = int(m_state.get("rest_ticks", 0))
	_is_exhausted_state = is_exhausted

	var family = projected_state.get("family", {})
	var pending = family.get("pending_birth", null) if family is Dictionary else null
	var nesting: bool = pending is Dictionary and bool(pending.get("ceremony", false)) and actor_id in pending.get("parent_ids", [])
	# Current ceremony state is separate from the last executed action receipt.
	# Precedence mirrors the runtime body gates: ceremony, then nonlethal energy
	# exhaustion, then the fatigue-rest reflex, then ordinary motor state. Each
	# label is distinct so hungry/tired/sleeping/exhausted/recovering never blur.
	if nesting:
		_lbl_motor.text = "State: nesting ceremony" + (" · sleeping" if is_sleeping else "")
	elif is_exhausted:
		var exh_txt := "exhausted \u2014 body stopped, recovering"
		if exhausted_ticks > 0:
			exh_txt += " [%d tick%s]" % [exhausted_ticks, "" if exhausted_ticks == 1 else "s"]
		_lbl_motor.text = "State: %s" % exh_txt
	elif is_resting:
		var rest_txt := "resting (body reflex)"
		if rest_ticks > 0:
			rest_txt += " [%d tick%s, min 25]" % [rest_ticks, "" if rest_ticks == 1 else "s"]
		if is_sleeping:
			_lbl_motor.text = "State: sleeping · %s" % rest_txt
		else:
			_lbl_motor.text = "State: %s (%s)" % [rest_txt, motor_mode]
	elif is_sleeping:
		_lbl_motor.text = "State: sleeping (%s)" % motor_mode
	elif released:
		var rec_pct := 0.0
		if raw_energy is float or raw_energy is int:
			rec_pct = float(raw_energy) * 100.0
		_lbl_motor.text = "State: recovering from exhaustion (%.0f%%) (%s)" % [
			rec_pct, motor_mode]
	else:
		_lbl_motor.text = "State: %s" % motor_mode

	# Memory-bank count
	var mem_count = m_state.get("memory_bank_count", 0)
	var count_val: int = int(mem_count) if (mem_count is int or mem_count is float) else 0
	_lbl_memories.text = "Memories: %d" % count_val

	# Optional top-level ecology regrowth countdown
	_update_ecology(projected_state.get("ecology", null))

	# Optional care profile and body-gate warning
	_update_profile(projected_state.get("care", null))
	_update_traits(projected_state.get("care", null), actor_id)
	_update_care_warning(projected_state.get("care", null), actor_id)


func _update_traits(care_val, actor_id: String) -> void:
	# Genome-derived trait chips, projected by the backend care view. The card
	# only renders labels it actually received; a legacy care view without
	# genome information shows no traits row at all.
	if _lbl_traits == null:
		return
	if not (care_val is Dictionary):
		_lbl_traits.visible = false
		_lbl_traits.text = ""
		return
	var rows = care_val.get("actors", [])
	var row: Dictionary = {}
	if rows is Array:
		for entry in rows:
			if entry is Dictionary and str(entry.get("mochling_id", "")) == actor_id:
				row = entry
				break
		if row.is_empty() and actor_id == "primary" and not rows.is_empty() \
				and rows[0] is Dictionary:
			row = rows[0]
	if not row.has("traits"):
		_lbl_traits.visible = false
		_lbl_traits.text = ""
		return
	var raw_traits = row.get("traits", [])
	var traits: Array = raw_traits if raw_traits is Array else []
	var chips: Array[String] = []
	for raw_chip in traits:
		var chip := str(raw_chip).strip_edges()
		if not chip.is_empty():
			chips.append(chip)
	if chips.is_empty():
		_lbl_traits.visible = false
		_lbl_traits.text = ""
		return
	_lbl_traits.text = "Traits: " + " · ".join(chips)
	_lbl_traits.visible = true


func _update_profile(care_val) -> void:
	if not (care_val is Dictionary):
		_lbl_profile.visible = false
		_lbl_profile.text = ""
		return

	var prof = care_val.get("profile", null)
	if not (prof is Dictionary):
		_lbl_profile.visible = false
		_lbl_profile.text = ""
		return

	var prof_name: String = str(prof.get("name", ""))
	if prof_name == "cozy-v3":
		_lbl_profile.text = "Care pace: relaxed (v3) \u00b7 nonlethal exhaustion"
		_lbl_profile.visible = true
	elif prof_name == "cozy-v2":
		_lbl_profile.text = "Care pace: relaxed \u00b7 nonlethal exhaustion"
		_lbl_profile.visible = true
	elif prof_name == "cozy-v1":
		_lbl_profile.text = "Care pace: relaxed"
		_lbl_profile.visible = true
	elif prof_name == "legacy":
		_lbl_profile.text = "Care pace: standard"
		_lbl_profile.visible = true
	elif not prof_name.is_empty():
		_lbl_profile.text = "Care pace: %s" % prof_name
		_lbl_profile.visible = true
	else:
		_lbl_profile.visible = false
		_lbl_profile.text = ""


func _update_care_warning(care_val, actor_id: String) -> void:
	if not (care_val is Dictionary):
		_lbl_warning.visible = false
		_lbl_warning.text = ""
		return
	var rows = care_val.get("actors", [])
	if not (rows is Array):
		_lbl_warning.visible = false
		_lbl_warning.text = ""
		return
	var row: Dictionary = {}
	for entry in rows:
		if entry is Dictionary and str(entry.get("mochling_id", "")) == actor_id:
			row = entry
			break
	# Legacy single-creature snapshots use the "primary" placeholder id, while
	# the care view always names actors explicitly; fall back to the first row.
	if row.is_empty() and actor_id == "primary" and not rows.is_empty() \
			and rows[0] is Dictionary:
		row = rows[0]
	var warn := str(row.get("warning", "")).strip_edges()
	_lbl_warning.text = warn
	_lbl_warning.visible = not warn.is_empty()

	if _lbl_diagnostic:
		var diag_val = row.get("diagnostic", null)
		var diag_summary := ""
		var diag_cat := ""
		if diag_val is Dictionary:
			diag_cat = str(diag_val.get("category", ""))
			diag_summary = str(diag_val.get("summary", "")).strip_edges()
		# Avoid duplicating the exhaustion warning already displayed above.
		if diag_cat == "physical_exhaustion" and not warn.is_empty() and diag_summary.begins_with("Physical exhaustion"):
			diag_summary = ""
		_lbl_diagnostic.text = diag_summary
		_lbl_diagnostic.visible = not diag_summary.is_empty()


func _update_ecology(eco_val) -> void:
	if not (eco_val is Dictionary):
		_lbl_ecology.visible = false
		_lbl_ecology.text = ""
		return

	var regrowing = eco_val.get("regrowing", null)
	if not (regrowing is Array) or regrowing.is_empty():
		_lbl_ecology.visible = false
		_lbl_ecology.text = ""
		return

	var min_entry: Dictionary = {}
	var min_sec: float = INF

	for entry in regrowing:
		if entry is Dictionary:
			var sec = entry.get("seconds_remaining", null)
			if (sec is float or sec is int) and float(sec) < min_sec:
				min_sec = float(sec)
				min_entry = entry

	if min_entry.is_empty() or min_sec == INF:
		_lbl_ecology.visible = false
		_lbl_ecology.text = ""
		return

	var cue_text: String = str(min_entry.get("cue", "resource"))
	if min_sec <= 0.0:
		_lbl_ecology.text = "Next regrowth (%s): waiting for space" % cue_text
	else:
		_lbl_ecology.text = "Next regrowth (%s): in %.1fs" % [cue_text, min_sec]
	_lbl_ecology.visible = true


func get_actor_text() -> String:
	return _lbl_actor.text if _lbl_actor else ""


func get_energy_text() -> String:
	return _lbl_energy.text if _lbl_energy else ""


func get_hunger_text() -> String:
	return _lbl_hunger.text if _lbl_hunger else ""


func get_fatigue_text() -> String:
	return _lbl_fatigue.text if _lbl_fatigue else ""


func get_warning_text() -> String:
	return _lbl_warning.text if _lbl_warning else ""


func get_diagnostic_text() -> String:
	return _lbl_diagnostic.text if _lbl_diagnostic else ""


func is_warning_visible() -> bool:
	return _lbl_warning.visible if _lbl_warning else false


func is_exhausted_state() -> bool:
	return _is_exhausted_state


func get_motor_text() -> String:
	return _lbl_motor.text if _lbl_motor else ""


func get_memories_text() -> String:
	return _lbl_memories.text if _lbl_memories else ""


func get_ecology_text() -> String:
	return _lbl_ecology.text if _lbl_ecology else ""


func get_profile_text() -> String:
	return _lbl_profile.text if _lbl_profile else ""


func get_traits_text() -> String:
	return _lbl_traits.text if _lbl_traits else ""


func is_traits_visible() -> bool:
	return _lbl_traits.visible if _lbl_traits else false
