extends SceneTree

# Headless tests for ExplanationCard (living-lab-explain/1.1)
# Driven strictly by `artifacts/living-lab-20261102/explanation_events.json` (assembled events).
# Run with: godot --headless --path terrarium -s scripts/explanation_card_tests.gd

const ExplanationCardScript = preload("res://scripts/explanation_card.gd")

const EXPECTED_WEAKEST_CLASS := {
	"mochi-1/1/3/action_executed": "computed",
	"mochi-1/1/30/care_hand_feed": "computed",
	"mochi-2/1/126/body_gate_fired": "computed",
	"mochi-1/1/4/action_executed": "computed",
	"mochi-1/1/48/action_quiet": "observed",
	"mochi-1/1/2/action_rejected": "computed",
}

const FORBIDDEN_CAUSAL_VERBS := [
	"wanted",
	"wants",
	"chose",
	"decided",
	"decides",
	"knew",
	"felt",
	"learned",
	"understood",
	"preferred",
	"tried to",
	"because it",
	"in order to",
]

var _failures: int = 0
var _checks: int = 0


func _init() -> void:
	call_deferred("_run_all")


func _assert(cond: bool, msg: String) -> void:
	_checks += 1
	if not cond:
		_failures += 1
		printerr("FAIL: " + msg)
	else:
		print("PASS: " + msg)


func _load_explanation_events() -> Dictionary:
	# The exported build can only read the resource tree, so the packaged copy is
	# the runtime path; the repository artefact must be byte-identical to it.
	var packaged_path := ExplanationCardScript.PACKAGED_EXPLANATION_EVENTS_PATH
	var source_path := ProjectSettings.globalize_path("res://../artifacts/living-lab-20261102/explanation_events.json")
	_assert(FileAccess.file_exists(packaged_path), "packaged registry exists inside the resource tree at " + packaged_path)
	_assert(FileAccess.file_exists(source_path), "repository artefact exists at " + source_path)
	if not FileAccess.file_exists(packaged_path) or not FileAccess.file_exists(source_path):
		return {}
	var raw_text := FileAccess.get_file_as_string(packaged_path)
	var source_text := FileAccess.get_file_as_string(source_path)
	_assert(raw_text == source_text, "packaged registry is byte-identical to the assembled artefact (no second copy)")
	var parsed = JSON.parse_string(raw_text)
	_assert(parsed is Dictionary, "explanation_events.json parses as JSON Dictionary")
	return parsed if parsed is Dictionary else {}


func _format_doc_key(doc_keys: Dictionary, key_name: String, params: Dictionary) -> String:
	var out := str(doc_keys.get(key_name, ""))
	for k in params.keys():
		var k_str := str(k)
		var val = params[k]
		var plain_s := ""
		if k_str == "decisions" and (val is int or val is float):
			plain_s = "%d" % int(val)
		elif val is float:
			plain_s = str(val)
			if not plain_s.contains(".") and not plain_s.contains("e"):
				plain_s += ".0"
		else:
			plain_s = str(val)
		var signed_s := plain_s
		if (val is float or val is int) and float(val) >= 0.0 and not signed_s.begins_with("+"):
			signed_s = "+" + signed_s
		out = out.replace("{" + k_str + ":+}", signed_s)
		out = out.replace("{" + k_str + "}", plain_s)
	return out


func _run_all() -> void:
	print("=== Living Lab ExplanationCard Headless Tests (explanation_events.json) ===")
	var doc := _load_explanation_events()
	if doc.is_empty():
		quit(1)
		return

	_assert(str(doc.get("schema_version", "")) == "living-lab-explain/1.1", "Top-level schema_version is living-lab-explain/1.1")
	_assert(str(doc.get("ref_contract", "")) == "source-ref/2", "Top-level ref_contract is source-ref/2")
	var doc_keys: Dictionary = doc.get("keys", {}) if doc.get("keys") is Dictionary else {}
	_assert(not doc_keys.is_empty(), "explanation_events.json contains non-empty 'keys' registry")
	var events_list: Array = doc.get("events", []) if doc.get("events") is Array else []
	_assert(events_list.size() >= 6, "explanation_events.json contains 6 assembled events")

	var by_id: Dictionary = {}
	for ev in events_list:
		if ev is Dictionary and ev.has("event_id"):
			by_id[str(ev["event_id"])] = ev

	var required_ids := [
		"mochi-1/1/3/action_executed",   # A_self_eat
		"mochi-1/1/30/care_hand_feed",   # B_hand_feed
		"mochi-2/1/126/body_gate_fired", # C_exhaustion
		"mochi-1/1/4/action_executed",   # D_mask_selected_eat
		"mochi-1/1/48/action_quiet",     # E_honest_negative
		"mochi-1/1/2/action_rejected",   # F_rejected
	]

	var host := Control.new()
	host.name = "TestHost"
	host.size = Vector2(1280, 720)
	root.add_child(host)

	var card = ExplanationCardScript.new()
	host.add_child(card)
	var loaded_keys: Dictionary = card.load_key_registry_from_document(doc)
	_assert(loaded_keys.size() == doc_keys.size(), "ExplanationCard loads runtime keys from doc['keys'] without a local GDScript mirror")

	var seen_ambient_glyphs := {}

	# 1. Render all assembled events from explanation_events.json and assert title, caption, chips, numerals, absence
	for eid in required_ids:
		_assert(by_id.has(eid), "explanation_events.json contains event_id " + eid)
		var event: Dictionary = by_id.get(eid, {})
		var t_key := str(event.get("title_key", ""))
		var c_key := str(event.get("caption_key", ""))
		var ev_params: Dictionary = event.get("parameters", {}) if event.get("parameters") is Dictionary else {}
		_assert(doc_keys.has(t_key), eid + ": doc['keys'] contains title_key '" + t_key + "'")
		_assert(doc_keys.has(c_key), eid + ": doc['keys'] contains caption_key '" + c_key + "'")

		card.render_event(event, doc_keys)
		_assert(card.visible, eid + ": card is visible after render_event")

		# Title & Caption exact match against doc["keys"] + parameters
		var got_title: String = card.get_title_text()
		var expected_title: String = _format_doc_key(doc_keys, t_key, ev_params)
		_assert(
			not got_title.is_empty() and got_title == expected_title,
			eid + ": title text equals rendered doc['keys']['" + t_key + "'] ('" + got_title + "')"
		)

		var got_caption: String = card.get_caption_text()
		var expected_caption: String = _format_doc_key(doc_keys, c_key, ev_params)
		_assert(
			not got_caption.is_empty() and got_caption == expected_caption,
			eid + ": caption text equals rendered doc['keys']['" + c_key + "'] ('" + got_caption + "')"
		)

		# Uniform ambient glyph check (one glyph for every notable event kind; "none" on quiet ticks)
		# Plus ambient label rect inside viewport and text not truncated.
		var amb_glyph: String = card.get_ambient_glyph()
		var amb_rect: Rect2 = card.place_ambient_mark(Vector2(440.0, 420.0), Rect2(0.0, 0.0, 1280.0, 720.0))
		if str(event.get("severity", "")) == "quiet":
			_assert(amb_glyph == "none", eid + ": quiet event has no ambient glyph ('none')")
			_assert(card.get_ambient_text() == "", eid + ": quiet event has empty ambient one-liner")
		else:
			_assert(amb_glyph == "notebook_pin", eid + ": notable event uses uniform ambient glyph 'notebook_pin'")
			_assert(card.get_ambient_text() == expected_title, eid + ": ambient hover text equals rendered title_key")
			_assert(
				Rect2(0.0, 0.0, 1280.0, 720.0).encloses(amb_rect),
				eid + ": ambient label rect %s is inside viewport (1280x720)" % str(amb_rect)
			)
			_assert(
				not card.is_ambient_text_truncated(),
				eid + ": ambient label text ('" + card.get_ambient_text() + "') is not truncated"
			)
			_assert(
				amb_rect.size.x >= card.get_ambient_text_measured_width() + 36.0,
				eid + ": ambient pill width (%.1f) fits full text width (%.1f) + icon/cap padding" % [
					amb_rect.size.x, card.get_ambient_text_measured_width()
				]
			)
			_assert(
				card.get_ambient_text_measured_width() <= card.get_ambient_bubble_inner_width() + 0.5,
				eid + ": ambient text width (%.1f px) fits strictly inside bubble inner width (%.1f px)" % [
					card.get_ambient_text_measured_width(), card.get_ambient_bubble_inner_width()
				]
			)
			seen_ambient_glyphs[amb_glyph] = true

		# Never print invented actor name "Vlček" anywhere on the card
		var full_rendered := (
			card.get_title_text() + " " +
			card.get_meta_text() + " " +
			card.get_caption_text() + " " +
			card.get_numerals_text() + " " +
			"\n".join(card.get_lab_lines())
		)
		_assert(not full_rendered.contains("Vl\u010dek"), eid + ": never prints invented actor name 'Vlček'")

		# Evidence chips:
		#  - Chip 0 shows WEAKEST class in evidence_classes
		#  - Chip 1 is "partial" ("Partial / not recorded", glyph "half_eye") whenever absence is non-empty
		var chips: Array = card.get_evidence_chips()
		var exp_weakest: String = str(EXPECTED_WEAKEST_CLASS.get(eid, "observed"))
		_assert(not chips.is_empty(), eid + ": renders primary evidence chip")
		_assert(
			str(chips[0].get("evidence_class", "")) == exp_weakest,
			eid + ": primary chip shows weakest class '" + exp_weakest + "' (got '" + str(chips[0].get("evidence_class", "")) + "')"
		)

		var abs_entries: Array = event.get("absence", []) if event.get("absence") is Array else []
		if not abs_entries.is_empty():
			_assert(chips.size() == 2, eid + ": renders second chip when absence is non-empty")
			_assert(
				str(chips[1].get("evidence_class", "")) == "partial" and str(chips[1].get("glyph", "")) == "half_eye",
				eid + ": second chip is 'partial' with glyph 'half_eye'"
			)
			_assert(
				str(chips[1].get("label", "")) == "Partial / not recorded",
				eid + ": second chip label is 'Partial / not recorded'"
			)

		# Numerals equal typographic weight (equal font size across all rows, no up-arrow or hero number)
		var num_lines: Array[String] = card.get_numeral_lines()
		var num_sizes: Array[int] = card.get_numeral_font_sizes()
		_assert(
			num_lines.size() >= 2 and num_lines.size() <= 5,
			eid + ": compact numerals block has 2..5 rows (got %d)" % num_lines.size()
		)
		for sz in num_sizes:
			_assert(sz == num_sizes[0], eid + ": all numeral rows have equal font size (%d px, no hero number)" % sz)
		var joined_num: String = card.get_numerals_text()
		_assert(not joined_num.contains("\u2191"), eid + ": numerals contain no up-arrow (\u2191)")

		# Absence lines: each entry rendered as "Not recorded: <what> — <why>"
		var rendered_abs: Array[String] = card.get_absence_lines()
		_assert(
			rendered_abs.size() == abs_entries.size(),
			eid + ": renders each absence entry on its own line (%d lines)" % rendered_abs.size()
		)
		for idx in range(abs_entries.size()):
			var entry: Dictionary = abs_entries[idx]
			var expected_line := "Not recorded: %s \u2014 %s" % [str(entry.get("what", "")), str(entry.get("why", ""))]
			_assert(
				rendered_abs[idx] == expected_line,
				eid + ": absence line %d matches 'Not recorded: <what> — <why>'" % idx
			)

		# Sources drawer toggle
		var src_lines: Array[String] = card.get_source_lines()
		_assert(src_lines.size() == (event.get("source_refs", []) as Array).size(), eid + ": all source_refs rendered")
		_assert(not card._sources_panel.visible, eid + ": sources drawer starts collapsed")
		card.toggle_sources()
		_assert(card._sources_panel.visible, eid + ": sources drawer expands on toggle_sources()")
		card.toggle_sources()
		_assert(not card._sources_panel.visible, eid + ": sources drawer collapses on second toggle_sources()")

	_assert(seen_ambient_glyphs.size() == 1, "All notable events share one uniform ambient glyph ('notebook_pin'); no entity-type-specific ambient glyph")

	# 2. Same-line masked-out top raw verb check when |post_eat - raw_eat| > 0.15 (Screen A & Screen D)
	card.render_event(by_id["mochi-1/1/3/action_executed"])
	var lines_a: Array[String] = card.get_numeral_lines()
	_assert(
		lines_a[0].contains("raw APPROACH 0.8987 \u2192 masked 0.0000") and lines_a[0].contains("raw EAT 0.0957 \u2192 post-mask 0.9450"),
		"A_self_eat shows masked-out top raw verb (APPROACH 0.8987 -> 0.0000) on the SAME line as EAT (0.0957 -> 0.9450)"
	)
	_assert(
		card.get_numerals_text().contains("engram eng_00000000 \u00b7 cue \"red circle\""),
		"A_self_eat renders neutral archival engram row"
	)

	# 3. Screen F (rejected attempt) cue & simulator world-truth check + neutral engram row
	card.render_event(by_id["mochi-1/1/2/action_rejected"])
	var cap_f: String = card.get_caption_text()
	_assert(cap_f.contains("yellow square") and cap_f.contains("0.28"), "F_rejected caption names observable cue 'yellow square' and distance '0.28'")
	_assert(
		cap_f.contains("world truth, not something the creature can see"),
		"F_rejected caption labels rejected_not_edible as simulator world truth, not creature perception"
	)
	_assert(
		card.get_numerals_text().contains("engram eng_00000000 \u00b7 cue \"yellow square\""),
		"F_rejected uses identical neutral archival engram row format"
	)

	# 4. Screen E (honest negative) — zero causal verbs from forbidden list
	card.render_event(by_id["mochi-1/1/48/action_quiet"])
	var e_all_text := (
		card.get_title_text() + " " +
		card.get_caption_text() + " " +
		card.get_numerals_text()
	).to_lower()
	for verb in FORBIDDEN_CAUSAL_VERBS:
		var rx := RegEx.new()
		rx.compile("\\b" + verb + "\\b")
		_assert(
			rx.search(e_all_text) == null,
			"E_honest_negative contains no forbidden causal phrase '" + verb + "'"
		)

	# 5. Utterance exclusion check: action card must NEVER display last_mochi_utterance or last_caretaker_utterance
	var poisoned_action_event: Dictionary = (by_id["mochi-1/1/3/action_executed"] as Dictionary).duplicate(true)
	poisoned_action_event["last_mochi_utterance"] = "more cookie please"
	poisoned_action_event["last_caretaker_utterance"] = "eat the red berry"
	poisoned_action_event["parameters"]["last_mochi_utterance"] = "more cookie please"
	poisoned_action_event["provenance"]["last_caretaker_utterance"] = "eat the red berry"
	card.render_event(poisoned_action_event)
	var dumped_card_text := (
		card.get_title_text() + " " +
		card.get_caption_text() + " " +
		card.get_numerals_text() + " " +
		card.get_absence_text() + " " +
		"\n".join(card.get_lab_lines())
	).to_lower()
	_assert(
		not dumped_card_text.contains("more cookie please") and not dumped_card_text.contains("eat the red berry"),
		"Action card strips and never displays last_mochi_utterance or last_caretaker_utterance"
	)

	# 6. Evidence chip glyph distinctness across all classes (observed, computed, partial, hypothesis_unknown)
	var distinct_glyphs := {}
	var distinct_labels := {}
	for cls in ["observed", "computed", "partial", "hypothesis_unknown"]:
		var probe_ev := {
			"schema_version": "living-lab-explain/1.1",
			"event_id": "mochi-1/1/1/probe_" + cls,
			"title_key": "title.action.quiet",
			"caption_key": "caption.action.quiet",
			"parameters": {"post_wait": 0.5488},
			"evidence_classes": [cls],
			"source_refs": [],
			"absence": [],
		}
		card.render_event(probe_ev)
		var c_list: Array = card.get_evidence_chips()
		_assert(c_list.size() == 1, "Probe with empty absence renders exactly 1 chip for class " + cls)
		distinct_glyphs[str(c_list[0].get("glyph", ""))] = true
		distinct_labels[str(c_list[0].get("label", ""))] = true
		_assert(not card.is_absence_visible(), "Absence panel is hidden when absence is empty")

	_assert(distinct_glyphs.size() == 4, "All 4 L1a evidence chip classes have distinct glyphs: " + str(distinct_glyphs.keys()))
	_assert(distinct_labels.size() == 4, "All 4 L1a evidence chip classes have distinct labels: " + str(distinct_labels.keys()))

	# 7. Bounding rect non-intersection with creature rect & UI rects at 1280x720 and 1280x1280,
	#    plus ambient label rect inside viewport & non-truncated at edge positions,
	#    plus Mode 3 Lab expansion panel rect inside viewport & every rendered line width fitting.
	card.render_event(by_id["mochi-1/1/3/action_executed"], doc_keys)
	var viewports := [
		Rect2(0, 0, 1280, 720),
		Rect2(0, 0, 1280, 1280),
	]
	var creature_positions := [
		Vector2(640, 420),
		Vector2(360, 420),
		Vector2(980, 420),
		Vector2(640, 180),
		Vector2(640, 620),
		Vector2(48, 80),
		Vector2(1232, 80),
	]
	var avoid_ui := [
		Rect2(8, 36, 290, 560),
		Rect2(1214, 44, 58, 28),
	]
	for vp_rect in viewports:
		for c_pos in creature_positions:
			var creature_rect := Rect2(c_pos - Vector2(64, 64), Vector2(128, 128))
			var placed_rect: Rect2 = card.place_card_avoiding(c_pos, creature_rect, vp_rect, avoid_ui)
			_assert(
				placed_rect.size.x >= 220.0 and placed_rect.size.x <= 320.0,
				"Card width within 220..320 px (got %.1f) at vp %s" % [placed_rect.size.x, str(vp_rect.size)]
			)
			_assert(
				not placed_rect.intersects(creature_rect),
				"Card rect %s does not intersect creature rect %s at vp %s" % [
					str(placed_rect), str(creature_rect), str(vp_rect.size)
				]
			)
			_assert(
				vp_rect.encloses(placed_rect),
				"Card rect %s stays inside viewport %s" % [str(placed_rect), str(vp_rect.size)]
			)
			var amb_r: Rect2 = card.get_ambient_rect()
			_assert(
				vp_rect.encloses(amb_r),
				"Ambient label rect %s stays inside viewport %s at pos %s" % [str(amb_r), str(vp_rect.size), str(c_pos)]
			)
			_assert(
				not card.is_ambient_text_truncated(),
				"Ambient label text is not truncated at pos %s" % str(c_pos)
			)

	# 7b. Mode 3 Lab expansion panel rect inside viewport and every rendered line width fits
	for eid in required_ids:
		var ev_lab: Dictionary = by_id[eid]
		card.is_lab_expanded = false
		card.render_event(ev_lab, doc_keys)
		card.toggle_lab()
		_assert(card.is_lab_expanded and card._lab_panel.visible, eid + ": lab expansion panel visible after toggle_lab()")
		var placed_with_lab: Rect2 = card.place_card_avoiding(
			Vector2(640, 420),
			Rect2(576, 356, 128, 128),
			Rect2(0, 0, 1280, 720),
			avoid_ui
		)
		var lab_rect: Rect2 = card.get_lab_panel_rect()
		_assert(
			Rect2(0, 0, 1280, 720).encloses(placed_with_lab) and Rect2(0, 0, 1280, 720).encloses(lab_rect),
			eid + ": lab panel rect %s is inside viewport (1280x720)" % str(lab_rect)
		)
		_assert(
			not lab_rect.intersects(placed_with_lab),
			eid + ": lab panel rect %s does not intersect card rect %s" % [str(lab_rect), str(placed_with_lab)]
		)
		var max_inner_w: float = card.get_lab_inner_width()
		var line_widths: Array[float] = card.get_lab_line_measured_widths()
		var lab_lines: Array[String] = card.get_lab_lines()
		for i in range(line_widths.size()):
			_assert(
				line_widths[i] <= max_inner_w + 0.5,
				eid + ": lab line %d width (%.1f px) fits inside lab inner width (%.1f px): '%s'" % [
					i, line_widths[i], max_inner_w, lab_lines[i]
				]
			)
		card.toggle_lab()

	# 7b-2. Longest ambient title ("EAT executed (mask-selected)") shrink-to-fit inside a tight bubble (180 px)
	card.render_event(by_id["mochi-1/1/3/action_executed"], doc_keys)
	var tight_amb_rect: Rect2 = card.place_ambient_mark(Vector2(440.0, 420.0), Rect2(0.0, 0.0, 1280.0, 720.0), 180.0)
	_assert(
		tight_amb_rect.size.x <= 180.0 and card.get_ambient_text_measured_width() <= card.get_ambient_bubble_inner_width() + 0.5,
		"Longest ambient title ('EAT executed (mask-selected)') shrinks font (%d px) so text width (%.1f px) fits inside bubble inner width (%.1f px)" % [
			card.get_ambient_font_size(), card.get_ambient_text_measured_width(), card.get_ambient_bubble_inner_width()
		]
	)

	# 7b-3. Field labels (actor pill, entity cue label, ambient mark) never intersect and each label's text width fits inside its own bubble
	var field_cases := [
		{
			"name": "A_self_eat",
			"event_id": "mochi-1/1/3/action_executed",
			"actor_pill": "Rezishae (mochi-1)",
			"cue": "red circle",
			"distance": 0.28,
			"expected_entity_label": "red circle (0.28)",
			"cre_pos": Vector2(368.0, 418.0),
			"ent_pos": Vector2(490.0, 495.0),
		},
		{
			"name": "B_hand_feed",
			"event_id": "mochi-1/1/30/care_hand_feed",
			"actor_pill": "Rezishae (mochi-1)",
			"cue": "red circle",
			"distance": null,
			"expected_entity_label": "red circle",
			"cre_pos": Vector2(368.0, 418.0),
			"ent_pos": Vector2(490.0, 495.0),
		},
		{
			"name": "C_exhaustion",
			"event_id": "mochi-2/1/126/body_gate_fired",
			"actor_pill": "Maeni (mochi-2)",
			"cue": "red circle",
			"distance": null,
			"expected_entity_label": "red circle",
			"cre_pos": Vector2(368.0, 418.0),
			"ent_pos": Vector2(490.0, 495.0),
		},
		{
			"name": "F_rejected",
			"event_id": "mochi-1/1/2/action_rejected",
			"actor_pill": "Rezishae (mochi-1)",
			"cue": "yellow square",
			"distance": 0.28,
			"expected_entity_label": "yellow square (0.28)",
			"cre_pos": Vector2(368.0, 418.0),
			"ent_pos": Vector2(490.0, 495.0),
		},
		{
			"name": "F_rejected_close_entity",
			"event_id": "mochi-1/1/2/action_rejected",
			"actor_pill": "Rezishae (mochi-1)",
			"cue": "yellow square",
			"distance": 0.28,
			"expected_entity_label": "yellow square (0.28)",
			"cre_pos": Vector2(430.0, 420.0),
			"ent_pos": Vector2(488.0, 432.0),
		},
	]
	for fc in field_cases:
		var fc_name: String = fc["name"]
		var fc_ev: Dictionary = by_id[fc["event_id"]]
		card.render_event(fc_ev, doc_keys)
		card.place_ambient_mark(fc["cre_pos"], Rect2(0.0, 0.0, 1280.0, 720.0))
		var ent_lbl_str: String = ExplanationCardScript.format_field_entity_label(fc["cue"], fc["distance"])
		_assert(
			ent_lbl_str == fc["expected_entity_label"] and not ent_lbl_str.contains("_"),
			fc_name + ": entity label uses cue (+ distance) rule ('%s'), never raw simulator id" % ent_lbl_str
		)
		var fl: Dictionary = card.place_field_labels(
			fc["cre_pos"],
			fc["actor_pill"],
			fc["ent_pos"],
			ent_lbl_str,
			Rect2(0.0, 0.0, 1280.0, 720.0)
		)
		var r_actor: Rect2 = fl["actor_rect"]
		var r_entity: Rect2 = fl["entity_rect"]
		var r_amb: Rect2 = fl["ambient_rect"]
		_assert(
			r_actor.intersects(r_entity) == false,
			fc_name + ": actor pill rect %s does not intersect entity label rect %s" % [str(r_actor), str(r_entity)]
		)
		_assert(
			r_actor.intersects(r_amb) == false and r_entity.intersects(r_amb) == false,
			fc_name + ": ambient mark rect %s does not intersect actor pill or entity label" % str(r_amb)
		)
		_assert(
			card.get_actor_label_text_measured_width() <= card.get_actor_label_bubble_inner_width() + 0.5,
			fc_name + ": actor pill text width (%.1f px) fits inside its bubble inner width (%.1f px)" % [
				card.get_actor_label_text_measured_width(), card.get_actor_label_bubble_inner_width()
			]
		)
		_assert(
			card.get_entity_label_text_measured_width() <= card.get_entity_label_bubble_inner_width() + 0.5,
			fc_name + ": entity label text width (%.1f px) fits inside its bubble inner width (%.1f px)" % [
				card.get_entity_label_text_measured_width(), card.get_entity_label_bubble_inner_width()
			]
		)

	# 7c. Actor name resolution strictly from actor_name / parameters.actor_label (fallback actor_id)
	var hand_feed_ev: Dictionary = by_id["mochi-1/1/30/care_hand_feed"]
	card.render_event(hand_feed_ev, doc_keys)
	_assert(
		card.get_title_text() == "Caretaker fed Rezishae",
		"B_hand_feed title renders 'Caretaker fed Rezishae' from parameters.actor_label"
	)
	_assert(
		ExplanationCardScript.resolve_actor_label({"actor_id": "mochi-1", "actor_name": "Rezishae"}) == "Rezishae",
		"resolve_actor_label uses actor_name 'Rezishae' for mochi-1"
	)
	_assert(
		ExplanationCardScript.resolve_actor_label({"actor_id": "mochi-2", "actor_name": "Maeni"}) == "Maeni",
		"resolve_actor_label uses actor_name 'Maeni' for mochi-2"
	)
	_assert(
		ExplanationCardScript.resolve_actor_label({"actor_id": "mochi-2"}) == "mochi-2",
		"resolve_actor_label falls back to actor_id when actor_name is absent (never invents a name)"
	)

	# 8. Reduced motion & keyboard accessibility (Esc dismissal, no focus trap)
	card.set_reduced_motion(true)
	card.show_card(true)
	_assert(card.scale == Vector2.ONE, "reduced_motion keeps card scale at Vector2.ONE (no scale animation)")
	_assert(
		card.get_last_transition_duration() <= 0.12,
		"reduced_motion fade duration <= 120 ms (got %.3f s)" % card.get_last_transition_duration()
	)
	_assert(card._btn_dismiss.focus_mode == Control.FOCUS_ALL, "Dismiss button is keyboard focusable (FOCUS_ALL)")
	_assert(card._btn_sources.focus_mode == Control.FOCUS_ALL, "Sources button is keyboard focusable (FOCUS_ALL)")
	_assert(card._btn_lab.focus_mode == Control.FOCUS_ALL, "Lab button is keyboard focusable (FOCUS_ALL)")

	card.grab_focus()
	var esc_ev := InputEventKey.new()
	esc_ev.pressed = true
	esc_ev.keycode = KEY_ESCAPE
	card._unhandled_input(esc_ev)
	_assert(not card.visible, "Pressing Esc dismisses visible ExplanationCard")
	_assert(not card.has_focus(), "Dismissing card via Esc releases focus (never traps focus)")

	# 9. Verify that an unregistered key renders empty string (proving no local GDScript KEYS mirror exists)
	#    and optional g2_hidden_plant numerals contain no ripeness or portion leakage.
	var g2_event := {
		"schema_version": "living-lab-explain/1.1",
		"event_id": "mochi-1/1/18/garden_plant_inspect",
		"timeline_epoch": 1,
		"tick": 18,
		"sim_time": 9.0,
		"actor_id": "mochi-1",
		"domain": "ecology",
		"event_kind": "garden_plant_inspect",
		"severity": "ordinary",
		"title_key": "title.garden.g2_hidden_plant",
		"caption_key": "caption.garden.g2_hidden_plant",
		"parameters": {"entity_id": "berry_bush_1", "species": "berry_bush"},
		"evidence_classes": ["observed", "hypothesis_unknown"],
		"source_refs": [{"source": "WorldState.garden", "field_path": "organism_can_perceive_ripeness"}],
		"absence": [{"what": "plant ripeness and portion state", "why": "withheld when organism_can_perceive_ripeness=false"}],
	}
	card.render_event(g2_event, doc_keys)
	_assert(
		card.get_title_text() == "" and card.get_caption_text() == "",
		"Unregistered key not in doc['keys'] renders empty (no local GDScript mirror)"
	)
	var g2_text := (
		card.get_title_text() + " " +
		card.get_caption_text() + " " +
		card.get_numerals_text()
	).to_lower()
	var ratio_rx := RegEx.new()
	ratio_rx.compile("\\b\\d+\\s*/\\s*\\d+\\b")
	_assert(ratio_rx.search(g2_text) == null, "g2_hidden_plant contains no N/M portion ratio")
	for forbidden_plant_word in ["ripe", "empty", "depleted", "regrowing"]:
		var prx := RegEx.new()
		prx.compile("\\b" + forbidden_plant_word + "\\b")
		_assert(
			prx.search(g2_text) == null,
			"g2_hidden_plant contains no leaked ripeness word '" + forbidden_plant_word + "'"
		)

	# 10. No invented measurement may appear when a parameter is absent.
	#     Earlier revisions substituted 0.45 / 0.975 / 0.28 defaults for missing
	#     fields, which is exactly the fabrication the contract forbids.
	var stripped_care: Dictionary = (by_id["mochi-1/1/30/care_hand_feed"] as Dictionary).duplicate(true)
	for gone in ["energy_before", "energy_after", "hunger_before", "hunger_after", "nutrition"]:
		stripped_care["parameters"].erase(gone)
	card.render_event(stripped_care)
	var stripped_text: String = card.get_numerals_text()
	for invented in ["0.45", "0.975", "0.3", "0.28"]:
		_assert(
			not stripped_text.contains(invented),
			"absent care parameters do not fall back to an invented value ('" + invented + "')"
		)
	_assert(
		not stripped_text.contains("energy"),
		"absent care physiology row is suppressed rather than filled with defaults"
	)

	# 11. A display-only field cannot bypass the verified parameter mechanism.
	var smuggled: Dictionary = (by_id["mochi-1/1/48/action_quiet"] as Dictionary).duplicate(true)
	smuggled["numerals"] = ["invented row 42"]
	card.render_event(smuggled)
	var smuggled_text: String = card.get_numerals_text()
	_assert(
		not smuggled_text.contains("invented row 42"),
		"an event-local 'numerals' array is ignored (numerals come only from verified parameters)"
	)

	# 12. Absence claims and provenance are printed from the record, never defaulted.
	card.render_event(by_id["mochi-1/1/48/action_quiet"])
	_assert(
		not card.get_numerals_text().contains("body_gate"),
		"quiet event does not assert a body-gate state its record does not contain"
	)
	var no_prov: Dictionary = (by_id["mochi-1/1/48/action_quiet"] as Dictionary).duplicate(true)
	no_prov["provenance"] = {}
	card.render_event(no_prov)
	var lab_joined := "\n".join(card.get_lab_lines())
	_assert(
		lab_joined.contains("provenance: not recorded") and not lab_joined.contains("mvp-0.11"),
		"missing provenance is named as not recorded, not replaced by a plausible checkpoint id"
	)

	# 13. Dark inspector consistency, internal scrolling, and expanded drawer containment.
	var panel_sb := card.get_theme_stylebox("panel") as StyleBoxFlat
	_assert(panel_sb != null, "ExplanationCard uses StyleBoxFlat panel")
	if panel_sb != null:
		_assert(
			panel_sb.bg_color.get_luminance() < 0.15,
			"ExplanationCard panel surface uses dark theme luminance (<0.15, got %.3f)" % panel_sb.bg_color.get_luminance()
		)
	var btn_sb := card._btn_sources.get_theme_stylebox("normal") as StyleBoxFlat
	_assert(btn_sb != null and btn_sb.bg_color.get_luminance() < 0.25, "ExplanationCard buttons use dark theme surface")
	_assert(
		ExplanationCardScript.COLOR_INK_PRIMARY.get_luminance() > 0.60,
		"ExplanationCard primary text has high light luminance (>0.60, got %.3f)" % ExplanationCardScript.COLOR_INK_PRIMARY.get_luminance()
	)
	_assert(card.get_node_or_null("MainVBox/BodyScroll") is ScrollContainer, "ExplanationCard body lives inside BodyScroll ScrollContainer")

	var big_ev: Dictionary = (events_list[0] as Dictionary).duplicate(true)
	card.render_event(big_ev, doc_keys)
	card.is_sources_expanded = false
	card.is_lab_expanded = false
	card.toggle_sources()
	card.toggle_lab()
	var small_vp := Rect2(0.0, 0.0, 1280.0, 720.0)
	var sim_notebook_rect := Rect2(950.0, 48.0, 316.0, 620.0)
	var sim_left_rect := Rect2(14.0, 48.0, 290.0, 620.0)
	var expanded_card_rect := card.place_card_avoiding(
		Vector2(620.0, 560.0),
		Rect2(560.0, 500.0, 120.0, 120.0),
		small_vp,
		[sim_left_rect, sim_notebook_rect]
	)
	var expanded_lab_rect := card.get_lab_panel_rect()
	_assert(
		small_vp.encloses(expanded_card_rect),
		"Expanded ExplanationCard %s stays inside 1280x720 viewport" % str(expanded_card_rect)
	)
	_assert(
		not expanded_card_rect.intersects(sim_notebook_rect),
		"Expanded ExplanationCard %s does not overlap LabNotebook %s" % [str(expanded_card_rect), str(sim_notebook_rect)]
	)
	_assert(
		small_vp.encloses(expanded_lab_rect) and not expanded_lab_rect.intersects(sim_notebook_rect),
		"Expanded Lab drawer %s fits viewport and avoids LabNotebook %s" % [str(expanded_lab_rect), str(sim_notebook_rect)]
	)
	card.toggle_lab()
	card.toggle_sources()

	print("=== Summary: %d checks, %d failures ===" % [_checks, _failures])
	quit(1 if _failures > 0 else 0)
