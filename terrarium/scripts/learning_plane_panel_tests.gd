extends SceneTree

# Headless validator for the F3 learning plane panel (MVP-0.14 slice 2).
# Run with: godot --headless --path terrarium -s res://scripts/learning_plane_panel_tests.gd
# Covers: legacy v1.3 tolerance, decision summaries and engram text,
# consolidation cards, lazy hidden rendering, flat-trace honesty,
# identical-payload no-rebuild behaviour, and dynamic verb-set rendering.

func _init() -> void:
	print("====================================================================")
	print(" LEARNING PLANE PANEL VALIDATOR (MVP-0.14 SLICE 2)")
	print("====================================================================")

	# (a) LEGACY TOLERANCE: a v1.3 payload has no learning_plane key at all.
	print("[RUN] (a) LEGACY TOLERANCE...")
	var panel_a = load("res://scripts/learning_plane_panel.gd").new()
	panel_a.is_visible_plane = true
	root.add_child(panel_a)
	await process_frame
	panel_a.update_learning_plane({"tick": 3, "protocol_version": "1.3"})
	if panel_a.decision_count() != 0:
		_fail("(a) expected 0 decisions, got %d" % panel_a.decision_count())
		return
	if panel_a.rendered_card_count() != 0:
		_fail("(a) expected 0 rendered cards for a legacy payload")
		return
	if panel_a.plane_note_text().find("1.4") == -1:
		_fail("(a) note must mention protocol 1.4, got: " + panel_a.plane_note_text())
		return
	print("  [PASS] (a) LEGACY TOLERANCE: zero cards, honest upgrade hint.")
	panel_a.queue_free()
	await process_frame

	# (b) DECISION SUMMARIES + ENGRAM: proposed selection semantics verbatim.
	print("[RUN] (b) DECISION SUMMARIES + ENGRAM...")
	var panel_b = load("res://scripts/learning_plane_panel.gd").new()
	panel_b.is_visible_plane = true
	root.add_child(panel_b)
	await process_frame
	var state_b := _decision_payload()
	panel_b.update_learning_plane(state_b)
	var expect_b0 := "T1  EAT red_berry  ·  success  ·  exploit  ·  recalled 1  ·  wrote eng_00000002"
	var expect_b1 := "T2  EAT yellow_rock  ·  rejected: not edible  ·  exploratory  ·  recalled 0  ·  wrote none"
	if panel_b.decision_text(0) != expect_b0:
		_fail("(b) decision 0 mismatch: " + panel_b.decision_text(0))
		return
	if panel_b.decision_text(1) != expect_b1:
		_fail("(b) decision 1 mismatch: " + panel_b.decision_text(1))
		return
	if panel_b.engram_write_text().find("T1") == -1:
		_fail("(b) engram text must carry the tick: " + panel_b.engram_write_text())
		return
	if panel_b.engram_write_text().find("red circle") == -1:
		_fail("(b) engram text must carry the observable cue: " + panel_b.engram_write_text())
		return
	if panel_b.plane_note_text().find("Flat") != -1:
		_fail("(b) a peaked trace must not show the flat caption")
		return
	if panel_b.rendered_card_count() != 3:
		_fail("(b) expected 3 rendered cards, got %d" % panel_b.rendered_card_count())
		return
	print("  [PASS] (b) DECISION SUMMARIES + ENGRAM: proposals, statuses, cue text.")
	panel_b.queue_free()
	await process_frame

	# (c) CONSOLIDATION CARD: night audit rendered with the shared tick.
	print("[RUN] (c) CONSOLIDATION CARD...")
	var panel_c = load("res://scripts/learning_plane_panel.gd").new()
	panel_c.is_visible_plane = true
	root.add_child(panel_c)
	await process_frame
	var state_c := _decision_payload()
	var plane_c: Dictionary = state_c["learning_plane"]
	plane_c["consolidation_events"] = [{
		"tick": 2, "sim_time": 240.0, "consolidation_index": 1,
		"merged_count": 2, "consolidated_count": 1, "pruned_count": 0,
		"remaining_count": 4,
	}]
	panel_c.update_learning_plane(state_c)
	if panel_c.rendered_card_count() != 4:
		_fail("(c) expected 4 rendered cards, got %d" % panel_c.rendered_card_count())
		return
	var expect_c := "NIGHT  T2  #1  ·  merged 2  ·  consolidated 1  ·  pruned 0  ·  bank 4"
	if panel_c.consolidation_text(0) != expect_c:
		_fail("(c) consolidation mismatch: " + panel_c.consolidation_text(0))
		return
	print("  [PASS] (c) CONSOLIDATION CARD: audit counters with shared tick.")
	panel_c.queue_free()
	await process_frame

	# (d) LAZY BUILD: a hidden panel keeps data but renders nothing until shown.
	print("[RUN] (d) LAZY BUILD...")
	var panel_d = load("res://scripts/learning_plane_panel.gd").new()
	panel_d.is_visible_plane = false
	root.add_child(panel_d)
	await process_frame
	var state_d := _decision_payload()
	var plane_d: Dictionary = state_d["learning_plane"]
	plane_d["consolidation_events"] = [{
		"tick": 2, "sim_time": 240.0, "consolidation_index": 1,
		"merged_count": 2, "consolidated_count": 1, "pruned_count": 0,
		"remaining_count": 4,
	}]
	panel_d.update_learning_plane(state_d)
	if panel_d.decision_count() != 2:
		_fail("(d) hidden panel must still track 2 decisions")
		return
	if panel_d.rendered_card_count() != 0:
		_fail("(d) hidden panel must render 0 cards, got %d" % panel_d.rendered_card_count())
		return
	panel_d.toggle_plane()
	if not panel_d.is_visible_plane:
		_fail("(d) toggle_plane must show the panel")
		return
	if panel_d.rendered_card_count() != 4:
		_fail("(d) shown panel must render 4 cards, got %d" % panel_d.rendered_card_count())
		return
	if panel_d.decision_text(0).find("T1") == -1:
		_fail("(d) shown panel must expose decision text: " + panel_d.decision_text(0))
		return
	print("  [PASS] (d) LAZY BUILD: hidden data kept, cards built only when shown.")
	panel_d.queue_free()
	await process_frame

	# (e) FLAT TRACE HONESTY: an uninformative trace gets the honest caption.
	print("[RUN] (e) FLAT TRACE HONESTY...")
	var panel_e = load("res://scripts/learning_plane_panel.gd").new()
	panel_e.is_visible_plane = true
	root.add_child(panel_e)
	await process_frame
	var flat_entry := {
		"tick": 5,
		"selected_verb": "look",
		"target_id": "green_star",
		"action_status": "success",
		"raw_verb_probs": _probs(0.20, 0.20, 0.20, 0.20, 0.20),
		"post_mask_verb_probs": _probs(0.20, 0.20, 0.20, 0.20, 0.20),
		"exploration_fired": false,
		"retrieved_memories": [],
		"memory_written": null,
	}
	panel_e.update_learning_plane({
		"tick": 5,
		"protocol_version": "1.4",
		"learning_plane": {
			"decision_history": [flat_entry],
			"last_engram_write": null,
			"consolidation_events": [],
		},
	})
	if panel_e.plane_note_text().find("Flat") == -1:
		_fail("(e) flat trace must show the honest caption, got: " + panel_e.plane_note_text())
		return
	if panel_e.rendered_card_count() != 1:
		_fail("(e) expected 1 decision card, got %d" % panel_e.rendered_card_count())
		return
	print("  [PASS] (e) FLAT TRACE HONESTY: boring data captioned as boring.")
	panel_e.queue_free()
	await process_frame

	# (f) NO REBUILD: an identical payload never tears down and rebuilds cards.
	print("[RUN] (f) NO REBUILD...")
	var panel_f = load("res://scripts/learning_plane_panel.gd").new()
	panel_f.is_visible_plane = true
	root.add_child(panel_f)
	await process_frame
	var state_f := _decision_payload()
	var plane_f: Dictionary = state_f["learning_plane"]
	plane_f["consolidation_events"] = [{
		"tick": 2, "sim_time": 240.0, "consolidation_index": 1,
		"merged_count": 2, "consolidated_count": 1, "pruned_count": 0,
		"remaining_count": 4,
	}]
	panel_f.update_learning_plane(state_f)
	panel_f.update_learning_plane(state_f)
	var cards_f = panel_f.get_node("VBox/Scroll/CardsContainer")
	if cards_f.get_children().size() != 4:
		_fail("(f) identical payload rebuilt cards: %d children" % cards_f.get_children().size())
		return
	if panel_f.rendered_card_count() != 4:
		_fail("(f) expected 4 rendered cards, got %d" % panel_f.rendered_card_count())
		return
	print("  [PASS] (f) NO REBUILD: identical payloads leave the cards untouched.")
	panel_f.queue_free()
	await process_frame

	# (g) DYNAMIC VERB SET: rows follow the telemetry, not a hardcoded list.
	print("[RUN] (g) DYNAMIC VERB SET...")
	var panel_g = load("res://scripts/learning_plane_panel.gd").new()
	panel_g.is_visible_plane = true
	root.add_child(panel_g)
	await process_frame
	var push_entry := {
		"tick": 7,
		"selected_verb": "push",
		"target_id": "blue_block",
		"action_status": "success",
		"raw_verb_probs": {"look": 0.02, "approach": 0.02, "retreat": 0.02, "eat": 0.02, "wait": 0.02, "push": 0.90},
		"post_mask_verb_probs": {"look": 0.02, "approach": 0.02, "retreat": 0.02, "eat": 0.02, "wait": 0.02, "push": 0.90},
		"exploration_fired": false,
		"retrieved_memories": [],
		"memory_written": null,
	}
	panel_g.update_learning_plane({
		"tick": 7,
		"protocol_version": "1.4",
		"learning_plane": {
			"decision_history": [push_entry],
			"last_engram_write": null,
			"consolidation_events": [],
		},
	})
	if panel_g.decision_text(0).find("PUSH blue_block") == -1:
		_fail("(g) proposed push verb missing from summary: " + panel_g.decision_text(0))
		return
	if panel_g.plane_note_text().find("Flat") != -1:
		_fail("(g) a push-dominated trace must not show the flat caption")
		return
	var card_g = panel_g.get_node("VBox/Scroll/CardsContainer").get_child(0)
	var col_g = card_g.get_child(0)
	if col_g.get_child_count() != 7:
		_fail("(g) expected title plus 6 verb rows, got %d children" % col_g.get_child_count())
		return
	var has_push_row := false
	for child in col_g.get_children():
		if child.get_child_count() > 0 and child.get_child(0).text == "push":
			has_push_row = true
	if not has_push_row:
		_fail("(g) no rendered row for the push verb")
		return
	print("  [PASS] (g) DYNAMIC VERB SET: telemetry vocabulary rendered in full.")
	panel_g.queue_free()
	await process_frame

	# (h) LONG TELEMETRY: trailing fields remain readable inside the fixed panel.
	print("[RUN] (h) LONG TELEMETRY...")
	var panel_h = load("res://scripts/learning_plane_panel.gd").new()
	panel_h.is_visible_plane = true
	panel_h.size = Vector2(544, 380)
	root.add_child(panel_h)
	var state_h := _decision_payload()
	state_h["learning_plane"]["decision_history"][0]["target_id"] = "spawned_blue_block_1234567890".repeat(3)
	state_h["learning_plane"]["last_engram_write"]["cue"] = "blue star with a green stripe ".repeat(8)
	panel_h.update_learning_plane(state_h)
	for _frame in range(4):
		await process_frame
	var cards_h = panel_h.get_node("VBox/Scroll/CardsContainer")
	var title_h = cards_h.get_child(0).get_child(0).get_child(0)
	var engram_h = cards_h.get_child(2).get_child(0)
	for label in [title_h, engram_h]:
		if label.clip_text or label.autowrap_mode != TextServer.AUTOWRAP_WORD_SMART or label.get_line_count() <= 1:
			_fail("(h) long decision/engram fields must wrap into readable lines")
			return
	if panel_h.size.x > 544.0 or panel_h.size.y > 380.0:
		_fail("(h) wrapped telemetry expanded the fixed panel")
		return
	print("  [PASS] (h) LONG TELEMETRY: decision and engram metadata wrap inside fixed panel.")
	panel_h.queue_free()
	await process_frame

	print("====================================================================")
	print(" [ALL PASS] All learning plane panel validator tests passed.")
	print("====================================================================")
	quit(0)


func _fail(message: String) -> void:
	print("[FAIL] " + message)
	quit(1)


func _probs(l: float, a: float, r: float, e: float, w: float) -> Dictionary:
	return {"look": l, "approach": a, "retreat": r, "eat": e, "wait": w}


func _decision_payload() -> Dictionary:
	var entry1 := {
		"tick": 1,
		"selected_verb": "eat",
		"target_id": "red_berry",
		"action_status": "success",
		"raw_verb_probs": _probs(0.12, 0.08, 0.05, 0.68, 0.07),
		"post_mask_verb_probs": _probs(0.13, 0.09, 0.05, 0.64, 0.09),
		"exploration_fired": false,
		"retrieved_memories": [{"id": "eng_00000001", "similarity": 0.62}],
		"memory_written": "eng_00000002",
	}
	var entry2 := {
		"tick": 2,
		"selected_verb": "eat",
		"target_id": "yellow_rock",
		"action_status": "rejected_not_edible",
		"raw_verb_probs": _probs(0.10, 0.10, 0.10, 0.55, 0.15),
		"post_mask_verb_probs": _probs(0.11, 0.11, 0.11, 0.49, 0.18),
		"exploration_fired": true,
		"retrieved_memories": [],
		"memory_written": null,
	}
	var engram := {
		"tick": 1,
		"id": "eng_00000002",
		"cue": "red circle",
		"action_verb": "eat",
		"target_id": "red_berry",
		"outcome_status": "success",
		"delta_hunger": -0.18,
		"delta_energy": 0.04,
		"reward": 0.35,
		"salience": 0.81,
	}
	return {
		"tick": 2,
		"protocol_version": "1.4",
		"learning_plane": {
			"decision_history": [entry1, entry2],
			"last_engram_write": engram,
			"consolidation_events": [],
		},
	}
