extends SceneTree

const BotanicalTheme = preload("res://scripts/ui/botanical_theme.gd")
const BotanicalHud = preload("res://scripts/ui/botanical_hud.gd")
const FieldJournal = preload("res://scripts/ui/field_journal.gd")

var _passed: int = 0
var _failed: int = 0
var _ran: bool = false
var _hud: Control = null
var _journal: Control = null


func _assert(cond: bool, msg: String) -> void:
	if cond:
		_passed += 1
	else:
		_failed += 1
		printerr("FAIL: " + msg)


func _initialize() -> void:
	_hud = BotanicalHud.new()
	root.add_child(_hud)
	_journal = FieldJournal.new()
	root.add_child(_journal)


func _process(_delta: float) -> bool:
	if _ran:
		return true
	_ran = true
	_run_tests()
	print("BOTANICAL_UI_TESTS: %d passed, %d failed" % [_passed, _failed])
	quit(0 if _failed == 0 else 1)
	return true


func _run_tests() -> void:
	var hud := _hud
	var journal := _journal
	# 1. BotanicalTheme day/night tokens & SVG icons
	var day := BotanicalTheme.tokens(0.0)
	var night := BotanicalTheme.tokens(1.0)
	var dusk := BotanicalTheme.tokens(0.5)
	_assert((day["bg_panel"] as Color).get_luminance() > 0.75, "Day vellum background should be bright")
	_assert((night["bg_panel"] as Color).get_luminance() < 0.20, "Night lantern background should be low luminance")
	_assert((day["text_primary"] as Color).get_luminance() < 0.25, "Day text should be dark sepia")
	_assert((night["text_primary"] as Color).get_luminance() > 0.75, "Night text should be warm ivory")
	for tf in [0.0, 0.25, 0.45, 0.49, 0.5, 0.51, 0.55, 0.75, 1.0]:
		var tok_t := BotanicalTheme.tokens(tf)
		var l_bg := (tok_t["bg_panel"] as Color).get_luminance()
		var l_fg := (tok_t["text_primary"] as Color).get_luminance()
		var lum_gap := absf(l_bg - l_fg)
		_assert(lum_gap > 0.45, "Readable bg/text luminance gap at night_factor=%.2f (got %.2f)" % [tf, lum_gap])

	for icon_name in ["journal", "menu", "pause", "play", "sun", "moon", "eye", "talk", "close", "lab"]:
		var tex := BotanicalTheme.make_svg_icon(icon_name, day["text_primary"], 20)
		_assert(tex != null and tex.get_width() == 20, "SVG icon '%s' renders cleanly" % icon_name)

	# 2. BotanicalHud with 2 founders -> 6 multigenerational creatures
	var state_2 := {
		"tick": 120,
		"mochlings": [
			{"id": "mochi-1", "name": "Burrow", "coat_hex": "#A5D8F3", "pattern": "spotted", "life_stage": "adult", "generation": 0, "body": {"energy": 0.9, "hunger": 0.1, "curiosity": 0.6}},
			{"id": "mochi-2", "name": "Agate", "coat_hex": "#9CDCB4", "pattern": "solid", "life_stage": "adult", "generation": 0, "body": {"energy": 0.8, "hunger": 0.2, "curiosity": 0.5}},
		],
	}
	hud.update_from_world_state(state_2, "mochi-1", Vector2(400, 400), true)
	_assert(hud._portrait_items.size() == 2, "Portrait strip shows 2 founders")
	_assert(not hud._pop_badge.visible, "Population badge hidden for <= 4 creatures")
	_assert(hud._creature_card.visible, "Selected creature card visible for Burrow")
	_assert(hud._card_name_lbl.text == "Burrow", "Card displays selected Mochling name")

	# Scale to 6 creatures
	var list_6: Array = state_2["mochlings"].duplicate(true)
	for i in range(3, 7):
		list_6.append({"id": "mochi-%d" % i, "name": "Sprout%d" % i, "coat_hex": "#E8C69A", "pattern": "striped", "life_stage": "juvenile", "generation": 1, "body": {"energy": 0.7, "hunger": 0.3, "curiosity": 0.8}})
	hud.update_from_world_state({"tick": 200, "mochlings": list_6}, "mochi-4", Vector2(500, 400), true)
	_assert(hud._portrait_items.size() == 6, "Portrait strip scales cleanly to 6 creatures")
	_assert(hud._pop_badge.visible and hud._pop_badge.text == "(6)", "Population badge shows (6) for > 4 creatures")

	# Talk pill + stable typing preserved across night theme transition
	hud.set_talk_open(true)
	hud._talk_input.text = "Want to play ball?"
	hud.apply_theme(1.0, true)
	_assert(hud._talk_pill.visible, "Talk pill stays open during night theme transition")
	_assert(hud._talk_input.text == "Want to play ball?", "Ongoing talk input preserved across theme transition")

	# Observe mode hides chrome and reveals restore button
	hud.set_observe_mode(true)
	_assert(not hud._chrome_layer.visible, "Observe mode hides HUD chrome")
	_assert(hud._observe_restore_btn.visible, "Observe mode exposes restore button")
	hud.set_observe_mode(false)
	_assert(hud._chrome_layer.visible, "Leaving observe mode restores HUD chrome")

	# 3. FieldJournal tabs, episodic vs scrapbook distinction, and honest Field Lab
	journal.open_tab("creature")
	_assert(journal.is_open and journal.visible, "FieldJournal opens cleanly")
	var lab_state := {
		"tick": 320,
		"checkpoint_id": "childes_mvp011_bridge",
		"care_events": [
			{"seq": 1, "tick": 300, "actor_id": "mochi-1", "type": "eat", "summary": "Burrow ate red berry"},
		],
		"family": {"max_creatures": 6, "ready_pairs": []},
		"mochlings": [
			{
				"id": "mochi-1",
				"name": "Burrow",
				"coat_hex": "#A5D8F3",
				"pattern": "spotted",
				"life_stage": "adult",
				"generation": 0,
				"body": {"energy": 0.88, "hunger": 0.14, "fatigue": 0.12, "curiosity": 0.65},
				"memory_bank": {"engrams": [{"summary": "Red berry near nest", "valence": 0.72, "tick": 295}]},
				"debug": {
					"proposed_action": "APPROACH",
					"proposed_target": "blue_ball",
					"executed_action": "WAIT",
					"executed_target": "none",
					"rejection_reason": "out_of_range",
					"speech_adapter": "speech_grounded_v4_rc1.pt",
					"motor_adapter": "traj_disambiguated.pt",
				},
			},
		],
	}
	journal.update_from_world_state(lab_state, "mochi-1", false)
	_assert(journal._c_name_lbl.text == "Burrow", "Journal Creature tab shows Burrow")
	_assert(journal._m_episodic_header.text.contains("1 live engrams"), "Memories tab shows real live episodic count")
	_assert(journal._scrapbook_entries.size() == 1, "Scrapbook ingests real habitat event")
	journal.open_tab("lab")
	_assert(journal._l_decision_lbl.text.contains("APPROACH") and journal._l_decision_lbl.text.contains("WAIT"), "Field Lab exposes proposed vs executed action")
	_assert(journal._l_rejection_lbl.text == "out_of_range", "Field Lab exposes real rejection reason")
	_assert(journal._l_scores_lbl.text.contains("No raw action scores"), "Field Lab refuses to fabricate scores when absent")

	# Night theme on FieldJournal
	journal.apply_theme(1.0, true)
	_assert(absf(journal.night_factor - 1.0) < 0.01, "FieldJournal applies night theme cleanly")

	# 4. Protocol 1.5 nested state (base_color, body, care feed, family pair reason)
	var p15_state := {
		"tick": 500,
		"care": {
			"actors": [
				{"mochling_id": "m-pink", "can_feed": false, "entity_id": "", "reason": "Move hand within 1.5m of the selected Mochling"},
			],
		},
		"family": {
			"cap": 6,
			"count": 2,
			"pairs": [{"parent_ids": ["m-pink", "m-mint"], "ready": false, "reasons": ["too far from nest", "hungry"]}],
		},
		"mochlings": [
			{
				"id": "m-pink",
				"name": "Peony",
				"lineage": {"stage": "adult", "generation": 0, "age_seconds": 95.0, "traits": {"coat": "#FFDFD3", "metabolic_rate": 1.02, "fatigue_recovery": 0.98}},
				"state": {
					"appearance": {"base_color": "#FFDFD3", "pattern": "spotted"},
					"body": {"energy": 0.77, "hunger": 0.31, "fatigue": 0.12, "curiosity": 0.84},
					"is_sleeping": false,
					"motor_mode": "forage",
				},
			},
		],
	}
	hud.update_from_world_state(p15_state, "m-pink", Vector2(300, 300), true)
	var p_item: Dictionary = hud._portrait_items["m-pink"]
	var p_node: Control = p_item["portrait"]
	_assert(p_node.coat_color.is_equal_approx(Color("#FFDFD3")), "Portrait uses actual protocol 1.5 base_color (#FFDFD3)")
	_assert(hud._btn_card_feed.disabled and hud._btn_card_feed.tooltip_text.contains("1.5m"), "Feed button disables with real backend reason when out of reach")
	journal.open_tab("creature")
	journal.update_from_world_state(p15_state, "m-pink", false)
	_assert(journal._c_phys_lbl.text.contains("Energy 77%") and journal._c_phys_lbl.text.contains("Curiosity 84%"), "Journal reads real nested state.body stats (not 0%)")
	_assert(journal._btn_pair_now.disabled and journal._c_pair_status_lbl.text.contains("too far from nest"), "Inactive Pair button explains exact unmet reasons")

	# 5. Actor IDs (mochi-1, mochi-2) humanized to real Mochling names across UI
	var name_map := {"mochi-1": "Burrow", "mochi-2": "Agate", "mochi-10": "Clover"}
	var humanized := BotanicalTheme.humanize_actor_ids("mochi-2 is too far from nest (mochi-10 resting)", name_map)
	_assert(humanized == "Agate is too far from nest (Clover resting)", "humanize_actor_ids replaces whole actor IDs without colliding mochi-1/mochi-10")
