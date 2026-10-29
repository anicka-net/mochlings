extends SceneTree

# Headless validator for physiological rest, proposal/execution/source split,
# layout reflow, and presentation invariants.
# Run with: godot --headless --path terrarium -s res://scripts/rest_execution_tests.gd

func _fail(msg: String) -> void:
	printerr("[FAIL] " + msg)
	quit(1)

func _init() -> void:
	print("====================================================================")
	print(" REST & EXECUTION SEPARATION VALIDATOR")
	print("====================================================================")

	var main_scene = load("res://scenes/main.tscn")
	if not main_scene:
		_fail("Could not load res://scenes/main.tscn")
		return

	var main_node = main_scene.instantiate()
	root.add_child(main_node)
	await process_frame

	var care_card = main_node.get_node_or_null("CareCard")
	var family_ui = main_node.get_node_or_null("FamilyUI")
	var hand_feed = main_node.get_node_or_null("HandFeedControl")
	var debug_overlay = main_node.get_node_or_null("DebugOverlay")
	var learning_plane = main_node.get_node_or_null("LearningPlanePanel")
	var terrarium_view = main_node.get_node_or_null("TerrariumView")

	if not care_card or not family_ui or not hand_feed or not debug_overlay or not learning_plane:
		_fail("Required nodes missing from main scene")
		return

	# Load synthetic population_state fixture
	var fixture_file = FileAccess.open("res://fixtures/population_state.json", FileAccess.READ)
	if not fixture_file:
		_fail("Could not open res://fixtures/population_state.json")
		return
	var json_str = fixture_file.get_as_text()
	fixture_file.close()
	var test_json = JSON.new()
	var err = test_json.parse(json_str)
	if err != OK:
		_fail("JSON parse error on fixture: %d" % err)
		return
	var base_fixture: Dictionary = test_json.data

	# -------------------------------------------------------------
	# Test 1: Care card distinction between resting reflex and sleeping
	# -------------------------------------------------------------
	print("--- 1. Care card: rest reflex vs sleep distinction ---")
	var rest_state: Dictionary = base_fixture.duplicate(true)
	rest_state["care"] = {
		"profile": {"name": "cozy-v1", "expense_scale": 0.25},
		"actors": [
			{"mochling_id": "mochi-1", "can_feed": false, "reason": "resting", "entity_id": null, "cue": "",
			 "rest": {"active": true, "ticks": 12, "minimum_ticks": 25, "source": "physiology"}},
			{"mochling_id": "mochi-2", "can_feed": false, "reason": "sleeping", "entity_id": null, "cue": "",
			 "rest": {"active": false, "ticks": 0, "minimum_ticks": 25, "source": "none"}}
		],
		"events": []
	}
	# Set actor 1 to daytime rest: is_resting=true, is_sleeping=false, rest_ticks=12
	rest_state["mochlings"][0]["state"]["is_resting"] = true
	rest_state["mochlings"][0]["state"]["is_sleeping"] = false
	rest_state["mochlings"][0]["state"]["rest_ticks"] = 12
	rest_state["mochlings"][0]["state"]["motor_mode"] = "idle"
	rest_state["mochlings"][0]["state"]["execution_source"] = "physiology"
	rest_state["mochlings"][0]["state"]["action"] = {"verb": "approach", "target_id": "cue1"}
	rest_state["mochlings"][0]["state"]["executed_action"] = {"verb": "wait", "target_id": null}
	rest_state["mochlings"][0]["state"]["action_status"] = "physiological_rest"

	# Set actor 2 to night sleep: is_resting=true, is_sleeping=true, rest_ticks=26
	rest_state["mochlings"][1]["state"]["is_resting"] = true
	rest_state["mochlings"][1]["state"]["is_sleeping"] = true
	rest_state["mochlings"][1]["state"]["rest_ticks"] = 26
	rest_state["mochlings"][1]["state"]["motor_mode"] = "resting"
	rest_state["mochlings"][1]["state"]["execution_source"] = "physiology"
	rest_state["mochlings"][1]["state"]["action"] = {"verb": "wait", "target_id": null}
	rest_state["mochlings"][1]["state"]["executed_action"] = {"verb": "wait", "target_id": null}
	rest_state["mochlings"][1]["state"]["action_status"] = "physiological_rest"

	main_node._on_world_state_updated(rest_state)
	await process_frame

	var motor_text_1: String = care_card.get_motor_text()
	print("  Actor 1 (daytime rest) motor text: ", motor_text_1)
	if motor_text_1.find("resting (body reflex)") == -1:
		_fail("Expected 'resting (body reflex)' in motor text, got: %s" % motor_text_1)
		return
	if motor_text_1.find("12 ticks, min 25") == -1:
		_fail("Expected tick count and min duration, got: %s" % motor_text_1)
		return
	if motor_text_1.begins_with("State: sleeping"):
		_fail("Daytime rest must NOT be labeled sleeping: %s" % motor_text_1)
		return

	var prof_text: String = care_card.get_profile_text()
	print("  Profile text: ", prof_text)
	if prof_text != "Care pace: relaxed":
		_fail("Expected 'Care pace: relaxed' for cozy-v1, got: %s" % prof_text)
		return

	# -------------------------------------------------------------
	# Test 2: Selected actor switching & night sleep display
	# -------------------------------------------------------------
	print("--- 2. Selected actor switching & night sleep ---")
	main_node._on_creature_selected("mochi-2")
	await process_frame

	var motor_text_2: String = care_card.get_motor_text()
	print("  Actor 2 (night sleep) motor text: ", motor_text_2)
	if motor_text_2.find("sleeping") == -1:
		_fail("Night rest with is_sleeping=true must show sleeping: %s" % motor_text_2)
		return
	if motor_text_2.find("resting (body reflex)") == -1:
		_fail("Night rest with is_resting=true must also show resting (body reflex): %s" % motor_text_2)
		return
	if motor_text_2.find("26 ticks, min 25") == -1:
		_fail("Expected 26 ticks progress, got: %s" % motor_text_2)
		return

	# -------------------------------------------------------------
	# Test 3: Stale field clearing on legacy/reset snapshot
	# -------------------------------------------------------------
	print("--- 3. Stale field clearing on legacy snapshot ---")
	var legacy_state: Dictionary = base_fixture.duplicate(true)
	# Legacy snapshot has no care, no is_resting, no rest_ticks, execution_source absent
	legacy_state.erase("care")
	legacy_state["mochlings"][0]["state"].erase("is_resting")
	legacy_state["mochlings"][0]["state"].erase("rest_ticks")
	legacy_state["mochlings"][0]["state"].erase("execution_source")
	legacy_state["mochlings"][0]["state"].erase("executed_action")
	legacy_state["mochlings"][0]["state"]["is_sleeping"] = false
	legacy_state["mochlings"][0]["state"]["motor_mode"] = "walking"

	main_node._on_creature_selected("mochi-1")
	main_node._on_world_state_updated(legacy_state)
	await process_frame

	var legacy_motor: String = care_card.get_motor_text()
	print("  Legacy motor text: ", legacy_motor)
	if legacy_motor != "State: walking":
		_fail("Expected clean 'State: walking' on legacy snapshot, got: %s" % legacy_motor)
		return
	if care_card.get_profile_text() != "":
		_fail("Expected profile hidden on legacy snapshot, got: %s" % care_card.get_profile_text())
		return

	# -------------------------------------------------------------
	# Test 4: F1 Debug Overlay & F3 Learning Plane separation of proposal vs execution
	# -------------------------------------------------------------
	print("--- 4. F1 and F3 proposal vs execution split ---")
	main_node._on_world_state_updated(rest_state)
	main_node._on_creature_selected("mochi-1")
	await process_frame

	# Check F1 Debug Overlay
	debug_overlay.visible = true
	debug_overlay.update_telemetry(main_node._build_projected_state(rest_state, "mochi-1"))
	var f1_working_text: String = debug_overlay.lbl_working_state.text
	print("  F1 working state text: \n", f1_working_text)
	if f1_working_text.find("Execution: WAIT (source: physiology)") == -1:
		_fail("Expected F1 to clearly show executed WAIT from physiology, got: %s" % f1_working_text)
		return

	if care_card.size.x > 281.0:
		_fail("Rest text expanded the care card beyond its sidebar width")
		return

	# Check unchanged neural probability tables in F1
	var f1_probs_text: String = debug_overlay.lbl_probs.text
	print("  F1 probs text: \n", f1_probs_text)
	if f1_probs_text.find("APPROACH") == -1 or f1_probs_text.find("Verb Probabilities") == -1:
		_fail("Neural verb probabilities missing or corrupted in F1: %s" % f1_probs_text)
		return

	# Check F3 Learning Plane
	var f3_history: Array = [
		{
			"tick": 42,
			"selected_verb": "approach",
			"target_id": "cue1",
			"execution_source": "physiology",
			"executed_action": {"verb": "wait", "target_id": null},
			"action_status": "physiological_rest",
			"memory_written": null,
			"raw_verb_probs": {"approach": 0.85, "wait": 0.15},
			"post_mask_verb_probs": {"approach": 0.85, "wait": 0.15},
			"retrieved_memories": []
		}
	]
	var f3_state: Dictionary = rest_state.duplicate(true)
	f3_state["mochlings"][0]["learning_plane"] = {"decision_history": f3_history}
	learning_plane.visible = true
	learning_plane.update_learning_plane(main_node._build_projected_state(f3_state, "mochi-1"))
	var f3_summary: String = learning_plane.decision_text(0)
	print("  F3 decision summary: ", f3_summary)
	if f3_summary.find("APPROACH cue1") == -1:
		_fail("F3 must preserve brain proposed verb APPROACH cue1: %s" % f3_summary)
		return
	if f3_summary.find("executed: WAIT (physiology)") == -1:
		_fail("F3 must show executed: WAIT (physiology): %s" % f3_summary)
		return
	if f3_summary.find("physiological rest") == -1:
		_fail("F3 must show humanized action_status 'physiological rest': %s" % f3_summary)
		return
	if f3_summary.find("wrote none") == -1:
		_fail("F3 must show 'wrote none' when memory_written is null: %s" % f3_summary)
		return

	# -------------------------------------------------------------
	# Test 4b: the F1 working-state line must name the neural `ticks_since_action`
	# counter for exactly what it counts -- the run length of consecutive decisions
	# attributed to WAIT (mochi/perception/working_state.py::update_working_state) --
	# and must name an active body gate beside it.
	# The projected state comes from the actor envelope, so the fixture edits land
	# on `mochlings[0]["state"]`, not on the legacy primary `mochling` view.
	# -------------------------------------------------------------
	print("--- 4b. F1 working-state counter label and body gate line ---")
	debug_overlay.visible = true

	var exhausted_state: Dictionary = rest_state.duplicate(true)
	var exhausted_actor: Dictionary = exhausted_state["mochlings"][0]["state"]
	exhausted_actor["is_exhausted"] = true
	exhausted_actor["exhausted_ticks"] = 172
	exhausted_actor["is_resting"] = false
	exhausted_actor["rest_ticks"] = 0
	exhausted_actor["working_state"]["ticks_since_action"] = 0
	exhausted_actor["working_state"]["contact_state"] = true
	exhausted_actor["working_state"]["last_action"] = "approach"
	exhausted_actor["working_state"]["last_outcome_status"] = "physiological_exhaustion"
	debug_overlay.update_telemetry(main_node._build_projected_state(exhausted_state, "mochi-1"))
	var exhausted_text: String = debug_overlay.lbl_working_state.text
	print("  F1 exhausted working state text: \n", exhausted_text)
	if exhausted_text.find("Age:") != -1:
		_fail("The neural ticks_since_action counter must not be labelled Age: %s" % exhausted_text)
		return
	if exhausted_text.find("Since action:") != -1:
		_fail("A general elapsed-time label still claims more than the counter measures: %s" % exhausted_text)
		return
	if exhausted_text.find("WAIT streak: 0 ticks") == -1:
		_fail("Expected the consecutive-WAIT run length labelled for what it counts, got: %s" % exhausted_text)
		return
	if exhausted_text.find("Body gate: exhausted (172 ticks)") == -1:
		_fail("Expected the exhausted body gate and its own tick counter, got: %s" % exhausted_text)
		return
	if exhausted_text.find("Execution: WAIT (source: physiology)") == -1:
		_fail("Exhausted frame must still show the executed WAIT and its source: %s" % exhausted_text)
		return

	# The counter is a run length, not an age: a creature that has waited four times
	# in a row must read "4", and an earlier failed EAT must not advance it.
	var waited_state: Dictionary = rest_state.duplicate(true)
	var waited_actor: Dictionary = waited_state["mochlings"][0]["state"]
	waited_actor["is_exhausted"] = false
	waited_actor["is_resting"] = false
	waited_actor["working_state"]["ticks_since_action"] = 4
	waited_actor["working_state"]["last_action"] = "wait"
	waited_actor["working_state"]["last_outcome_status"] = "success"
	debug_overlay.update_telemetry(main_node._build_projected_state(waited_state, "mochi-1"))
	var waited_text: String = debug_overlay.lbl_working_state.text
	if waited_text.find("WAIT streak: 4 ticks") == -1:
		_fail("Expected the run length to be shown verbatim, got: %s" % waited_text)
		return
	if waited_text.find("Body gate:") != -1:
		_fail("A waiting, ungated frame must not show a body gate line: %s" % waited_text)
		return

	var resting_state: Dictionary = rest_state.duplicate(true)
	var resting_actor: Dictionary = resting_state["mochlings"][0]["state"]
	resting_actor["is_exhausted"] = false
	resting_actor["exhausted_ticks"] = 0
	resting_actor["is_resting"] = true
	resting_actor["rest_ticks"] = 7
	resting_actor["working_state"]["ticks_since_action"] = 0
	debug_overlay.update_telemetry(main_node._build_projected_state(resting_state, "mochi-1"))
	var resting_text: String = debug_overlay.lbl_working_state.text
	if resting_text.find("Body gate: resting (7 ticks)") == -1:
		_fail("Expected the resting body gate and its own tick counter, got: %s" % resting_text)
		return
	if resting_text.find("Body gate: exhausted") != -1:
		_fail("A resting frame must not claim exhaustion: %s" % resting_text)
		return

	var ungated_state: Dictionary = rest_state.duplicate(true)
	var ungated_actor: Dictionary = ungated_state["mochlings"][0]["state"]
	ungated_actor["is_exhausted"] = false
	ungated_actor["exhausted_ticks"] = 0
	ungated_actor["is_resting"] = false
	ungated_actor["rest_ticks"] = 0
	debug_overlay.update_telemetry(main_node._build_projected_state(ungated_state, "mochi-1"))
	var ungated_text: String = debug_overlay.lbl_working_state.text
	if ungated_text.find("Body gate:") != -1:
		_fail("An ungated frame must not show a body gate line: %s" % ungated_text)
		return
	print("  [PASS] 4b. counter labelled as a WAIT run length, body gate named only while gated.")

	# -------------------------------------------------------------
	# Test 5: Creature rendering - no fake gaze or recoil from clamped proposal
	# -------------------------------------------------------------
	print("--- 5. Creature rendering: authoritative execution & no fake gaze/recoil ---")
	var rig = terrarium_view.mochling_node
	# Rig updated with physiology rest state
	rig.update_from_state({
		"action": {"verb": "approach", "target_id": "entity_apple"},
		"execution_source": "physiology",
		"executed_action": {"verb": "wait", "target_id": null},
		"action_status": "physiological_rest",
		"is_resting": true,
		"is_sleeping": false,
		"body": {"fatigue": 0.92, "energy": 0.20, "hunger": 0.80}
	}, false)

	if rig.attended_target_id != "":
		_fail("attended_target_id must be cleared during physiological rest to prevent false gaze arcs! Got: %s" % rig.attended_target_id)
		return
	if rig._recoil_timer > 0.0:
		_fail("physiological_rest must not trigger rejection recoil animation!")
		return
	if rig.eat_animation_active:
		_fail("physiological_rest must not trigger eat animation!")
		return

	# Update rig with night sleep: is_sleeping=true -> eyes closed cue
	rig.update_from_state({
		"action": {"verb": "wait", "target_id": null},
		"execution_source": "physiology",
		"executed_action": {"verb": "wait", "target_id": null},
		"action_status": "physiological_rest",
		"is_resting": true,
		"is_sleeping": true,
		"body": {"fatigue": 0.92, "energy": 0.20, "hunger": 0.80}
	}, false)
	if not rig.is_sleeping:
		_fail("is_sleeping flag should be true on night sleep")
		return

	# -------------------------------------------------------------
	# A full legacy snapshot has no rest fields; clear old flags rather than
	# retaining sleep/rest from a previously selected or loaded timeline.
	rig.update_from_state({"action":{"verb":"look", "target_id":"cue1"},
		"body":{"fatigue":0.1,"energy":0.8,"hunger":0.2}}, false)
	if rig.is_resting or rig.is_sleeping or rig.rest_ticks != 0:
		_fail("Legacy snapshot retained stale sleep/rest flags")
		return

	# Test 6: Dynamic layout reflow with rich family data
	# -------------------------------------------------------------
	print("--- 6. Dynamic layout reflow with rich family card ---")
	debug_overlay.visible = false
	learning_plane.visible = false
	main_node._sync_mode_buttons()

	var rich_state: Dictionary = rest_state.duplicate(true)
	rich_state["family"] = {
		"pairs": [
			{"parent_ids": ["mochi-1", "mochi-2"], "ready": false, "reasons": ["fatigued"]}
		],
		"cap": 3,
		"events": [
			{"id": "ev-1", "kind": "pairing", "sim_time": 2.0, "parent_ids": ["mochi-1", "mochi-2"], "child_id": null},
			{"id": "ev-2", "kind": "birth", "sim_time": 10.0, "parent_ids": ["mochi-1", "mochi-2"], "child_id": "mochi-3"}
		]
	}
	var child_mochling: Dictionary = {
		"id": "mochi-3",
		"name": "Mochling 3",
		"state": {
			"body": {"energy": 0.8, "hunger": 0.2, "fatigue": 0.1, "curiosity": 0.9},
			"appearance": {"body_scale": 0.65},
			"motor_mode": "idle"
		},
		"lineage": {
			"parent_ids": ["mochi-1", "mochi-2"],
			"generation": 1,
			"age_seconds": 15.0,
			"stage": "juvenile",
			"traits": {"coat": "cream_peach", "metabolic_rate": 0.95, "fatigue_recovery": 1.05},
			"inheritance": {
				"coat_base": {"alleles": [
					{"value": "#A5D8F3", "origin_parent_id": "mochi-1", "origin_allele_index": 0},
					{"value": "#9CDCB4", "origin_parent_id": "mochi-2", "origin_allele_index": 1}
				]}
			}
		}
	}
	rich_state["mochlings"].append(child_mochling)
	main_node._on_creature_selected("mochi-3")
	main_node._on_world_state_updated(rich_state)

	# Run several frames to let container layout settle and _process reposition
	for i in range(10):
		await process_frame

	print("  CareCard pos: %s, size: %s, bottom: %f" % [care_card.position, care_card.size, care_card.position.y + care_card.size.y])
	print("  FamilyUI pos: %s, size: %s, bottom: %f" % [family_ui.position, family_ui.size, family_ui.position.y + family_ui.size.y])
	print("  HandFeed pos: %s, size: %s, bottom: %f" % [hand_feed.position, hand_feed.size, hand_feed.position.y + hand_feed.size.y])

	var care_card_bottom = care_card.position.y + care_card.size.y
	if family_ui.position.y < care_card_bottom + 8.0:
		_fail("FamilyUI overlaps CareCard! FamilyUI pos.y=%f, CareCard bottom=%f" % [family_ui.position.y, care_card_bottom])
		return

	var family_ui_bottom = family_ui.position.y + family_ui.size.y
	if hand_feed.visible:
		if hand_feed.position.y < family_ui_bottom + 8.0:
			_fail("HandFeed overlaps FamilyUI! HandFeed pos.y=%f, FamilyUI bottom=%f" % [hand_feed.position.y, family_ui_bottom])
			return
		if hand_feed.position.y + hand_feed.size.y > 720:
			_fail("HandFeed exceeds 720 vertical limit! Bottom is %f" % (hand_feed.position.y + hand_feed.size.y))
			return

	print("====================================================================")
	print(" [ALL PASS] REST & EXECUTION SEPARATION VALIDATOR")
	print("====================================================================")
	quit(0)
