extends SceneTree

# Deterministic validator for multi-Mochling population rendering, selection wiring,
# and actor-bound inspection.
# Run with: godot --headless --path terrarium -s res://scripts/population_selector_validator.gd

var _fail_count: int = 0


func _init() -> void:
	call_deferred("_run_all_tests")


func _record_failure(msg: String) -> void:
	_fail_count += 1
	printerr("[FAIL] ", msg)


func _assert(condition: bool, message: String) -> void:
	if not condition:
		_record_failure(message)
	else:
		print("  [PASS] ", message)


func _load_fixture() -> Dictionary:
	var path := "res://fixtures/population_state.json"
	if not FileAccess.file_exists(path):
		_record_failure("Fixture file missing: " + path)
		return {}
	var text := FileAccess.get_file_as_string(path)
	var parsed = JSON.parse_string(text)
	if not (parsed is Dictionary):
		_record_failure("Failed to parse fixture JSON")
		return {}
	return parsed


func _run_all_tests() -> void:
	print("====================================================================")
	print(" POPULATION SELECTOR & MULTI-MOCHLING VALIDATOR (HEADLESS) ")
	print("====================================================================")

	var main_scene = load("res://scenes/main.tscn")
	var main = main_scene.instantiate()
	root.add_child(main)
	await process_frame

	var terr = main.get_node("TerrariumView")
	var ui = main.get_node("UIController")
	var selector = ui.get_node_or_null("TopBar/HBox/CreatureSelector")
	var dbg = main.get_node("DebugOverlay")
	var mem = main.get_node("MemoryViewer")
	var lp = main.get_node("LearningPlanePanel")

	_assert(selector != null, "CreatureSelector dynamically wired into TopBar/HBox")

	# Test 1: Load synthetic 2-actor fixture
	print("[RUN] (1) Load synthetic 2-actor fixture...")
	var fixture = _load_fixture()
	_assert(fixture.has("mochlings") and fixture["mochlings"].size() == 2, "Fixture has 2 mochling envelopes")
	var initial_state = fixture.duplicate(true)
	for actor in initial_state["mochlings"]:
		actor["debug_telemetry"] = null
	main._on_world_state_updated(initial_state)

	# Make debug overlay visible before pushing state so it formats labels
	mem.visible = true
	mem.is_visible_viewer = true
	lp.visible = true
	lp.is_visible_plane = true
	dbg.visible = true
	dbg.is_visible_overlay = true
	main._sync_mode_buttons()

	# Ensure source snapshot is not mutated
	var fixture_str_before := JSON.stringify(fixture)
	main._on_world_state_updated(fixture)
	var fixture_str_after := JSON.stringify(fixture)
	_assert(fixture_str_before == fixture_str_after, "World state snapshot dictionary was NOT mutated")

	# Two distinct MochlingView nodes exist in terrarium
	var views_dict = terr._mochling_views_by_id
	_assert(views_dict.size() == 2, "Two MochlingView instances created in TerrariumView")
	_assert(views_dict.has("mochi-1") and views_dict.has("mochi-2"), "Both mochi-1 and mochi-2 IDs tracked")

	var v1: Node2D = views_dict["mochi-1"]
	var v2: Node2D = views_dict["mochi-2"]
	_assert(v1 != v2, "Rigs are distinct node instances")
	_assert(v1 == terr.mochling_node, "Primary rig reuses existing scene MochlingView node")
	_assert(v1.target_sim_pos != v2.target_sim_pos, "Two rigs have distinct positions")
	_assert(v1.base_color != v2.base_color, "Two rigs have distinct base colors parsed correctly")
	ui.set_science_mode(true)
	await process_frame
	await process_frame
	var toolbar_rect: Rect2 = ui.get_node("TopBar/HBox").get_global_rect()
	_assert(toolbar_rect.position.x >= 0 and toolbar_rect.end.x <= ui.get_viewport_rect().size.x, "Science status and actor selector fit toolbar width: %s / viewport %s" % [toolbar_rect, ui.get_viewport_rect().size])

	# Selection defaults to first actor (mochi-1)
	_assert(selector.get_selected_id() == "mochi-1", "Selection defaulted to first actor (mochi-1)")
	_assert(terr.get_selected_mochling_id() == "mochi-1", "TerrariumView selected ID is mochi-1")

	# Camera follows selected rig
	_assert(dbg.get_node("Scroll/VBox/HeaderLabel").text.contains("Mochling 1 [mochi-1]"), "Debug telemetry projected Mochling 1 identity")

	# Test 2: Select second actor mochi-2
	print("[RUN] (2) Select second actor mochi-2 & verify isolation + immediate refresh...")
	selector.select_creature("mochi-2")
	_assert(selector.get_selected_id() == "mochi-2", "Selection updated to mochi-2")
	_assert(terr.get_selected_mochling_id() == "mochi-2", "TerrariumView updated selected ID to mochi-2")
	_assert(dbg.get_node("Scroll/VBox/HeaderLabel").text.contains("Mochling 2 [mochi-2]"), "Debug telemetry immediately refreshed with Mochling 2 identity")
	_assert(not dbg.get_node("Scroll/VBox/HeaderLabel").text.contains("Mochling 1 [mochi-1]"), "Debug telemetry has no Mochling 1 data leak")

	_assert(mem.lbl_header.text.contains("Mochling 2 [mochi-2]"), "Memory header identifies selected actor")
	_assert(lp._lbl_header.text.contains("Mochling 2 [mochi-2]"), "Learning header identifies selected actor")
	_assert(main._build_projected_state(fixture, "mochi-2")["debug_telemetry"] == fixture["mochlings"][1]["debug_telemetry"], "Projection preserves actual model telemetry values")

	# Synthetic peer attention must resolve a separate actor rig, not world objects.
	v2.attended_target_id = "mochi-1"
	_assert(terr.target_sim_position("mochi-1") == v1.target_sim_pos, "Peer gaze resolves current actor geometry")
	v2._update_gaze_steering(0.1)
	_assert(v2.gaze_source == "neural_target", "Peer target steers normal gaze")
	terr.is_science_mode = true
	terr.queue_redraw()
	await process_frame
	await process_frame
	_assert(terr.science_gaze_arc_drawn, "Selected peer target draws a science gaze arc")
	_assert(terr.target_sim_position("missing-peer") == null, "Removed target has no stale gaze geometry")

	# Test 3: Command routing includes mochling_id
	print("[RUN] (3) Command routing with actor-bound mochling_id...")
	# Verify main._send_command tags commands with selected mochling_id
	var cmd1 := {"command": "say", "text": "hello two"}
	main._send_command(cmd1)
	_assert(cmd1.get("mochling_id") == "mochi-2", "Say command tagged with selected mochling_id 'mochi-2'")

	var cmd_touch := {"command": "touch"}
	main._send_command(cmd_touch)
	_assert(cmd_touch.get("mochling_id") == "mochi-2", "Touch command tagged with selected mochling_id 'mochi-2'")

	# Hit test v1 (mochi-1) and v2 (mochi-2) at their positions
	var hit_1 = terr._get_actor_under_cursor(v1.target_sim_pos, 1.0)
	_assert(hit_1.get("id") == "mochi-1", "Cursor hit test at v1 targets mochi-1")
	var hit_2 = terr._get_actor_under_cursor(v2.target_sim_pos, 1.0)
	_assert(hit_2.get("id") == "mochi-2", "Cursor hit test at v2 targets mochi-2")

	# Test 4: Dynamic 3rd actor added
	print("[RUN] (4) Dynamic 3-actor state...")
	var three_state = fixture.duplicate(true)
	var env3 = fixture["mochlings"][1].duplicate(true)
	env3["id"] = "mochi-3"
	env3["name"] = "Mochling 3"
	env3["state"]["position"] = {"x": 1.0, "y": 1.0}
	env3["state"]["appearance"]["base_color"] = "#2A9D8F"
	three_state["mochlings"].append(env3)

	main._on_world_state_updated(three_state)
	_assert(terr._mochling_views_by_id.size() == 3, "Three rigs rendered concurrently")
	_assert(terr._mochling_views_by_id.has("mochi-3"), "Mochi-3 tracked")

	# Test 5: Actor removal and cleanup
	print("[RUN] (5) Removed actor cleanup...")
	var two_again = fixture.duplicate(true)
	main._on_world_state_updated(two_again)
	_assert(terr._mochling_views_by_id.size() == 2, "Removed mochi-3 rig cleaned up")
	_assert(not terr._mochling_views_by_id.has("mochi-3"), "Mochi-3 removed from tracking")

	# Test 6: Empty array clears all actor inspector data and hides rigs (no primary-data leak!)
	print("[RUN] (6) Empty mochlings array...")
	var empty_state = fixture.duplicate(true)
	empty_state["mochlings"] = []
	main._on_world_state_updated(empty_state)
	_assert(selector.get_selected_id() == "", "Empty array cleared selector selection")
	_assert(terr._mochling_views_by_id.is_empty(), "Empty array cleared all rigs from tracking")
	_assert(terr.mochling_node.visible == false, "Primary scene rig hidden on empty array")

	_assert(dbg.lbl_model.text == "" and dbg.lbl_probs.text == "", "Empty array clears previous actor science readings")
	_assert(mem.engram_count() == 0 and lp._decision_count == 0, "Empty array clears memory and learning views")

	# Test 7: Legacy 1.4 state renders existing single rig
	print("[RUN] (7) Legacy 1.4 compatibility (no mochlings field)...")
	var legacy_state = fixture.duplicate(true)
	legacy_state.erase("mochlings")
	main._on_world_state_updated(legacy_state)
	_assert(terr.mochling_node.visible == true, "Legacy 1.4 renders primary scene rig")
	_assert(terr._mochling_views_by_id.is_empty(), "Legacy 1.4 maintains clean single-rig state")
	_assert(selector.get_creature_count() == 0, "Legacy transition clears obsolete population selector")

	print("====================================================================")
	if _fail_count == 0:
		print(" [ALL PASS] All population selector and multi-Mochling tests passed!")
		quit(0)
	else:
		printerr(" [FAIL] Failed tests count: ", _fail_count)
		quit(1)
