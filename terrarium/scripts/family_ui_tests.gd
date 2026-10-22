extends SceneTree

# Headless validator for the FamilyUI and Lineage integration.
# Run with: godot --headless --path terrarium -s res://scripts/family_ui_tests.gd

func _fail(msg: String) -> void:
	print("[FAIL] ", msg)
	quit(1)

func _init() -> void:
	print("====================================================================")
	print(" FAMILY UI & LINEAGE VALIDATOR")
	print("====================================================================")

	var main_scene = load("res://scenes/main.tscn")
	if not main_scene:
		_fail("Could not load res://scenes/main.tscn")
		return

	var main_node = main_scene.instantiate()
	root.add_child(main_node)
	await process_frame

	var fam_ui = main_node.get_node_or_null("FamilyUI")
	if not fam_ui:
		_fail("FamilyUI node not found on main node")
		return

	# 1. Check viewport bounds and position (logical 1280x720, not headless root 64)
	var vp_rect: Rect2 = fam_ui.get_viewport_rect()
	print("  Logical viewport rect: ", vp_rect)
	if vp_rect.size.x < 1200 or vp_rect.size.y < 700:
		_fail("Viewport rect not 1280x720 logical size: %s" % str(vp_rect))
		return
	if fam_ui.position.x < 15 or fam_ui.position.x > 20:
		_fail("Expected FamilyUI position.x near 16, got %f" % fam_ui.position.x)
		return
	if fam_ui.position.y < 205 or fam_ui.position.y > 215:
		_fail("Expected FamilyUI position.y near 210, got %f" % fam_ui.position.y)
		return
	if fam_ui.size.x < 270 or fam_ui.size.x > 300:
		_fail("Expected FamilyUI width ~280, got %f" % fam_ui.size.x)
		return

	# Load synthetic population_state.json fixture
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

	var fixture_data: Dictionary = test_json.data

	# 2. Test initial two founders unmet reasons from family.pairs
	var state_unmet: Dictionary = fixture_data.duplicate(true)
	state_unmet["family"] = {
		"pairs": [
			{
				"parent_ids": ["mochi-1", "mochi-2"],
				"ready": false,
				"reasons": ["energy low", "not in nest"]
			}
		],
		"pending_birth": null,
		"events": [],
		"cap": 3,
		"count": 2
	}
	# Add lineage to mochi-1
	if state_unmet.has("mochlings") and state_unmet["mochlings"].size() > 0:
		state_unmet["mochlings"][0]["lineage"] = {
			"parent_ids": [],
			"generation": 0,
			"age_seconds": 12.5,
			"stage": "adult",
			"traits": {
				"coat": "cream_peach",
				"metabolic_rate": 1.0,
				"fatigue_recovery": 1.0
			},
			"inheritance": {}
		}

	main_node._on_world_state_updated(state_unmet)
	await process_frame

	var status_text = fam_ui.get_pair_status_text()
	if not ("energy low" in status_text and "not in nest" in status_text):
		_fail("Expected unmet reasons in pair status text, got: %s" % status_text)
		return
	if not fam_ui.is_pair_button_disabled():
		_fail("Pair button should be disabled when ready=false")
		return
	var stage_text = fam_ui.get_stage_age_text()
	if not ("adult" in stage_text and "12.5s" in stage_text):
		_fail("Expected stage adult and age 12.5s, got: %s" % stage_text)
		return
	var parent_text = fam_ui.get_parents_text()
	if not ("none (founder)" in parent_text):
		_fail("Expected founder parents text, got: %s" % parent_text)
		return

	# 3. Test ready button emits exact typed command
	var state_ready: Dictionary = state_unmet.duplicate(true)
	state_ready["family"]["pairs"][0]["ready"] = true
	state_ready["family"]["pairs"][0]["reasons"] = []
	main_node._on_world_state_updated(state_ready)
	await process_frame

	if fam_ui.is_pair_button_disabled():
		_fail("Pair button should be enabled when ready=true")
		return

	var captured_signal_parents: Array = []
	fam_ui.pair_mochlings_requested.connect(func(pa: String, pb: String):
		captured_signal_parents.append([pa, pb])
	)

	# Click pair button
	var btn = fam_ui.get_node("VBox/BtnPair") as Button
	btn.pressed.emit()
	btn.pressed.emit() # duplicate before a new authoritative snapshot must be ignored
	await process_frame

	if captured_signal_parents.size() != 1:
		_fail("Expected exactly 1 pair_mochlings_requested signal, got %d" % captured_signal_parents.size())
		return
	var sig_parents = captured_signal_parents[0]
	if sig_parents[0] != "mochi-1" or sig_parents[1] != "mochi-2":
		_fail("Signal parents mismatch: %s" % str(sig_parents))
		return

	# Test command construction and routing through main
	var cmd: Dictionary = {
		"command": "pair_mochlings",
		"parent_a": sig_parents[0],
		"parent_b": sig_parents[1]
	}
	main_node._send_command(cmd)

	if cmd.get("command") != "pair_mochlings":
		_fail("Command must be 'pair_mochlings', got: %s" % str(cmd.get("command")))
		return
	if cmd.get("parent_a") != "mochi-1" or cmd.get("parent_b") != "mochi-2":
		_fail("Parents must be mochi-1 and mochi-2, got: %s, %s" % [str(cmd.get("parent_a")), str(cmd.get("parent_b"))])
		return
	if not cmd.has("player_seq"):
		_fail("Command must have player_seq added by main")
		return
	if cmd.has("mochling_id"):
		_fail("Command must NOT have mochling_id")
		return
	if cmd.has("traits") or cmd.has("body") or cmd.has("memory") or cmd.has("seed"):
		_fail("Command must NOT supply client traits/body/memory/seed")
		return

	# Verify no fake birth event fabricated on click
	if not fam_ui.get_events_text().is_empty():
		_fail("Events text should remain empty on click; no client fabrication allowed: %s" % fam_ui.get_events_text())
		return

	# 4. Test pending birth disables pair button and shows countdown
	var state_pending: Dictionary = state_ready.duplicate(true)
	state_pending["family"]["pending_birth"] = {
		"id": "birth-1",
		"parent_ids": ["mochi-1", "mochi-2"],
		"seconds_remaining": 7.5
	}
	main_node._on_world_state_updated(state_pending)
	await process_frame

	if not fam_ui.is_pair_button_disabled():
		_fail("Pair button should be disabled when birth is pending")
		return
	var pending_text = fam_ui.get_pending_text()
	if not ("7.5s" in pending_text):
		_fail("Pending birth text should show countdown seconds, got: %s" % pending_text)
		return

	# 5. Test population at cap (count >= cap) disables pairing
	var state_cap: Dictionary = state_pending.duplicate(true)
	state_cap["family"]["pending_birth"] = null
	state_cap["family"]["count"] = 3
	state_cap["family"]["cap"] = 3
	# Add child Mochling to mochlings array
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
                    {"value": "#9CDCB4", "origin_parent_id": "mochi-2", "origin_allele_index": 1}]},
                "metabolic_rate": {"alleles": [
                    {"value": 0.9, "origin_parent_id": "mochi-1", "origin_allele_index": 0},
                    {"value": 1.0, "origin_parent_id": "mochi-2", "origin_allele_index": 1}]}
            }
		}
	}
	state_cap["mochlings"].append(child_mochling)
	# Add server birth event
	state_cap["family"]["events"] = [
		{
			"id": "ev-1",
			"kind": "pairing",
			"sim_time": 2.0,
			"parent_ids": ["mochi-1", "mochi-2"],
			"child_id": null
		},
		{
			"id": "ev-2",
			"kind": "birth",
			"sim_time": 10.0,
			"parent_ids": ["mochi-1", "mochi-2"],
			"child_id": "mochi-3"
		}
	]
	main_node._on_world_state_updated(state_cap)
	await process_frame

	if not fam_ui.is_pair_button_disabled():
		_fail("Pair button should be disabled when population is at cap")
		return
	var cap_status = fam_ui.get_pair_status_text()
	if not ("cap (3/3)" in cap_status):
		_fail("Expected cap text in pair status, got: %s" % cap_status)
		return

	# Server event rendering
	var ev_text = fam_ui.get_events_text()
	if not ("Birth: mochi-3" in ev_text and "Paired: mochi-1 & mochi-2" in ev_text):
		_fail("Expected server events rendered, got: %s" % ev_text)
		return

	# 6. Test lineage switching: mochi-1 -> mochi-2 -> mochi-3
	# Inspect mochi-2 (no lineage defined in this fixture, should clear)
	main_node._on_creature_selected("mochi-2")
	await process_frame
	if fam_ui.get_parents_text() != "Parents: --":
		_fail("Expected lineage cleared for mochi-2 without lineage, got: %s" % fam_ui.get_parents_text())
		return

	# Inspect mochi-3 (juvenile child)
	main_node._on_creature_selected("mochi-3")
	await process_frame
	if not ("juvenile" in fam_ui.get_stage_age_text() and "G1" in fam_ui.get_stage_age_text() and "15.0s" in fam_ui.get_stage_age_text()):
		_fail("Expected juvenile G1 15.0s for child, got: %s" % fam_ui.get_stage_age_text())
		return
	if not ("mochi-1, mochi-2" in fam_ui.get_parents_text()):
		_fail("Expected child parents mochi-1, mochi-2, got: %s" % fam_ui.get_parents_text())
		return
	if not ("0.950x" in fam_ui.get_traits_text() and "1.050x" in fam_ui.get_traits_text()):
		_fail("Expected numeric metabolic/recovery traits, got: %s" % fam_ui.get_traits_text())
		return
	if not ("mochi-1[0]" in fam_ui.get_provenance_text() and "mochi-2[1]" in fam_ui.get_provenance_text()):
		_fail("Expected provenance text, got: %s" % fam_ui.get_provenance_text())
		return

	await process_frame
	if fam_ui.size.x > 300 or fam_ui.get_global_rect().end.x > 320:
		_fail("Actual allele provenance must fit a compact wrapped panel")
		return

	# Switch back to mochi-1: no stale child data!
	main_node._on_creature_selected("mochi-1")
	await process_frame
	if not ("founder" in fam_ui.get_parents_text()):
		_fail("Expected mochi-1 founder lineage, got: %s" % fam_ui.get_parents_text())
		return
	if fam_ui.get_provenance_text() != "":
		_fail("Expected empty provenance for mochi-1, got: %s" % fam_ui.get_provenance_text())
		return

	# 7. Test legacy/empty/null snapshot clears/hides gracefully
	var legacy_state = fixture_data.duplicate(true)
	legacy_state.erase("mochlings")
	legacy_state.erase("family")
	main_node._on_world_state_updated(legacy_state)
	await process_frame

	if fam_ui.get_parents_text() != "Parents: --":
		_fail("Expected parents cleared on legacy snapshot, got: %s" % fam_ui.get_parents_text())
		return
	if fam_ui.get_pair_status_text() != "":
		_fail("Expected pair status cleared on legacy snapshot, got: %s" % fam_ui.get_pair_status_text())
		return

	# 8. Test inspector hiding (F1 / F2 / F3)
	main_node._on_world_state_updated(state_cap)
	await process_frame
	if not fam_ui.visible:
		_fail("FamilyUI should be visible in normal mode")
		return

	# Toggle Science (F1)
	main_node._on_toggle_debug()
	await process_frame
	if fam_ui.visible:
		_fail("FamilyUI should be hidden when Science (F1) is open")
		return
	main_node._on_toggle_debug()
	await process_frame
	if not fam_ui.visible:
		_fail("FamilyUI should be visible when Science (F1) is closed")
		return

	# Toggle Memory (F2)
	main_node._on_toggle_memory()
	await process_frame
	if fam_ui.visible:
		_fail("FamilyUI should be hidden when Memory (F2) is open")
		return
	main_node._on_toggle_memory()
	await process_frame
	if not fam_ui.visible:
		_fail("FamilyUI should be visible when Memory (F2) is closed")
		return

	# Toggle Learning (F3)
	main_node._on_toggle_learning()
	await process_frame
	if fam_ui.visible:
		_fail("FamilyUI should be hidden when Learning (F3) is open")
		return
	main_node._on_toggle_learning()
	await process_frame
	if not fam_ui.visible:
		_fail("FamilyUI should be visible when Learning (F3) is closed")
		return

	# 9. Test error ack handling
	main_node._on_player_ack_received({
		"command": "pair_mochlings",
		"player_seq": 10,
		"status": "error",
		"message": "Parents not in nest"
	})
	await process_frame
	var ack_err = fam_ui.get_ack_error_text()
	if not ("Parents not in nest" in ack_err):
		_fail("Expected ack error displayed, got: %s" % ack_err)
		return

	# Selection switch clears ack error
	main_node._on_creature_selected("mochi-2")
	await process_frame
	if fam_ui.get_ack_error_text() != "":
		_fail("Selection switch should clear ack error, got: %s" % fam_ui.get_ack_error_text())
		return

	print("[ALL PASS] FAMILY UI VALIDATOR")
	quit(0)
