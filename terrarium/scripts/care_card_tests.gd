extends SceneTree

# Headless validator for the compact CareCard (read-only care card).
# Run with: godot --headless --path terrarium -s res://scripts/care_card_tests.gd

func _init() -> void:
	print("====================================================================")
	print(" CARE CARD VALIDATOR")
	print("====================================================================")

	var main_scene = load("res://scenes/main.tscn")
	if not main_scene:
		_fail("Could not load res://scenes/main.tscn")
		return

	var main_node = main_scene.instantiate()
	if "_botanical_ui_enabled" in main_node:
		main_node._botanical_ui_enabled = false
	root.add_child(main_node)
	await process_frame

	var card = main_node.get_node_or_null("CareCard")
	if not card:
		_fail("CareCard node not found on main node")
		return

	# Check viewport bounds & position
	# logical viewport size
	var vp_rect: Rect2 = card.get_viewport_rect()
	print("  Logical viewport rect: ", vp_rect)
	if card.position.x < 15 or card.position.x > 20:
		_fail("Expected CareCard position.x near 16, got %f" % card.position.x)
		return
	if card.position.y < 35 or card.position.y > 45:
		_fail("Expected CareCard position.y near 40, got %f" % card.position.y)
		return
	if card.size.x < 270 or card.size.x > 300:
		_fail("Expected CareCard width ~280, got %f" % card.size.x)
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
	# Synthetic test fixture differentiation for actor2
	if fixture_data.has("mochlings") and fixture_data["mochlings"].size() > 1:
		fixture_data["mochlings"][1]["state"]["body"]["energy"] = 0.81
		fixture_data["mochlings"][1]["state"]["body"]["hunger"] = 0.32
		fixture_data["mochlings"][1]["state"]["body"]["fatigue"] = 0.05
		fixture_data["mochlings"][1]["state"]["memory_bank_count"] = 3
		fixture_data["mochlings"][1]["state"]["motor_mode"] = "resting"
		fixture_data["mochlings"][1]["state"]["is_sleeping"] = true

	# 1. Feed fixture -> mochling 1 selected by default
	main_node._on_world_state_updated(fixture_data)
	await process_frame

	print("  Actor label: ", card.get_actor_text())
	print("  Energy: ", card.get_energy_text())
	print("  Hunger: ", card.get_hunger_text())
	print("  Fatigue: ", card.get_fatigue_text())
	print("  Motor: ", card.get_motor_text())
	print("  Memories: ", card.get_memories_text())

	if card.get_actor_text().find("Mochling 1") == -1 and card.get_actor_text().find("mochi-1") == -1:
		_fail("Expected Mochling 1 / mochi-1 in actor text, got: %s" % card.get_actor_text())
		return

	var a1_energy = card.get_energy_text()
	var a1_hunger = card.get_hunger_text()
	var a1_fatigue = card.get_fatigue_text()
	var a1_mem = card.get_memories_text()

	# 2. Switch selection to mochling 2 -> actor1->actor2 immediate different body/count
	main_node._on_creature_selected("mochi-2")
	await process_frame

	print("  After switch to mochi-2:")
	print("  Actor label: ", card.get_actor_text())
	print("  Energy: ", card.get_energy_text())
	print("  Hunger: ", card.get_hunger_text())
	print("  Fatigue: ", card.get_fatigue_text())
	print("  Motor: ", card.get_motor_text())
	print("  Memories: ", card.get_memories_text())

	if card.get_actor_text().find("mochi-2") == -1:
		_fail("Expected mochi-2 in actor text, got: %s" % card.get_actor_text())
		return

	var a2_energy = card.get_energy_text()
	var a2_hunger = card.get_hunger_text()
	var a2_fatigue = card.get_fatigue_text()
	var a2_mem = card.get_memories_text()

	# In population_state.json, mochling 1 vs mochling 2 have different body states
	if a1_energy == a2_energy and a1_hunger == a2_hunger and a1_fatigue == a2_fatigue and a1_mem == a2_mem:
		_fail("Expected different body/memory count between actor 1 and actor 2")
		return

	# 3. Test empty clearing
	var empty_state: Dictionary = fixture_data.duplicate(true)
	empty_state["mochlings"] = []
	main_node._on_world_state_updated(empty_state)
	await process_frame

	print("  After empty mochlings array:")
	print("  Actor label: ", card.get_actor_text())
	if card.get_actor_text().find("No creature") == -1 and not card.get_actor_text().is_empty():
		_fail("Expected cleared actor text on empty population, got: %s" % card.get_actor_text())
		return
	if card.get_energy_text() != "--":
		_fail("Expected '--' energy on empty population, got: %s" % card.get_energy_text())
		return

	card.update_care_card({"mochling": null})
	if card.get_energy_text() != "--":
		_fail("Null creature state must clear the card")
		return
	card.update_care_card({"mochling": {"body": null}})
	if card.get_energy_text() != "--":
		_fail("Null body must clear body readings")
		return

	# 4. Ecology testing: null / absent ecology -> row hidden
	var eco_state: Dictionary = fixture_data.duplicate(true)
	eco_state.erase("ecology")
	main_node._on_world_state_updated(eco_state)
	await process_frame
	if card.get_node("VBox/LblEcology").visible:
		_fail("Expected ecology row hidden when ecology absent")
		return

	# Ecology with countdown
	eco_state["ecology"] = {
		"regrowing": [
			{"cue": "red circle", "seconds_remaining": 14.2, "position": {"x": 10.0, "y": 6.0}}
		]
	}
	main_node._on_world_state_updated(eco_state)
	await process_frame
	if not card.get_node("VBox/LblEcology").visible:
		_fail("Expected ecology row visible when ecology present")
		return
	var eco_txt = card.get_ecology_text()
	print("  Ecology countdown text: ", eco_txt)
	if eco_txt.find("in 14.2s") == -1 or eco_txt.find("red circle") == -1:
		_fail("Ecology countdown mismatch: %s" % eco_txt)
		return

	# Ecology with waiting for space at 0
	eco_state["ecology"] = {
		"regrowing": [
			{"cue": "red circle", "seconds_remaining": 0.0, "position": {"x": 10.0, "y": 6.0}}
		]
	}
	main_node._on_world_state_updated(eco_state)
	await process_frame
	var eco_wait_txt = card.get_ecology_text()
	print("  Ecology waiting text: ", eco_wait_txt)
	if eco_wait_txt.find("waiting for space") == -1:
		_fail("Expected 'waiting for space' at 0s, got: %s" % eco_wait_txt)
		return
	if eco_wait_txt.find("spawned") != -1:
		_fail("Must not say spawned when waiting for space: %s" % eco_wait_txt)
		return

	# 5. Inspector hide / show
	# Normal view: card visible
	main_node._sync_mode_buttons()
	if not card.visible:
		_fail("Expected card visible in normal view")
		return

	# Toggle Science (F1)
	main_node._on_toggle_debug()
	await process_frame
	if card.visible:
		_fail("Expected card hidden when Science (F1) inspector is open")
		return

	# Untoggle Science
	main_node._on_toggle_debug()
	await process_frame
	if not card.visible:
		_fail("Expected card visible when Science inspector closed")
		return

	# Toggle Memories (F2)
	main_node._on_toggle_memory()
	await process_frame
	if card.visible:
		_fail("Expected card hidden when Memories (F2) inspector is open")
		return
	main_node._on_toggle_memory()
	await process_frame

	# Toggle Learning (F3)
	main_node._on_toggle_learning()
	await process_frame
	if card.visible:
		_fail("Expected card hidden when Learning (F3) inspector is open")
		return
	main_node._on_toggle_learning()
	await process_frame
	if not card.visible:
		_fail("Expected card visible after Learning inspector closed")
		return

	# 6. Verify card emits no commands or side effects
	var initial_seq = main_node._next_player_seq
	main_node._on_creature_selected("mochi-1")
	await process_frame
	if main_node._next_player_seq != initial_seq:
		_fail("Commands were emitted during selection / care card update")
		return

	# Naming opens a dialog without changing simulation state or command sequence.
	card._rename_button.pressed.emit()
	await process_frame
	if not main_node._rename_dialog.visible or main_node._rename_actor_id != "mochi-1":
		_fail("Rename did not open for the selected creature")
		return
	if main_node._next_player_seq != initial_seq:
		_fail("Opening the naming dialog emitted a command")
		return
	# A snapshot during editing must not overwrite the player's draft.
	main_node._name_input.text = "Žůla-ri"
	main_node._on_creature_selected("mochi-2")
	await process_frame
	if main_node._name_input.text != "Žůla-ri" or main_node._rename_actor_id != "mochi-1":
		_fail("Selection change redirected a pending rename or overwrote text")
		return
	main_node._rename_dialog.hide()
	# A server-side validation rejection is shown visibly.
	main_node._on_player_ack_received({"command": "rename_mochling", "status": "error", "message": "Invalid name"})
	if not main_node._rename_error.visible or main_node._rename_error.dialog_text != "Invalid name":
		_fail("Name validation error was not shown")
		return
	if main_node._rename_error.visible:
		pass
	main_node._rename_error.hide()

	# 7. Verify cozy-v3 care pace label and observed gameplay diagnostic rendering
	var diag_state: Dictionary = fixture_data.duplicate(true)
	diag_state["care"] = {
		"profile": {"name": "cozy-v3", "expense_scale": 0.25},
		"actors": [
			{
				"mochling_id": "mochi-1",
				"can_feed": false,
				"warning": "",
				"rest": {"active": false, "ticks": 0, "minimum_ticks": 25},
				"exhaustion": {"active": false, "enabled": true, "ticks": 0},
				"diagnostic": {
					"category": "brain_proposed_other",
					"summary": "Food visible (green_herb, 2.0m), but the brain proposed LOOK (red_berry)."
				}
			}
		],
		"events": []
	}
	main_node._on_creature_selected("mochi-1")
	main_node._on_world_state_updated(diag_state)
	await process_frame
	if card.get_profile_text().find("nonlethal exhaustion") == -1 or card.get_profile_text().find("v3") == -1:
		_fail("Expected cozy-v3 relaxed + nonlethal exhaustion label, got: %s" % card.get_profile_text())
		return
	if card.get_diagnostic_text().find("brain proposed LOOK") == -1:
		_fail("Expected CareCard diagnostic text to surface brain_proposed_other summary, got: %s" % card.get_diagnostic_text())
		return

	print("====================================================================")
	print(" [ALL PASS] CARE CARD VALIDATOR")
	print("====================================================================")
	quit(0)


func _fail(reason: String) -> void:
	push_error("[FAIL] " + reason)
	print("[FAIL] " + reason)
	quit(1)
