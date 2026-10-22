extends SceneTree

# Headless validator for HandFeedControl affordance in terrarium.
# Tests:
# 1. Viewport bounds & position layout (no overlap with care_card and family_ui, fits 1280x720)
# 2. Legacy snapshot without care -> safely hidden
# 3. Dynamic readiness: can_feed=false with reasons disables button; can_feed=true enables button and shows cue
# 4. Selection switches: switching selected actor updates button state, reason, cue, and entity_id
# 5. Exact emitted payload {command: "hand_feed", mochling_id: selected_id, entity_id: row.entity_id} and main adds player_seq
# 6. Duplicate click prevention: button disabled immediately until new snapshot
# 7. Scoped last caretaker feed per actor: displays 'Hand-fed at 8.8s' only for the fed actor; not called model learning
# 8. Negative ACK handling: command-specific ACK displays error; wrong ACK (e.g. pair_mochlings error) ignored
# 9. F1/F2/F3 panel toggling hides HandFeedControl

func _fail(msg: String) -> void:
	print("[FAIL] ", msg)
	quit(1)

func _init() -> void:
	print("====================================================================")
	print(" HAND-FEED CONTROL VALIDATOR")
	print("====================================================================")

	var main_scene = load("res://scenes/main.tscn")
	if not main_scene:
		_fail("Could not load res://scenes/main.tscn")
		return

	var main_node = main_scene.instantiate()
	root.add_child(main_node)
	await process_frame

	var hand_feed = main_node.get_node_or_null("HandFeedControl")
	if not hand_feed:
		_fail("HandFeedControl node not found on main node")
		return

	var care_card = main_node.get_node_or_null("CareCard")
	var family_ui = main_node.get_node_or_null("FamilyUI")

	# 1. Layout & Viewport bounds check at 1280x720
	print("--- 1. Layout & Viewport bounds check ---")
	var vp_rect: Rect2 = hand_feed.get_viewport_rect()
	print("  Logical viewport rect: ", vp_rect)
	if vp_rect.size.x < 1200:
		_fail("Viewport width less than 1200: %s" % str(vp_rect))
		return

	print("  CareCard rect: pos=%s, size=%s, bottom=%f" % [care_card.position, care_card.size, care_card.position.y + care_card.size.y])
	print("  FamilyUI rect: pos=%s, size=%s, bottom=%f" % [family_ui.position, family_ui.size, family_ui.position.y + family_ui.size.y])
	print("  HandFeed rect: pos=%s, size=%s, bottom=%f" % [hand_feed.position, hand_feed.size, hand_feed.position.y + hand_feed.size.y])

	if hand_feed.position.x < 15 or hand_feed.position.x > 20:
		_fail("Expected HandFeedControl position.x near 16, got %f" % hand_feed.position.x)
		return
	if hand_feed.position.y < (family_ui.position.y + family_ui.size.y):
		_fail("HandFeedControl overlaps FamilyUI vertically! HandFeed pos.y=%f, FamilyUI bottom=%f" % [hand_feed.position.y, family_ui.position.y + family_ui.size.y])
		return
	if hand_feed.position.y + hand_feed.size.y > 720:
		_fail("HandFeedControl exceeds 720 vertical resolution limit! Bottom is %f" % (hand_feed.position.y + hand_feed.size.y))
		return

	# Load population_state fixture for realistic multi-actor world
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

	# 2. Legacy snapshot without care -> safely hidden
	print("--- 2. Legacy snapshot without care hides control safely ---")
	var legacy_state = base_fixture.duplicate(true)
	legacy_state.erase("care")
	main_node._on_world_state_updated(legacy_state)
	await process_frame

	if hand_feed.visible:
		_fail("HandFeedControl should be hidden when snapshot has no 'care'")
		return
	if hand_feed.has_care_data():
		_fail("has_care_data should return false on legacy snapshot")
		return

	# 3. Dynamic readiness reasons and button state
	print("--- 3. Dynamic readiness reasons and button state ---")
	var state_with_care = base_fixture.duplicate(true)
	state_with_care["care"] = {
		"actors": [
			{
				"mochling_id": "mochi-1",
				"can_feed": false,
				"reason": "Move hand within 1.5m of the selected Mochling",
				"entity_id": "berry_1",
				"cue": "red circle"
			},
			{
				"mochling_id": "mochi-2",
				"can_feed": true,
				"reason": "",
				"entity_id": "berry_2",
				"cue": "blue triangle"
			}
		],
		"events": []
	}

	main_node._on_world_state_updated(state_with_care)
	await process_frame

	# mochling 1 is selected by default in base fixture
	if not hand_feed.visible:
		_fail("HandFeedControl should be visible when care data is present and F1/F2/F3 are closed")
		return
	if not hand_feed.is_feed_button_disabled():
		_fail("Hand-feed button should be disabled for mochi-1 when can_feed=false")
		return
	var reason_text = hand_feed.get_reason_text()
	if "Move hand within 1.5m" not in reason_text:
		_fail("Expected reason 'Move hand within 1.5m...', got: '%s'" % reason_text)
		return

	# 4. Selection switch updates readiness, button state, cue, and entity_id
	print("--- 4. Selection switch updates readiness & entity_id ---")
	main_node._on_creature_selected("mochi-2")
	await process_frame

	if hand_feed.is_feed_button_disabled():
		_fail("Hand-feed button should be enabled for mochi-2 when can_feed=true")
		return
	var cue_text = hand_feed.get_reason_text()
	if "Nearby: blue triangle" not in cue_text:
		_fail("Expected helper 'Nearby: blue triangle', got: '%s'" % cue_text)
		return
	if hand_feed.get_current_entity_id() != "berry_2":
		_fail("Expected entity_id 'berry_2', got: '%s'" % hand_feed.get_current_entity_id())
		return

	# 5. Exact emitted payload & player_seq wiring
	print("--- 5. Exact emitted payload and player_seq ---")
	var captured_commands: Array = []
	var net_client = main_node.get_node_or_null("NetworkClient")
	# Temporarily intercept send_command on network client or connect
	# We can inspect what main._send_command sends
	var last_seq_before = main_node._next_player_seq

	# Hook hand_feed_requested directly to verify signal args
	var signal_args: Array = []
	hand_feed.hand_feed_requested.connect(func(m_id: String, e_id: String):
		signal_args.append({"mochling_id": m_id, "entity_id": e_id})
	)

	# Simulate button press
	var feed_btn = hand_feed.get_button()
	feed_btn.pressed.emit()
	await process_frame

	if signal_args.size() != 1:
		_fail("Expected exactly 1 hand_feed_requested signal, got %d" % signal_args.size())
		return
	if signal_args[0]["mochling_id"] != "mochi-2" or signal_args[0]["entity_id"] != "berry_2":
		_fail("Unexpected signal payload: %s" % str(signal_args[0]))
		return
	if main_node._next_player_seq <= last_seq_before:
		_fail("main._send_command should have incremented _next_player_seq")
		return

	# 6. Duplicate click prevention: button disabled immediately until new snapshot
	print("--- 6. Duplicate click prevention ---")
	if not hand_feed.is_feed_button_disabled():
		_fail("Hand-feed button should remain disabled immediately after press until new snapshot")
		return
	# Try pressing again while disabled
	feed_btn.pressed.emit()
	await process_frame
	if signal_args.size() != 1:
		_fail("Duplicate click emitted second command before new snapshot!")
		return

	# 7. Scoped last caretaker feed per actor & not called model learning
	print("--- 7. Scoped last caretaker feed per actor ---")
	var state_after_feed = state_with_care.duplicate(true)
	state_after_feed["care"] = {
		"actors": [
			{
				"mochling_id": "mochi-1",
				"can_feed": true,
				"reason": "",
				"entity_id": "berry_1",
				"cue": "red circle"
			},
			{
				"mochling_id": "mochi-2",
				"can_feed": false,
				"reason": "This Mochling is already full",
				"entity_id": "berry_2",
				"cue": ""
			}
		],
		"events": [
			{
				"source": "caretaker",
				"kind": "hand_feed",
				"mochling_id": "mochi-2",
				"entity_id": "berry_2",
				"tick": 22,
				"sim_time": 8.8,
				"nutrition": 0.4,
				"body_before": {"energy": 0.55, "hunger": 0.75},
				"body_after": {"energy": 0.95, "hunger": 0.15},
				"player_seq": 26
			}
		]
	}
	main_node._on_world_state_updated(state_after_feed)
	await process_frame

	# Currently mochi-2 is selected
	var last_feed_text = hand_feed.get_last_feed_text()
	print("  mochi-2 last feed text: ", last_feed_text)
	if "Hand-fed at 8.8s" not in last_feed_text:
		_fail("Expected 'Hand-fed at 8.8s' for mochi-2, got: '%s'" % last_feed_text)
		return
	if "learning" in last_feed_text.to_lower() or "model" in last_feed_text.to_lower():
		_fail("Last feed text must never call caretaker feeding model learning! Got: %s" % last_feed_text)
		return

	# Switch selection to mochi-1 -> should NOT show mochi-2's feed event!
	main_node._on_creature_selected("mochi-1")
	await process_frame

	var mochi1_last_feed = hand_feed.get_last_feed_text()
	print("  mochi-1 last feed text: ", mochi1_last_feed)
	if not mochi1_last_feed.is_empty():
		_fail("mochi-1 has not been hand-fed; expected empty last feed text, got: '%s'" % mochi1_last_feed)
		return
	if hand_feed.is_feed_button_disabled():
		_fail("mochi-1 can_feed=true after new snapshot, button should be enabled")
		return

	# Switch back to mochi-2 -> mochi-2's feed event is still remembered
	main_node._on_creature_selected("mochi-2")
	await process_frame
	if "Hand-fed at 8.8s" not in hand_feed.get_last_feed_text():
		_fail("Expected mochi-2 feed event to persist across selection toggle")
		return

	# 8. Negative ACK handling & wrong ACK ignored
	print("--- 8. Negative ACK handling ---")
	# Wrong command ACK (e.g. pair_mochlings error) should not affect hand feed error
	main_node._on_player_ack_received({
		"command": "pair_mochlings",
		"status": "error",
		"message": "Founders not compatible"
	})
	await process_frame
	if not hand_feed.get_ack_error_text().is_empty():
		_fail("HandFeedControl displayed error from pair_mochlings ACK! Got: %s" % hand_feed.get_ack_error_text())
		return

	# Hand-feed command error ACK
	main_node._on_player_ack_received({
		"command": "hand_feed",
		"status": "error",
		"message": "Target out of reach"
	})
	await process_frame
	var ack_err = hand_feed.get_ack_error_text()
	print("  Hand-feed ack error: ", ack_err)
	if "Target out of reach" not in ack_err:
		_fail("Expected 'Target out of reach' in hand_feed error, got: '%s'" % ack_err)
		return

	# Selection switch clears error
	main_node._on_creature_selected("mochi-1")
	await process_frame
	if not hand_feed.get_ack_error_text().is_empty():
		_fail("Switching selection should clear ACK error, got: '%s'" % hand_feed.get_ack_error_text())
		return

	# 9. F1/F2/F3 inspector toggling hides HandFeedControl
	print("--- 9. F1/F2/F3 panel toggling hides HandFeedControl ---")
	# Reset back to mochi-1 with care visible
	if not hand_feed.visible:
		_fail("HandFeedControl should be visible initially")
		return

	# Toggle Science (F1)
	main_node._on_toggle_debug()
	await process_frame
	if hand_feed.visible:
		_fail("HandFeedControl must be hidden when Science (F1) is open")
		return
	main_node._on_toggle_debug()
	await process_frame
	if not hand_feed.visible:
		_fail("HandFeedControl should become visible again when Science is closed")
		return

	# Toggle Memory (F2)
	main_node._on_toggle_memory()
	await process_frame
	if hand_feed.visible:
		_fail("HandFeedControl must be hidden when Memory (F2) is open")
		return
	main_node._on_toggle_memory()
	await process_frame
	if not hand_feed.visible:
		_fail("HandFeedControl should become visible again when Memory is closed")
		return

	# Toggle Learning (F3)
	main_node._on_toggle_learning()
	await process_frame
	if hand_feed.visible:
		_fail("HandFeedControl must be hidden when Learning (F3) is open")
		return
	main_node._on_toggle_learning()
	await process_frame
	if not hand_feed.visible:
		_fail("HandFeedControl should become visible again when Learning is closed")
		return

	print("====================================================================")
	# Loading/resetting a timeline with no feeds must clear old actor history.
	main_node._on_world_state_updated(state_after_feed)
	main_node._on_creature_selected("mochi-2")
	var reset_state = state_after_feed.duplicate(true)
	reset_state["care"]["events"] = []
	main_node._on_world_state_updated(reset_state)
	await process_frame
	if not hand_feed.get_last_feed_text().is_empty():
		_fail("Reset/load retained a stale hand-feeding event")
		return

	# A single-creature frame has no selector ID: resolve its primary care row.
	var single = state_with_care.duplicate(true)
	single["care"]["actors"] = [{"mochling_id":"mochi-1", "can_feed":true,
		"entity_id":"berry_1", "cue":"red circle", "reason":""}]
	hand_feed.update_care(single, "")
	var f6 = InputEventKey.new()
	f6.keycode = KEY_F6
	f6.pressed = true
	hand_feed._unhandled_key_input(f6)
	if signal_args[-1]["mochling_id"] != "mochi-1" or signal_args[-1]["entity_id"] != "berry_1":
		_fail("F6 failed to resolve the single primary actor")
		return

	print(" [ALL PASS] HAND-FEED CONTROL VALIDATOR")
	print("====================================================================")
	quit(0)
