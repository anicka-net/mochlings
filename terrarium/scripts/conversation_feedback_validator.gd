extends SceneTree

# Standalone offline validator for Conversation Feedback UI behavior.
# Run with: godot --headless -s res://scripts/conversation_feedback_validator.gd

var _fail_count: int = 0

func _init() -> void:
	call_deferred("_run_all_tests")


func _record_failure(msg: String) -> void:
	_fail_count += 1
	printerr("VALIDATOR ASSERTION FAILED: ", msg)


func _assert(condition: bool, message: String) -> void:
	if not condition:
		_record_failure(message)


func _run_all_tests() -> void:
	print("--- Running Conversation Feedback UI Validator ---")
	var root := _build_ui_controller()
	self.root.add_child(root)
	await process_frame

	_test_memory_panel_opens_from_paused_snapshot()
	_test_checkpoint_labels(root)
	_test_connection_status_visibility(root)
	_test_input_limit(root)
	_test_offline_enter(root)
	_test_duplicate_submission_blocked(root)
	_test_matching_vs_unrelated_and_stale_ack(root)
	_test_success_feedback_persists_after_stale_snapshot(root)
	_test_stale_snapshot_while_pending(root)
	_test_rejection_feedback(root)
	_test_error_feedback_persists_after_stale_snapshot(root)
	_test_correlated_server_error_shape(root)
	_test_disconnect_and_retry(root)
	_test_reconnect_pending_reset_offline(root)
	_test_actual_timer_expiry(root)
	_test_load_cancels_pending(root)
	_test_reset_clears_pending(root)
	_test_interleaved_gesture_and_say_sequence_preservation()
	_test_talk_fact_banner_separates_speech_from_body_and_action(root)

	if _fail_count == 0:
		print("--- All Conversation Feedback Validator Tests Passed ---")
		quit(0)
	else:
		printerr("--- Conversation Feedback Validator FAILED with ", _fail_count, " failures ---")
		quit(1)


func _build_ui_controller() -> Control:
	var root := Control.new()
	var ui_script: Script = load("res://scripts/ui_controller.gd")
	root.set_script(ui_script)

	var top_bar := PanelContainer.new()
	top_bar.name = "TopBar"
	root.add_child(top_bar)

	var hbox := HBoxContainer.new()
	hbox.name = "HBox"
	top_bar.add_child(hbox)

	var btn_names := [
		"BtnPlayPause", "BtnStep", "BtnSpeed1", "BtnSpeed2", "BtnSpeed4",
		"BtnSave", "BtnLoad", "BtnReset", "BtnDebug", "BtnMemory", "BtnLearning", "BtnHelp"
	]
	for bname in btn_names:
		var btn := Button.new()
		btn.name = bname
		hbox.add_child(btn)

	var status_lbl := Label.new()
	status_lbl.name = "StatusLabel"
	hbox.add_child(status_lbl)

	var help_panel := PanelContainer.new()
	help_panel.name = "HelpPanel"
	root.add_child(help_panel)

	var conv_bar := PanelContainer.new()
	conv_bar.name = "ConversationBar"
	root.add_child(conv_bar)

	var chbox := HBoxContainer.new()
	chbox.name = "HBox"
	conv_bar.add_child(chbox)

	var line := LineEdit.new()
	line.name = "DialogueInput"
	chbox.add_child(line)

	var bsay := Button.new()
	bsay.name = "BtnSay"
	chbox.add_child(bsay)

	var dhist := Label.new()
	dhist.name = "DialogueHistory"
	chbox.add_child(dhist)

	return root


func _test_memory_panel_opens_from_paused_snapshot() -> void:
	var scene: PackedScene = load("res://scenes/main.tscn")
	var main_node = scene.instantiate()
	# Only the real panel is needed; do not start a network client.
	var panel = main_node.get_node("MemoryViewer")
	main_node.remove_child(panel)
	main_node.free()
	self.root.add_child(panel)
	panel.update_memories({"mochling": {"memory_bank_count": 7}, "recent_engrams": []})
	_assert(not panel.visible, "Memory panel starts hidden")
	panel.toggle_viewer()
	_assert(panel.lbl_header.text.contains("7 stored"), "Opening F2 renders cached paused state")
	_assert(panel.container_cards.get_child_count() == 1, "Empty snapshot has an explicit empty-state row")
	panel.free()


func _test_connection_status_visibility(ui: Control) -> void:
	ui.set_connection_status(false)
	ui.set_science_mode(false)
	_assert(ui.lbl_status.visible, "Disconnect status stays visible when science mode closes")
	ui.set_connection_status(true)
	_assert(not ui.lbl_status.visible, "Connected player view hides telemetry status")
	ui.set_science_mode(true)
	_assert(ui.lbl_status.visible, "Science mode exposes connection telemetry")
	ui.set_science_mode(false)
	ui.set_connection_status(false)


func _test_checkpoint_labels(ui: Control) -> void:
	var state_with_ckpt := {
		"tick": 10,
		"sim_time": 4.0,
		"checkpoint_identity": {
			"checkpoint_id": "bridge_v2",
			"sha256": "abcdef1234567890",
		},
		"mochling": {"action": {"verb": "eat", "target_id": "berry_1"}},
	}
	ui.update_from_state(state_with_ckpt)
	_assert(ui.lbl_status.text.contains("bridge_v2"), "Status must contain actual checkpoint id")
	_assert(ui.lbl_status.text.contains("abcdef12"), "Status must contain first 8 chars of SHA")

	var legacy_state := {
		"tick": 11,
		"sim_time": 4.4,
		"mochling": {"action": {"verb": "rest"}},
	}
	ui.update_from_state(legacy_state)
	_assert(ui.lbl_status.text.contains("unknown"), "Status must gracefully display unknown when checkpoint_identity is absent")

	var empty_ckpt_state := {
		"tick": 12,
		"sim_time": 4.8,
		"checkpoint_identity": {},
		"mochling": {"action": {"verb": "wait"}},
	}
	ui.update_from_state(empty_ckpt_state)
	_assert(ui.lbl_status.text.contains("unknown"), "Status must gracefully display unknown when checkpoint_identity is empty dict")


func _test_input_limit(ui: Control) -> void:
	ui.set_connection_status(true)
	_assert(ui.line_dialogue.max_length == 128, "Dialogue input max_length must be 128 characters")

	var emitted_cmd := {}
	var holder := [emitted_cmd]
	var cb := func(cmd: Dictionary): holder[0] = cmd
	ui.command_requested.connect(cb)

	var long_input: String = "hello".repeat(30)
	ui._on_say_submitted(long_input)

	_assert(holder[0].get("command", "") == "say", "Command requested must be say")
	var sent_text: String = str(holder[0].get("text", ""))
	_assert(sent_text.length() == 128, "Sent dialogue text must be clamped to 128 characters")

	ui.command_requested.disconnect(cb)
	ui.reset_speech_pending()


func _test_offline_enter(ui: Control) -> void:
	ui.set_connection_status(false)
	var emitted := [false]
	var cb := func(_c: Dictionary): emitted[0] = true
	ui.command_requested.connect(cb)

	ui.line_dialogue.text = "offline text"
	ui._on_say_submitted("offline text")
	_assert(not emitted[0], "_on_say_submitted must guard offline and emit nothing")
	_assert(not ui._is_speech_pending, "Speech must not become pending offline")

	ui.command_requested.disconnect(cb)
	ui.reset_speech_pending()


func _test_duplicate_submission_blocked(ui: Control) -> void:
	ui.set_connection_status(true)
	ui.line_dialogue.text = "first message"
	ui._on_say_pressed()
	_assert(ui._is_speech_pending == true, "Must be pending after say pressed")
	_assert(ui.btn_say.disabled == true, "BtnSay must be disabled while pending")
	_assert(ui.line_dialogue.editable == false, "Dialogue input must be disabled while pending")

	var duplicate_emitted := [false]
	var cb := func(_c: Dictionary): duplicate_emitted[0] = true
	ui.command_requested.connect(cb)
	ui._on_say_submitted("duplicate message")
	ui._on_say_pressed()
	_assert(not duplicate_emitted[0], "Duplicate submissions must be blocked while speech is pending")

	ui.command_requested.disconnect(cb)
	ui.reset_speech_pending()


func _test_matching_vs_unrelated_and_stale_ack(ui: Control) -> void:
	ui.set_connection_status(true)
	ui.line_dialogue.text = "Hello Mochi"
	ui._on_say_pressed()
	ui.notify_say_sent(42, "Hello Mochi")

	_assert(ui._is_speech_pending == true, "Speech should be pending")
	_assert(ui.lbl_dialogue_history.text.contains("Hello Mochi"), "Dialogue history must show sent text")
	_assert(ui.lbl_dialogue_history.text.contains("Waiting for reply..."), "Dialogue history must show waiting status")

	ui.receive_player_ack({"command": "point_at", "player_seq": 42, "status": "ok"})
	_assert(ui._is_speech_pending == true, "Unrelated ACK must be ignored")

	ui.receive_player_ack({"command": "say", "player_seq": 41, "status": "ok", "mochi_response": "stale purr"})
	_assert(ui._is_speech_pending == true, "Stale say ACK must be ignored")
	_assert(not ui.lbl_dialogue_history.text.contains("stale purr"), "Stale ACK must not update dialogue history")

	ui.receive_player_ack({"command": "say", "player_seq": 42, "status": "ok", "mochi_response": "purr chirrup"})
	_assert(ui._is_speech_pending == false, "Matching ACK must complete pending speech")
	_assert(ui.lbl_dialogue_history.text.contains("purr chirrup"), "Dialogue history must show Mochi response")
	_assert(ui.btn_say.disabled == false, "BtnSay must be re-enabled")
	_assert(ui.line_dialogue.editable == true, "Dialogue input must be re-enabled")


func _test_success_feedback_persists_after_stale_snapshot(ui: Control) -> void:
	var expected_reply: String = ui.lbl_dialogue_history.text
	_assert(expected_reply.contains("purr chirrup"), "History should have previous success reply")

	var stale_world_state := {
		"tick": 25,
		"sim_time": 10.0,
		"mochling": {"last_utterance": "older mochi utterance"},
		"player": {"last_utterance": "older caretaker utterance"},
	}
	ui.update_from_state(stale_world_state)
	_assert(ui.lbl_dialogue_history.text == expected_reply, "Success reply must not be overwritten by stale snapshot")
	ui.reset_speech_pending()


func _test_stale_snapshot_while_pending(ui: Control) -> void:
	ui.set_connection_status(true)
	ui.line_dialogue.text = "Where are you?"
	ui._on_say_pressed()
	ui.notify_say_sent(43, "Where are you?")

	var expected_pending_label: String = ui.lbl_dialogue_history.text
	_assert(ui._is_speech_pending == true, "Speech is pending")

	var old_world_state := {
		"tick": 20,
		"sim_time": 8.0,
		"mochling": {"last_utterance": "old previous mochi reply"},
		"player": {"last_utterance": "old previous player message"},
	}
	ui.update_from_state(old_world_state)
	_assert(ui.lbl_dialogue_history.text == expected_pending_label, "Old world state utterance must not overwrite pending dialogue status")
	ui.reset_speech_pending()


func _test_rejection_feedback(ui: Control) -> void:
	ui.set_connection_status(true)
	ui.line_dialogue.text = "invalid speech"
	ui._on_say_pressed()
	ui.notify_say_sent(44, "invalid speech")

	_assert(ui._is_speech_pending == true, "Speech is pending")

	ui.receive_player_ack({
		"command": "say",
		"player_seq": 44,
		"status": "rejected",
		"message": "rate_limited",
	})

	_assert(ui._is_speech_pending == false, "Rejection ACK must end pending status")
	_assert(ui.lbl_dialogue_history.text.to_lower().contains("rejected") or ui.lbl_dialogue_history.text.to_lower().contains("error"), "Rejection must be visibly surfaced")
	_assert(ui.line_dialogue.text == "invalid speech", "Rejected input must be retained in input field for manual retry")
	_assert(ui.btn_say.disabled == false, "BtnSay must be enabled for retry")
	_assert(ui.line_dialogue.editable == true, "Dialogue input must be editable for retry")


func _test_error_feedback_persists_after_stale_snapshot(ui: Control) -> void:
	var expected_err: String = ui.lbl_dialogue_history.text
	var old_state := {
		"tick": 30,
		"sim_time": 12.0,
		"mochling": {"last_utterance": "mochi idle chirp"},
		"player": {"last_utterance": "caretaker idle text"},
	}
	ui.update_from_state(old_state)
	_assert(ui.lbl_dialogue_history.text == expected_err, "Error feedback must persist across next old world snapshot")
	ui.reset_speech_pending()


func _test_correlated_server_error_shape(ui: Control) -> void:
	ui.set_connection_status(true)
	ui.line_dialogue.text = "spectator message"
	ui._on_say_pressed()
	ui.notify_say_sent(99, "spectator message")

	ui.receive_player_ack({
		"type": "player_ack",
		"status": "error",
		"command": "say",
		"player_seq": 99,
		"message": "Read-only spectator; caretaker connection owns commands",
	})

	_assert(ui._is_speech_pending == false, "Correlated error ACK ends pending")
	_assert(ui.lbl_dialogue_history.text.contains("Read-only spectator"), "Surfaces server error message")
	_assert(ui.line_dialogue.text == "spectator message", "Retains text for retry")
	ui.reset_speech_pending()


func _test_disconnect_and_retry(ui: Control) -> void:
	ui.set_connection_status(true)
	ui.line_dialogue.text = "offline message"
	ui._on_say_pressed()
	ui.notify_say_sent(45, "offline message")

	_assert(ui._is_speech_pending == true, "Speech is pending")

	ui.set_connection_status(false)

	_assert(ui._is_speech_pending == false, "Disconnect must end pending status")
	_assert(ui.lbl_dialogue_history.text.to_lower().contains("disconnect") or ui.lbl_dialogue_history.text.to_lower().contains("error"), "Disconnect error must be surfaced")
	_assert(ui.line_dialogue.text == "offline message", "Input must be retained for retry on disconnect")
	_assert(ui.line_dialogue.editable == false, "Input must not be editable while offline")
	_assert(ui.btn_say.disabled == true, "BtnSay must not be enabled while offline")

	ui.set_connection_status(true)
	_assert(ui.line_dialogue.editable == true, "Input must be editable when reconnected")
	_assert(ui.btn_say.disabled == false, "BtnSay must be enabled when reconnected")
	_assert(ui.line_dialogue.text == "offline message", "Retained text is ready for manual retry")
	ui.reset_speech_pending()


func _test_reconnect_pending_reset_offline(ui: Control) -> void:
	ui.set_connection_status(false)
	ui.reset_speech_pending()
	_assert(ui.line_dialogue.editable == false, "Reset while offline must not enable dialogue input")
	_assert(ui.btn_say.disabled == true, "Reset while offline must not enable say button")

	ui.set_connection_status(true)
	ui.line_dialogue.text = "pending before reconnect"
	ui._on_say_pressed()
	ui.notify_say_sent(55, "pending before reconnect")
	_assert(ui._is_speech_pending == true, "Speech is pending")

	ui._is_speech_pending = true
	ui.set_connection_status(true)
	_assert(ui.btn_say.disabled == true, "Reconnect must not enable input if still pending")
	_assert(ui.line_dialogue.editable == false, "Reconnect must not enable LineEdit if still pending")
	ui.reset_speech_pending()


func _test_actual_timer_expiry(ui: Control) -> void:
	ui.set_connection_status(true)
	ui.line_dialogue.text = "timer test"
	ui._on_say_pressed()
	ui.notify_say_sent(60, "timer test")
	_assert(ui._is_speech_pending == true, "Speech is pending")

	ui._process(5.0)
	_assert(ui._is_speech_pending == true, "Speech still pending after 5s")

	ui._process(5.1)
	_assert(ui._is_speech_pending == false, "Speech pending ended by timer expiry")
	_assert(ui.lbl_dialogue_history.text.to_lower().contains("timed out"), "History shows timed out message")
	_assert(ui.line_dialogue.text == "timer test", "Input retained for retry")
	ui.reset_speech_pending()


func _test_load_cancels_pending(ui: Control) -> void:
	ui.set_connection_status(true)
	ui.line_dialogue.text = "pending before load"
	ui._on_say_pressed()
	ui.notify_say_sent(70, "pending before load")
	_assert(ui._is_speech_pending == true, "Speech is pending")

	ui._on_load_pressed()
	_assert(ui._is_speech_pending == false, "Load must cancel speech pending state")
	_assert(ui.line_dialogue.text == "", "Load clears dialogue input")


func _test_reset_clears_pending(ui: Control) -> void:
	ui.set_connection_status(true)
	ui.line_dialogue.text = "pending before reset"
	ui._on_say_pressed()
	ui.notify_say_sent(47, "pending before reset")

	_assert(ui._is_speech_pending == true, "Speech is pending")
	_assert(ui.lbl_dialogue_history.text != "", "Dialogue history has feedback before reset")

	ui._on_reset_pressed()

	_assert(ui._is_speech_pending == false, "Reset must clear speech pending state")
	_assert(ui.btn_say.disabled == false, "BtnSay must be enabled after reset")
	_assert(ui.line_dialogue.editable == true, "Dialogue input must be editable after reset")
	_assert(ui.line_dialogue.text == "", "Dialogue input text cleared after reset")
	_assert(ui.lbl_dialogue_history.text == "", "Reset must clear dialogue history label")


func _test_talk_fact_banner_separates_speech_from_body_and_action(ui: Control) -> void:
	var fact_lbl := ui.get_node_or_null("TalkFactBanner/LblSpeechFact") as Label
	_assert(fact_lbl != null, "TalkFactBanner/LblSpeechFact must exist on UIController")
	if fact_lbl == null:
		return
	ui.bar_conversation.visible = true
	ui._sync_talk_chips_visible()
	_assert(ui.get_node("TalkFactBanner").visible == true, "TalkFactBanner shows alongside open ConversationBar")
	ui.update_from_state({
		"tick": 30,
		"sim_time": 12.0,
		"is_paused": false,
		"speed_multiplier": 1.0,
		"mochling": {
			"body": {"energy": 0.48, "hunger": 0.56, "fatigue": 0.2, "curiosity": 0.5},
			"action": {"verb": "look", "target_id": "green_herb", "status": "success"},
			"last_utterance": "No, I am not hungry.",
		},
		"player": {"last_utterance": "eat, please"},
	})
	_assert(fact_lbl.text.contains("Speech != command"), "Fact banner must state speech is not a command")
	_assert(fact_lbl.text.contains("E 48%") and fact_lbl.text.contains("H 56%"), "Fact banner must show real body state")
	_assert(fact_lbl.text.contains("LOOK"), "Fact banner must show real executed action")
	_assert(ui.lbl_dialogue_history.text == "Mochi: \"No, I am not hungry.\"", "DialogueHistory keeps clean utterance text")
	ui._close_talk()
	_assert(ui.get_node("TalkFactBanner").visible == false, "TalkFactBanner hides when ConversationBar closes")


class StubNetworkClient extends Node:
	signal connected
	signal disconnected
	signal world_state_updated(state: Dictionary)
	signal player_ack_received(ack: Dictionary)

	var sent_commands: Array = []

	func send_command(cmd: Dictionary) -> void:
		sent_commands.append(cmd.duplicate(true))


class StubTerrariumView extends Node:
	signal command_requested(cmd: Dictionary)

	var player_seq: int = 0
	var last_sent_player_seq: int = 0
	var pending_reconcile_seq: int = 0

	func emit_gesture(verb: String, target_id: String = "") -> void:
		player_seq += 1
		last_sent_player_seq = player_seq
		pending_reconcile_seq = player_seq
		command_requested.emit({
			"command": verb,
			"target_id": target_id,
			"player_seq": player_seq,
		})

	func update_world_state(_state: Dictionary) -> void:
		player_seq = 0

	func receive_player_ack(_ack: Dictionary) -> void:
		pass

	func clear_local_interactions() -> void:
		pass


class StubUIController extends Node:
	signal command_requested(cmd: Dictionary)
	signal toggle_debug_requested
	signal toggle_memory_requested
	signal toggle_learning_requested

	func set_mode_states(_science: bool, _memory: bool, _learning: bool = false) -> void:
		pass

	var notified_say_seq: int = 0
	var notified_say_text: String = ""

	func set_connection_status(_is_online: bool) -> void:
		pass

	func update_from_state(_state: Dictionary) -> void:
		pass

	func notify_say_sent(seq: int, text: String) -> void:
		notified_say_seq = seq
		notified_say_text = text

	func receive_player_ack(_ack: Dictionary) -> void:
		pass


class StubDummyNode extends Node:
	var is_visible_overlay: bool = false
	var is_visible_viewer: bool = false
	func update_telemetry(_state: Dictionary) -> void:
		pass
	func toggle_overlay() -> void:
		pass
	func update_memories(_state: Dictionary) -> void:
		pass
	func toggle_viewer() -> void:
		pass


class StubLearningPlanePanel extends Node:
	signal plane_toggled(is_active: bool)
	var is_visible_plane: bool = false
	func update_learning_plane(_state: Dictionary) -> void:
		pass
	func toggle_plane() -> void:
		pass


func _test_interleaved_gesture_and_say_sequence_preservation() -> void:
	var main_script: Script = load("res://scripts/main.gd")
	var main_node: Node = Node.new()
	main_node.set_script(main_script)

	var net := StubNetworkClient.new()
	net.name = "NetworkClient"
	main_node.add_child(net)

	var view := StubTerrariumView.new()
	view.name = "TerrariumView"
	main_node.add_child(view)

	var ui := StubUIController.new()
	ui.name = "UIController"
	main_node.add_child(ui)

	var debug := StubDummyNode.new()
	debug.name = "DebugOverlay"
	main_node.add_child(debug)

	var mem := StubDummyNode.new()
	mem.name = "MemoryViewer"
	main_node.add_child(mem)

	var lpp := StubLearningPlanePanel.new()
	lpp.name = "LearningPlanePanel"
	main_node.add_child(lpp)

	self.root.add_child(main_node)

	view.emit_gesture("begin_grab", "berry_1")
	_assert(net.sent_commands.size() == 1, "Gesture 1 must be sent")
	_assert(net.sent_commands[0].get("player_seq") == 1, "Gesture 1 player_seq must be preserved as 1")
	_assert(view.last_sent_player_seq == 1, "View last_sent_player_seq must remain 1")
	_assert(view.pending_reconcile_seq == 1, "View pending_reconcile_seq must remain 1")

	ui.command_requested.emit({"command": "say", "text": "Hello Mochi"})
	_assert(net.sent_commands.size() == 2, "Say 1 must be sent")
	_assert(net.sent_commands[1].get("player_seq") == 2, "Say 1 seq must allocate strictly above view.player_seq")
	_assert(ui.notified_say_seq == 2, "UI notify_say_sent must receive allocated seq 2")
	_assert(view.pending_reconcile_seq == 1, "View pending_reconcile_seq must not be mutated by say")
	_assert(view.player_seq == 2, "View player_seq must be synchronized to 2 after UI say")

	view.emit_gesture("point_at", "rock_2")
	_assert(net.sent_commands.size() == 3, "Gesture 2 must be sent")
	_assert(net.sent_commands[2].get("player_seq") == 3, "Gesture 2 player_seq must increment from synchronized 2 to 3")
	_assert(view.last_sent_player_seq == 3, "View last_sent_player_seq must be 3")
	_assert(view.pending_reconcile_seq == 3, "View pending_reconcile_seq must be 3")

	ui.command_requested.emit({"command": "say", "text": "Good Mochi"})
	_assert(net.sent_commands.size() == 4, "Say 2 must be sent")
	_assert(net.sent_commands[3].get("player_seq") == 4, "Say 2 seq must allocate strictly above gesture 2")
	_assert(view.pending_reconcile_seq == 3, "View pending_reconcile_seq must not be mutated by say 2")
	_assert(view.player_seq == 4, "View player_seq must be synchronized to 4")

	net.world_state_updated.emit({"last_applied_player_seq": 8})
	_assert(view.player_seq == 8, "View player_seq must synchronize after update_world_state")

	ui.command_requested.emit({"command": "say", "text": "Snack time"})
	_assert(net.sent_commands.size() == 5, "Say 3 must be sent")
	_assert(net.sent_commands[4].get("player_seq") == 9, "Say 3 must allocate strictly above backend seq 8")

	net.player_ack_received.emit({"last_applied_player_seq": 20, "player_seq": 1})
	_assert(view.player_seq == 20, "View player_seq must synchronize after player_ack")
	_assert(view.pending_reconcile_seq == 3, "View pending_reconcile_seq must remain preserved across ACK")

	view.emit_gesture("point_at", "rock_3")
	_assert(net.sent_commands.size() == 6, "Gesture 3 must be sent")
	_assert(net.sent_commands[5].get("player_seq") == 21, "Gesture 3 player_seq must allocate strictly above high backend value 20")
	_assert(view.last_sent_player_seq == 21, "View last_sent_player_seq must be 21")
	_assert(view.pending_reconcile_seq == 21, "View pending_reconcile_seq must be 21")

	main_node.queue_free()
