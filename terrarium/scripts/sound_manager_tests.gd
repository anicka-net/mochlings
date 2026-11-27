extends SceneTree

# Headless tests for the procedural cozy foley SoundManager and its wiring.
# Run with: godot --headless --path terrarium -s res://scripts/sound_manager_tests.gd
#
# Covers:
# - Every procedural clip (eat, push_toy, engram_new, drop_object, birth, pet,
#   tart) generates valid non-empty 16-bit mono PCM AudioStreamWAV data with
#   non-zero energy and no NaN/clipping.
# - Mute toggle semantics and per-event cooldown rate limiting (headless, with
#   the PCM buffers still generated and validated).
# - main.tscn instantiates SoundManager and BtnMute cleanly, the M hotkey and
#   the button both route through the single authoritative mute state, and
#   main.gd fires foley only on authoritative backend state deltas
#   (eat/push success, engram formation, birth, caretaker commands) with
#   clean rebaselining on world_id / timeline_epoch change.

const SoundManagerScript = preload("res://scripts/sound_manager.gd")

const EVENT_NAMES: Array[String] = [
	"eat", "push_toy", "engram_new", "drop_object", "birth", "pet", "tart",
]

var _passes: int = 0
var _failures: int = 0


func _assert(cond: bool, msg: String) -> void:
	if cond:
		_passes += 1
		print("  [PASS] ", msg)
	else:
		_failures += 1
		printerr("  [FAIL] ", msg)


func _init() -> void:
	print("=== Running Sound Manager Headless Tests ===")
	call_deferred("_run_all")


func _run_all() -> void:
	await _test_clip_generation_and_pcm()
	var main_node: Node = await _test_main_scene_instantiation()
	await _test_mute_toggle_and_button_sync(main_node)
	await _test_cooldown_rate_limiting(main_node)
	await _test_authoritative_event_wiring(main_node)

	main_node.queue_free()
	await process_frame

	if _failures == 0:
		print("--- All %d Sound Manager tests passed ---" % _passes)
		quit(0)
	else:
		printerr("--- Sound Manager tests FAILED: %d passed, %d failed ---" % [_passes, _failures])
		quit(1)


# (1) Procedural PCM generation and validation (works headless by design).


func _test_clip_generation_and_pcm() -> void:
	print("[RUN] (1) procedural PCM clip generation & validation...")
	var sm: Node = SoundManagerScript.new()
	sm.name = "SoundManagerUnderTest"
	root.add_child(sm)
	await process_frame
	_assert(sm.is_headless(), "headless run detected (no audio driver touched)")

	var previous_data: Dictionary = {}
	for event in EVENT_NAMES:
		var clip: AudioStreamWAV = sm.get_clip(event)
		_assert(clip != null, "%s clip exists (generated even headless)" % event)
		if clip == null:
			continue
		_assert(clip.format == AudioStreamWAV.FORMAT_16_BITS, "%s clip is 16-bit PCM" % event)
		_assert(clip.mix_rate == 22050, "%s clip mix rate is 22050 Hz" % event)
		_assert(not clip.stereo, "%s clip is mono" % event)
		var data: PackedByteArray = clip.data
		_assert(data.size() > 0 and data.size() % 2 == 0, "%s PCM buffer non-empty and 2-byte aligned" % event)
		if data.size() < 2:
			continue
		var sample_count := data.size() / 2
		var energy := 0.0
		var peak := 0.0
		var nonzero := 0
		for i in range(sample_count):
			var s: int = data.decode_s16(i * 2)
			if s != 0:
				nonzero += 1
			energy += float(s) * float(s)
			var a: float = absf(float(s))
			if a > peak:
				peak = a
		_assert(nonzero > 0, "%s clip has non-zero samples" % event)
		_assert(energy > 0.0, "%s clip has non-zero energy" % event)
		_assert(not is_nan(energy) and not is_inf(energy), "%s clip energy is finite (no NaN)" % event)
		_assert(peak > 0.0 and peak <= 32767.0, "%s clip peak %f within 16-bit range (no clipping)" % [event, peak])
		previous_data[event] = data

	# Distinct events must not be copies of one another.
	_assert(previous_data["eat"] != previous_data["push_toy"], "eat and push_toy clips are distinct")
	_assert(previous_data["eat"] != previous_data["birth"], "eat and birth clips are distinct")

	# Determinism: a fresh instance must synthesize byte-identical buffers.
	var sm2: Node = SoundManagerScript.new()
	root.add_child(sm2)
	await process_frame
	for event in EVENT_NAMES:
		_assert(sm2.get_clip(event).data == previous_data[event], "%s clip synthesis is deterministic" % event)
	sm.queue_free()
	sm2.queue_free()
	await process_frame


# (2) main.tscn instantiation: SoundManager + BtnMute with zero script errors.


func _test_main_scene_instantiation() -> Node:
	print("[RUN] (2) main.tscn instantiates SoundManager and BtnMute cleanly...")
	var scene: PackedScene = load("res://scenes/main.tscn")
	_assert(scene != null, "main.tscn loads")
	var main_node: Node = scene.instantiate()
	root.add_child(main_node)
	for _i in range(4):
		await process_frame
	_assert(main_node != null and is_instance_valid(main_node), "main.tscn instantiates without script errors")

	var sm: Node = main_node.get_node_or_null("SoundManager")
	_assert(sm != null, "main.tscn has a SoundManager node")
	_assert(sm != null and sm.has_method("play_eat") and sm.has_method("toggle_muted"),
		"SoundManager node runs sound_manager.gd")
	for event in EVENT_NAMES:
		_assert(sm != null and sm.get_clip(event) != null,
			"scene SoundManager generated the %s clip" % event)

	var ui_ctrl: Control = main_node.get_node_or_null("UIController")
	var btn_mute: Button = ui_ctrl.get_node_or_null("TopBar/HBox/BtnMute") if ui_ctrl else null
	_assert(btn_mute != null, "TopBar/HBox has a BtnMute button")
	if btn_mute:
		_assert(btn_mute.text == "Sound (M)", "BtnMute starts labelled 'Sound (M)'")
		_assert(btn_mute.toggle_mode, "BtnMute is a toggle button")
		var btn_help: Button = ui_ctrl.get_node_or_null("TopBar/HBox/BtnHelp")
		_assert(btn_help != null and btn_mute.get_index() + 1 == btn_help.get_index(),
			"BtnMute sits right next to BtnHelp in the TopBar")
	_assert(main_node.sound_manager == sm, "main.gd binds its SoundManager reference")
	return main_node


# (3) Mute toggle: one authoritative flag, synced button, M hotkey routing.


func _test_mute_toggle_and_button_sync(main_node: Node) -> void:
	print("[RUN] (3) mute toggle, button sync and M hotkey...")
	var sm: Node = main_node.sound_manager
	var ui_ctrl: Control = main_node.get_node_or_null("UIController")
	var btn_mute: Button = ui_ctrl.get_node_or_null("TopBar/HBox/BtnMute")

	_assert(not sm.is_muted(), "sound starts unmuted")

	# Button press routes through main.gd into the single mute flag.
	btn_mute.set_pressed_no_signal(false)
	btn_mute.pressed.emit()
	await process_frame
	_assert(sm.is_muted(), "BtnMute press mutes the SoundManager")
	_assert(btn_mute.text == "Muted (M)", "BtnMute label syncs to 'Muted (M)'")
	_assert(btn_mute.button_pressed, "BtnMute pressed state syncs ON")

	# The M hotkey follows the exact same authoritative path.
	var ev := InputEventKey.new()
	ev.keycode = KEY_M
	ev.pressed = true
	ev.echo = false
	ui_ctrl._unhandled_input(ev)
	await process_frame
	_assert(not sm.is_muted(), "M hotkey unmutes again")
	_assert(btn_mute.text == "Sound (M)" and not btn_mute.button_pressed,
		"BtnMute state and label sync back to unmuted")

	# API semantics.
	sm.set_muted(true)
	_assert(sm.is_muted(), "set_muted(true) is reflected by is_muted()")
	_assert(not sm.toggle_muted(), "toggle_muted() returns the new (unmuted) state")
	sm.set_muted(false)
	_assert(not sm.is_muted(), "left unmuted for the wiring tests")


# (4) Per-event cooldown rate limiting (shortened via the test hook).


func _test_cooldown_rate_limiting(main_node: Node) -> void:
	print("[RUN] (4) per-event cooldown rate limiting...")
	var sm: Node = main_node.sound_manager
	sm.set_event_cooldown("birth", 0.12)
	sm.set_event_cooldown("pet", 0.0)
	_assert(sm.get_event_cooldown("birth") == 0.12, "get_event_cooldown returns the active cooldown")
	_assert(sm.get_event_cooldown("pet") == 0.0, "cooldowns can be disabled for tests")

	_assert(sm.play_birth(), "first birth plays")
	_assert(not sm.play_birth(), "immediate second birth is rate-limited by the cooldown")
	_assert(sm.play_pet(), "a different event is not rate-limited by birth's cooldown")
	OS.delay_msec(180)
	_assert(sm.play_birth(), "birth plays again once the cooldown elapsed")
	sm.set_event_cooldown("birth", 1.0)

	# Muted events never play and never consume the rate-limit window.
	sm.set_muted(true)
	_assert(not sm.play_pet(), "muted events never play")
	sm.set_muted(false)
	_assert(sm.play_pet(), "unmuting restores playback")


# (5) main.gd fires foley only from authoritative backend state deltas.


func _actor_state(actor_id: String, seq: int, mem: int, verb: String, status: String) -> Dictionary:
	return {
		"id": actor_id,
		"name": actor_id,
		"state": {
			"position": {"x": 4.0, "y": 5.0},
			"heading": 0.0,
			"action": {"verb": verb, "target_id": "entity_1"},
			"action_status": status,
			"body": {"energy": 0.8, "hunger": 0.2, "fatigue": 0.1, "curiosity": 0.5},
			"working_state": {},
			"appearance": {},
			"memory_bank_count": mem,
			"action_event_seq": seq,
			"executed_action": {"verb": verb, "target_id": "entity_1"},
		},
	}


func _world_state(world_id: String, actors: Array) -> Dictionary:
	var mochlings: Array = []
	for a in actors:
		mochlings.append({
			"id": a["id"],
			"name": a["name"],
			"state": a["state"],
		})
	return {
		"tick": 10, "sim_time": 30.0, "is_paused": false, "speed_multiplier": 1.0,
		"bounds": {"width": 16.0, "height": 12.0},
		"world_id": world_id, "timeline_epoch": 1,
		"mochlings": mochlings,
		"mochling": actors[0]["state"],
		"player": {"is_touching": false},
	}


func _test_authoritative_event_wiring(main_node: Node) -> void:
	print("[RUN] (5) authoritative world-state foley wiring...")
	var sm: Node = main_node.sound_manager
	for event in EVENT_NAMES:
		sm.set_event_cooldown(event, 0.0)
	var played: Array = []
	var played_cb := func(event: String): played.append(event)
	sm.event_played.connect(played_cb)

	# Baseline frame: counters are recorded silently, nothing fires.
	var a1 := _actor_state("mochi-1", 5, 3, "wait", "success")
	main_node._on_world_state_updated(_world_state("w-1", [a1]))
	await process_frame
	_assert(played.is_empty(), "baseline frame records counters without sounds")

	# EAT success -> eat. EAT failure -> silent.
	played.clear()
	a1 = _actor_state("mochi-1", 6, 3, "eat", "success")
	main_node._on_world_state_updated(_world_state("w-1", [a1]))
	await process_frame
	_assert(played == ["eat"], "action_event_seq increment with executed eat + success plays eat (got %s)" % str(played))

	played.clear()
	a1 = _actor_state("mochi-1", 7, 3, "eat", "rejected_not_edible")
	main_node._on_world_state_updated(_world_state("w-1", [a1]))
	await process_frame
	_assert(played.is_empty(), "failed eat stays silent")

	# PUSH success -> push_toy.
	played.clear()
	a1 = _actor_state("mochi-1", 8, 3, "push", "success")
	main_node._on_world_state_updated(_world_state("w-1", [a1]))
	await process_frame
	_assert(played == ["push_toy"], "successful push plays the toy ping (got %s)" % str(played))

	# New engram (memory_bank_count increase) -> engram_new.
	played.clear()
	a1 = _actor_state("mochi-1", 8, 4, "push", "success")
	main_node._on_world_state_updated(_world_state("w-1", [a1]))
	await process_frame
	_assert(played == ["engram_new"], "memory_bank_count increase plays the engram sparkle (got %s)" % str(played))

	# A tart taste outcome routes to the tart bloop instead of the berry crunch.
	played.clear()
	a1 = _actor_state("mochi-1", 9, 4, "eat", "success")
	a1["state"]["taste_outcome"] = "tart"
	main_node._on_world_state_updated(_world_state("w-1", [a1]))
	await process_frame
	_assert(played == ["tart"], "taste_outcome 'tart' plays the tart bloop (got %s)" % str(played))

	# New actor ID appears -> birth.
	played.clear()
	var a2 := _actor_state("mochi-2", 0, 0, "wait", "success")
	a1 = _actor_state("mochi-1", 9, 4, "wait", "success")
	main_node._on_world_state_updated(_world_state("w-1", [a1, a2]))
	await process_frame
	_assert(played == ["birth"], "a new actor ID appearing plays the birth arpeggio (got %s)" % str(played))

	# world_id change (reset / load / snapshot restore) rebaselines silently.
	played.clear()
	var b1 := _actor_state("mochi-1", 0, 0, "eat", "success")
	main_node._on_world_state_updated(_world_state("w-2", [b1]))
	await process_frame
	_assert(played.is_empty(), "world_id change rebaselines counters without spurious sounds")
	played.clear()
	b1 = _actor_state("mochi-1", 1, 0, "eat", "success")
	main_node._on_world_state_updated(_world_state("w-2", [b1]))
	await process_frame
	_assert(played == ["eat"], "the new timeline plays eat normally after rebaselining (got %s)" % str(played))

	# Legacy 1.4 single-creature frames (no mochlings key) follow the same rules.
	played.clear()
	var legacy := _world_state("w-3", [b1])
	legacy.erase("mochlings")
	b1["state"]["action_event_seq"] = 2
	b1["state"]["executed_action"] = {"verb": "push", "target_id": "entity_2"}
	b1["state"]["action"] = {"verb": "push", "target_id": "entity_2"}
	b1["state"]["action_status"] = "success"
	main_node._on_world_state_updated(legacy)
	await process_frame
	_assert(played.is_empty(), "legacy baseline frame (new world) records counters silently")
	played.clear()
	b1["state"]["action_event_seq"] = 3
	main_node._on_world_state_updated(legacy)
	await process_frame
	_assert(played == ["push_toy"], "legacy single-creature frames wire push sounds too (got %s)" % str(played))

	# Caretaker commands: drops/spawns pop, petting purrs, releasing is silent.
	played.clear()
	main_node._send_command({"command": "spawn_object", "kind": "food", "shape": "circle", "color": "red", "x": 1.0, "y": 1.0})
	await process_frame
	_assert(played == ["drop_object"], "spawn_object plays the drop pop (got %s)" % str(played))

	played.clear()
	main_node._send_command({"command": "touch", "mochling_id": "mochi-1"})
	await process_frame
	_assert(played == ["pet"], "touch plays the petting purr (got %s)" % str(played))

	played.clear()
	main_node._send_command({"command": "release_touch", "mochling_id": "mochi-1"})
	await process_frame
	_assert(played.is_empty(), "release_touch stays silent")

	# A muted SoundManager keeps the wiring alive but silent.
	sm.set_muted(true)
	played.clear()
	b1["state"]["action_event_seq"] = 4
	b1["state"]["executed_action"] = {"verb": "eat", "target_id": "entity_2"}
	b1["state"]["action"] = {"verb": "eat", "target_id": "entity_2"}
	b1["state"]["action_status"] = "success"
	main_node._on_world_state_updated(_world_state("w-3", [b1]))
	await process_frame
	_assert(played.is_empty(), "muted world stays fully silent")
	sm.set_muted(false)
	sm.event_played.disconnect(played_cb)
