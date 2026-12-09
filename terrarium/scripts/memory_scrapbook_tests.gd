extends SceneTree

# Headless validator for the Memory Scrapbook (F2 memory viewer) and the
# flick-throwable Bouncy Ball release path.
# Run with: godot --headless --path terrarium -s res://scripts/memory_scrapbook_tests.gd
#
# Covers:
# - Plain-language scrapbook captions for eat / push / look / rejected engrams
#   (factual status/delta detail still rendered underneath)
# - Empirical quirk badges: empty bank -> no badges; >= 2 matching engrams ->
#   accurate badge strings; thresholds respected (no invented traits)
# - Actor switching / empty state clears badges and captions (no cross-actor leak)
# - Flick-throw: smoothed drag vx -> end_grab "vx" key + livelier ball bounce;
#   pausing before release yields no vx; resets on grab / release / clear

var _fail_count: int = 0
var _last_command: Dictionary = {}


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


func _engram(id: String, action: String, cue: String, status: String,
		reward: float, d_hunger: float) -> Dictionary:
	return {
		"id": id,
		"cue": cue,
		"action": action,
		"target_id": "",
		"outcome": {
			"status": status,
			"delta_hunger": d_hunger,
			"delta_energy": 0.0,
			"reward": reward,
		},
		"salience": 0.5,
		"strength": 1.0,
		"retrieval_count": 0,
	}


func _make_state(actor_id: String, actor_name: String, engrams: Array,
		plane: Dictionary = {}) -> Dictionary:
	return {
		"inspected_actor": {"id": actor_id, "name": actor_name},
		"mochling": {"memory_bank_count": engrams.size(), "retrieved_memories": []},
		"recent_engrams": engrams,
		"learning_plane": plane,
	}


func _card_captions(mem: Node) -> Array:
	var texts: Array = []
	for card in mem.container_cards.get_children():
		if card is PanelContainer:
			var row: Node = card.get_child(0)
			var col: Node = row.get_child(1)
			texts.append(str(col.get_child(0).text))
	return texts


func _card_details(mem: Node) -> Array:
	var texts: Array = []
	for card in mem.container_cards.get_children():
		if card is PanelContainer:
			var row: Node = card.get_child(0)
			var col: Node = row.get_child(1)
			texts.append(str(col.get_child(1).text))
	return texts


func _run_all_tests() -> void:
	print("====================================================================")
	print(" MEMORY SCRAPBOOK & QUIRK BADGE VALIDATOR (HEADLESS) ")
	print("====================================================================")

	var main = load("res://scenes/main.tscn").instantiate()
	root.add_child(main)
	await process_frame

	var mem: Node = main.get_node("MemoryViewer")
	mem.is_visible_viewer = true
	mem.visible = true

	# ------------------------------------------------------------------
	# (1) Plain-language scrapbook captions
	# ------------------------------------------------------------------
	print("[RUN] (1) Plain-language captions for eat/push/look/rejected engrams...")
	var scrapbook := [
		_engram("eng_0001", "eat", "red circle", "success", 1.8, -0.40),
		_engram("eng_0002", "eat", "yellow square", "rejected_not_edible", 0.0, 0.0),
		_engram("eng_0003", "push", "blue circle", "success", 0.5, 0.0),
		_engram("eng_0004", "look", "green triangle", "success", 0.05, 0.0),
	]
	mem.update_memories(_make_state("mochi-1", "Mochling 1", scrapbook))
	await process_frame
	var captions := _card_captions(mem)
	_assert(captions.size() == 4, "Four engram cards rendered")
	_assert(captions.has("Ate red circle (+0.40)"), "Eat success reads 'Ate red circle (+0.40)'")
	_assert(captions.has("Tried yellow square (rejected)"), "Rejected eat reads 'Tried yellow square (rejected)'")
	_assert(captions.has("Pushed blue circle"), "Push reads 'Pushed blue circle'")
	_assert(captions.has("Looked at green triangle"), "Look reads 'Looked at green triangle'")
	var details := _card_details(mem)
	_assert(details.size() == 4 and details[1].contains("rejected: not edible"),
		"Factual outcome status still rendered underneath the caption")

	# ------------------------------------------------------------------
	# (2) Empty memory bank -> no badges, hidden strip
	# ------------------------------------------------------------------
	print("[RUN] (2) Empty bank clears badges and shows the empty state...")
	mem.update_memories(_make_state("mochi-1", "Mochling 1", []))
	await process_frame
	_assert(mem.get_quirk_badges().is_empty(), "get_quirk_badges() empty on empty bank")
	_assert(not mem._badges_row.visible, "Badge strip hidden when no badge qualifies")
	_assert(mem.engram_count() == 0, "Engram count zero after empty update")
	_assert(str(mem.container_cards.get_child(0).text).contains("No memories yet"),
		"Empty-state label rendered")

	# ------------------------------------------------------------------
	# (3) Accurate empirical badges with >= 2 matching engrams
	# ------------------------------------------------------------------
	print("[RUN] (3) Accurate badges from recorded engram counts...")
	var rich := [
		_engram("eng_0011", "eat", "red circle", "success", 1.8, -0.40),
		_engram("eng_0012", "eat", "red circle", "success", 1.8, -0.40),
		_engram("eng_0013", "eat", "yellow square", "rejected_not_edible", 0.0, 0.0),
		_engram("eng_0014", "push", "blue circle", "success", 0.5, 0.0),
		_engram("eng_0015", "push", "blue circle", "success", 0.5, 0.0),
		_engram("eng_0016", "look", "green triangle", "success", 0.05, 0.0),
		_engram("eng_0017", "look", "green triangle", "success", 0.05, 0.0),
		_engram("eng_0018", "look", "star blue", "success", 0.05, 0.0),
	]
	var rich_plane := {"consolidation_events": [{"consolidated_count": 2}]}
	mem.update_memories(_make_state("mochi-1", "Mochling 1", rich, rich_plane))
	await process_frame
	var badges: Array[String] = mem.get_quirk_badges()
	_assert(badges.has("Likes red circle (2 eats)"), "Likes badge counts the 2 positive red-circle eats")
	_assert(badges.has("Learned to avoid yellow square"), "Avoid badge from the rejected yellow-square outcome")
	_assert(badges.has("Playful pusher (2 pushes)"), "Pusher badge from 2 successful pushes")
	_assert(badges.has("Curious observer (3 looks)"), "Observer badge from 3 successful looks")
	_assert(badges.has("Consolidated (2 memories)"), "Consolidated badge from the backend consolidation audit")
	_assert(mem._badges_row.visible, "Badge strip visible when badges qualify")
	_assert(mem._badges_row.get_child_count() == badges.size(), "One rendered pill per badge")

	# ------------------------------------------------------------------
	# (4) Thresholds: single occurrences must NOT qualify count badges
	# ------------------------------------------------------------------
	print("[RUN] (4) Sub-threshold engram counts produce no badges...")
	var sparse := [
		_engram("eng_0021", "eat", "red circle", "success", 1.8, -0.40),
		_engram("eng_0022", "push", "blue circle", "success", 0.5, 0.0),
		_engram("eng_0023", "look", "green triangle", "success", 0.05, 0.0),
		_engram("eng_0024", "look", "star blue", "success", 0.05, 0.0),
	]
	mem.update_memories(_make_state("mochi-1", "Mochling 1", sparse,
		{"consolidation_events": [{"consolidated_count": 1}]}))
	await process_frame
	var sparse_badges: Array[String] = mem.get_quirk_badges()
	_assert(not sparse_badges.has("Likes red circle (1 eats)"), "Single eat does not qualify the Likes badge")
	_assert(not sparse_badges.any(func(b: String) -> bool: return b.begins_with("Playful pusher")),
		"Single push does not qualify the pusher badge")
	_assert(not sparse_badges.any(func(b: String) -> bool: return b.begins_with("Curious observer")),
		"Two looks do not qualify the observer badge")
	_assert(not sparse_badges.any(func(b: String) -> bool: return b.begins_with("Consolidated")),
		"Single consolidated engram does not qualify the Consolidated badge")

	# ------------------------------------------------------------------
	# (5) Actor switch clears badges and captions (zero cross-actor leak)
	# ------------------------------------------------------------------
	print("[RUN] (5) Actor switch clears badges cleanly...")
	mem.update_memories(_make_state("mochi-1", "Mochling 1", rich, rich_plane))
	await process_frame
	_assert(not mem.get_quirk_badges().is_empty(), "Actor A badges present before the switch")
	mem.update_memories(_make_state("mochi-2", "Mochling 2", []))
	await process_frame
	_assert(mem.get_quirk_badges().is_empty(), "Actor B empty bank clears all Actor A badges")
	_assert(not mem._badges_row.visible, "Badge strip hidden again after the switch")
	_assert(mem.engram_count() == 0, "Engram count tracks the new actor")
	_assert(mem.lbl_header.text.contains("Mochling 2"), "Header shows the new actor")
	_assert(not mem.lbl_header.text.contains("Mochling 1"), "No previous-actor leak in the header")
	var switch_captions := _card_captions(mem)
	_assert(switch_captions.is_empty(), "No stale engram cards from the previous actor")

	# ------------------------------------------------------------------
	# (6) Flick-throw Bouncy Ball release
	# ------------------------------------------------------------------
	print("[RUN] (6) Flick-throw vx on end_grab + livelier bounce...")
	var terr: Node = main.get_node("TerrariumView")
	terr.command_requested.connect(func(cmd: Dictionary) -> void: _last_command = cmd)
	var ball := {
		"id": "ball1", "shape": "circle", "color": "blue", "size": 0.5,
		"position": {"x": 12.0, "y": 6.0}, "is_movable": true,
	}
	terr.entities_data = [ball]
	var ball_screen: Vector2 = terr.sim_to_screen(Vector2(12.0, 6.0))

	var press := InputEventMouseButton.new()
	press.button_index = MOUSE_BUTTON_LEFT
	press.pressed = true
	press.position = ball_screen
	terr._gui_input(press)
	_assert(terr.is_dragging and terr.held_entity_id == "ball1", "Grab starts on the blue circle")
	_assert(terr._drag_sim_vx == 0.0, "vx reset to 0.0 on grab start")

	# Fast rightward flick: one deliberate motion event over ~0.1 s of sim travel.
	terr._drag_last_motion_time = Time.get_ticks_msec() / 1000.0 - 0.1
	var flick_pos := ball_screen + Vector2(terr.meter_to_pixels, 0.0)
	var motion := InputEventMouseMotion.new()
	motion.position = flick_pos
	terr._gui_input(motion)
	_assert(terr._drag_sim_vx > 4.0, "Smoothed drag vx exceeds the throw threshold after a fast flick (got %.2f)" % terr._drag_sim_vx)

	var release := InputEventMouseButton.new()
	release.button_index = MOUSE_BUTTON_LEFT
	release.pressed = false
	release.position = flick_pos
	terr._gui_input(release)
	_assert(str(_last_command.get("command", "")) == "end_grab", "Release emits end_grab")
	_assert(_last_command.has("vx") and absf(float(_last_command["vx"]) - 4.0) < 0.001,
		"end_grab carries snapped clamped vx=4.0 after the flick (got %s)" % str(_last_command.get("vx", "missing")))
	_assert(terr._entity_bounce.has("ball1"), "Released ball triggers a bounce")
	var bounce: Dictionary = terr._entity_bounce.get("ball1", {})
	_assert(absf(float(bounce.get("y", 0.0)) + 18.0) < 0.001, "Flick bounce starts higher (y=-18.0)")
	_assert(absf(float(bounce.get("vy", 0.0)) + 230.0) < 0.001, "Flick bounce is livelier (vy=-230.0)")
	_assert(terr._drag_sim_vx == 0.0, "vx reset to 0.0 on release")
	_assert(not terr.is_dragging, "Drag state cleared on release")

	# Pause before release: decayed vx must NOT throw the ball.
	press.position = terr.sim_to_screen(terr._get_ent_pos(ball))
	press.pressed = true
	terr._gui_input(press)
	terr._drag_sim_vx = 2.0
	terr._process(0.6)
	_assert(terr._drag_sim_vx < 0.35, "Paused drag decays below the throw threshold (got %.3f)" % terr._drag_sim_vx)
	release.position = terr.sim_to_screen(terr._get_ent_pos(ball))
	release.pressed = false
	terr._gui_input(release)
	_assert(str(_last_command.get("command", "")) == "end_grab", "Plain release emits end_grab")
	_assert(not _last_command.has("vx"), "Paused release omits the vx key (plain drop)")
	terr._entity_bounce.clear()

	# Leftward flick throws with negative vx.
	press.position = terr.sim_to_screen(terr._get_ent_pos(ball))
	press.pressed = true
	terr._gui_input(press)
	terr._drag_last_motion_time = Time.get_ticks_msec() / 1000.0 - 0.1
	motion.position = terr.sim_to_screen(terr._get_ent_pos(ball)) - Vector2(terr.meter_to_pixels, 0.0)
	terr._gui_input(motion)
	terr._drag_last_motion_time = Time.get_ticks_msec() / 1000.0 - 0.1
	motion.position = terr.sim_to_screen(terr._get_ent_pos(ball)) - Vector2(terr.meter_to_pixels * 2.0, 0.0)
	terr._gui_input(motion)
	release.position = motion.position
	release.pressed = false
	terr._gui_input(release)
	_assert(_last_command.has("vx") and absf(float(_last_command["vx"]) + 4.0) < 0.001,
		"Leftward flick releases with vx=-4.0 (got %s)" % str(_last_command.get("vx", "missing")))

	# clear_local_interactions resets the flick state.
	terr._drag_sim_vx = 3.0
	terr.clear_local_interactions()
	_assert(terr._drag_sim_vx == 0.0, "clear_local_interactions resets _drag_sim_vx to 0.0")
	_assert(not terr.is_dragging and terr.held_entity_id == "", "clear_local_interactions clears the drag")

	print("====================================================================")
	if _fail_count == 0:
		print(" [ALL PASS] All memory scrapbook, quirk badge and flick-throw tests passed!")
		quit(0)
	else:
		printerr(" [FAIL] Failed tests count: ", _fail_count)
		quit(1)
