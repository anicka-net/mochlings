extends SceneTree

# Headless WS-4 validator for grounded micro-animation windows in MochlingView.
# Run with: godot --headless --path terrarium -s res://scripts/micro_animation_tests.gd
#
# Invariants proven here:
#   (1) idle stillness: every micro-animation timer is zero and stays zero,
#       and snapshots repeated without new events fire no false shimmer
#   (2) EAT (plain), (3) EAT with a tart taste outcome, (4) PUSH and
#       (5) LOOK at a target each open exactly one clean one-shot window that
#       decays back to zero; LOOK without a target stays still
#   (6) rest is a body posture (no spurious one-shot timers) and clears on end
#   (7) real engram feedback: memory_bank_count growth fires the write halo
#       exactly once; (8) a fresh decision with retrieved memories fires the
#       retrieve glint exactly once
#   (9) a timeline_epoch change re-adopts the bank count baseline without
#       firing a spurious memory shimmer, even when the new count is larger

var _failures: int = 0


func _state(epoch: int, seq: int, verb: String, status: String, extra: Dictionary = {}) -> Dictionary:
	var d := {
		"timeline_epoch": epoch,
		"action": {"verb": verb},
		"action_status": status,
		"action_event_seq": seq,
	}
	for key in extra.keys():
		d[key] = extra[key]
	return d


func _check(cond: bool, msg: String) -> void:
	if cond:
		print("  [PASS] " + msg)
	else:
		_failures += 1
		print("  [FAIL] " + msg)


func _all_windows_zero(moch) -> bool:
	return (
		moch._eat_animation_timer == 0.0
		and moch._push_animation_timer == 0.0
		and moch._tart_wiggle_timer == 0.0
		and moch._look_lean_timer == 0.0
		and moch._engram_write_timer == 0.0
		and moch._engram_retrieve_timer == 0.0
	)


func _init() -> void:
	print("====================================================================")
	print(" MOCHI TERRARIUM - WS-4 MICRO-ANIMATION TESTS")
	print("====================================================================")

	var moch = load("res://scripts/mochling_view.gd").new()
	root.add_child(moch)
	await process_frame

	var delta := 1.0 / 60.0

	# --- (1) IDLE STILLNESS & NO FALSE SHIMMER ---------------------------
	print("[RUN] (1) IDLE STILLNESS...")
	moch.update_from_state(_state(1, 3, "wait", "success", {"memory_bank_count": 5, "retrieved_memories": []}))
	_check(moch._prev_memory_bank_count == 5, "(1) sync adopts memory_bank_count without a shimmer")
	_check(moch._engram_write_timer == 0.0 and moch._engram_retrieve_timer == 0.0, "(1) initial sync fires no engram halo")
	for _i in range(120):
		moch._process(delta)
	_check(_all_windows_zero(moch), "(1) idle: all micro-animation timers are exactly zero after 120 frames")
	_check(not moch.eat_animation_active and not moch.push_exertion_active, "(1) idle: no eat/push presentation flags")
	moch.update_from_state(_state(1, 3, "wait", "success", {"memory_bank_count": 5, "retrieved_memories": []}))
	_check(_all_windows_zero(moch), "(1) repeated snapshot of the same event fires nothing")

	# --- (2) EAT (PLAIN) -------------------------------------------------
	print("[RUN] (2) EAT WINDOW...")
	moch.update_from_state(_state(1, 4, "eat", "success", {"action": {"verb": "eat", "target_id": "berry_a"}}))
	_check(moch._eat_animation_timer > 0.0 and moch.eat_animation_active, "(2) fresh EAT success opens the chew window")
	_check(moch._tart_wiggle_timer == 0.0, "(2) plain EAT does not fire the tart wiggle")
	for _i in range(60):
		moch._process(delta)
	_check(moch._eat_animation_timer == 0.0 and not moch.eat_animation_active, "(2) EAT window decays to exactly zero")
	moch.update_from_state(_state(1, 4, "eat", "success", {"action": {"verb": "eat", "target_id": "berry_a"}}))
	_check(moch._eat_animation_timer == 0.0, "(2) repeated EAT snapshot does not restart the window")

	# --- (3) EAT WITH TART TASTE OUTCOME ---------------------------------
	print("[RUN] (3) TART EAT WIGGLE...")
	moch.update_from_state(_state(1, 5, "eat", "success", {"action": {"verb": "eat", "target_id": "tart_pod"}, "taste_outcome": "tart"}))
	_check(moch._tart_wiggle_timer > 0.0, "(3) tart EAT opens the playful head-wiggle window")
	_check(moch._eat_animation_timer > 0.0, "(3) tart EAT still opens the chew window")
	for _i in range(45):
		moch._process(delta)
	_check(moch._tart_wiggle_timer == 0.0 and moch._eat_animation_timer == 0.0, "(3) tart wiggle and chew window decay to zero")

	# --- (4) PUSH --------------------------------------------------------
	print("[RUN] (4) PUSH WINDOW...")
	moch.update_from_state(_state(1, 6, "push", "success", {"action": {"verb": "push", "target_id": "pebble_a"}}))
	_check(moch._push_animation_timer > 0.0 and moch.push_exertion_active, "(4) fresh PUSH success opens the exertion window")
	for _i in range(40):
		moch._process(delta)
	_check(moch._push_animation_timer == 0.0 and not moch.push_exertion_active, "(4) PUSH window decays to exactly zero")

	# --- (5) LOOK AT A TARGET --------------------------------------------
	print("[RUN] (5) LOOK LEAN WINDOW...")
	moch.update_from_state(_state(1, 7, "look", "success", {"action": {"verb": "look", "target_id": "pebble_a"}}))
	_check(moch._look_lean_timer > 0.0, "(5) fresh LOOK at a target opens the curious-lean window")
	for _i in range(35):
		moch._process(delta)
	_check(moch._look_lean_timer == 0.0, "(5) LOOK lean window decays to exactly zero")
	moch.update_from_state(_state(1, 8, "look", "success", {}))
	_check(moch._look_lean_timer == 0.0, "(5) LOOK without a target stays completely still")

	# --- (6) REST POSTURE ------------------------------------------------
	print("[RUN] (6) REST POSTURE...")
	moch.update_from_state(_state(1, 9, "wait", "physiological_rest", {"execution_source": "physiology", "is_resting": true, "rest_ticks": 2}))
	_check(moch.is_resting and moch._is_sleepy_posture(), "(6) resting lowers the sleepy posture")
	_check(_all_windows_zero(moch), "(6) rest opens no spurious one-shot windows")
	for _i in range(30):
		moch._process(delta)
	moch.update_from_state(_state(1, 10, "wait", "success", {}))
	_check(not moch.is_resting and not moch._is_sleepy_posture(), "(6) rest ends and the posture returns cleanly")

	# --- (7) MEMORY WRITE SHIMMER ----------------------------------------
	print("[RUN] (7) ENGRAM WRITE SHIMMER...")
	moch.update_from_state(_state(1, 11, "wait", "success", {"memory_bank_count": 6}))
	_check(moch._engram_write_timer > 0.0, "(7) memory_bank_count growth fires the engram write halo")
	for _i in range(50):
		moch._process(delta)
	_check(moch._engram_write_timer == 0.0, "(7) engram write halo decays to exactly zero")
	moch.update_from_state(_state(1, 12, "wait", "success", {"memory_bank_count": 6}))
	_check(moch._engram_write_timer == 0.0, "(7) unchanged bank count does not re-fire the halo")

	# --- (8) ENGRAM RETRIEVE GLINT ---------------------------------------
	print("[RUN] (8) ENGRAM RETRIEVE GLINT...")
	moch.update_from_state(_state(1, 13, "wait", "success", {"retrieved_memories": [{"id": "engram_1", "similarity": 0.9, "action": "eat"}]}))
	_check(moch._engram_retrieve_timer > 0.0, "(8) fresh decision with retrieved memories fires the retrieve glint")
	for _i in range(35):
		moch._process(delta)
	_check(moch._engram_retrieve_timer == 0.0, "(8) retrieve glint decays to exactly zero")
	moch.update_from_state(_state(1, 13, "wait", "success", {"retrieved_memories": [{"id": "engram_1", "similarity": 0.9, "action": "eat"}]}))
	_check(moch._engram_retrieve_timer == 0.0, "(8) repeated snapshot does not re-fire the glint")

	# --- (9) TIMELINE EPOCH CHANGE ---------------------------------------
	print("[RUN] (9) TIMELINE EPOCH CHANGE...")
	moch.update_from_state(_state(2, 14, "wait", "success", {"presentation_sync": true, "memory_bank_count": 3}))
	_check(moch._engram_write_timer == 0.0, "(9) epoch change fires no shimmer despite the count dropping")
	_check(moch._prev_memory_bank_count == 3, "(9) bank count baseline re-adopted on epoch change")
	moch.update_from_state(_state(3, 15, "wait", "success", {"presentation_sync": true, "memory_bank_count": 12}))
	_check(moch._engram_write_timer == 0.0, "(9) epoch change fires no shimmer even when the new count is larger")
	_check(moch._prev_memory_bank_count == 12, "(9) larger historical bank adopted silently")
	moch.update_from_state(_state(3, 16, "wait", "success", {"memory_bank_count": 13}))
	_check(moch._engram_write_timer > 0.0, "(9) real growth inside the new epoch still fires the halo")

	print("====================================================================")
	if _failures == 0:
		print(" [ALL PASS] All WS-4 micro-animation tests passed successfully.")
		print("====================================================================")
		quit(0)
	else:
		print(" [FAIL] %d WS-4 micro-animation check(s) failed." % _failures)
		print("====================================================================")
		quit(1)
