extends SceneTree

# Headless validator for the creature selector component.
# Run with: godot --headless --path terrarium -s res://scripts/creature_selector_tests.gd
# Covers:
#   (a) Initial selection: unknown requested ID falls back to first actor, emits signal once
#   (b) Unchanged update: repeated calls with identical data do not re-emit signal or rebuild controls unnecessarily
#   (c) User selection: manual selection updates local selection state and emits signal
#   (d) Actor removal: removing currently selected actor falls back to first available actor and emits signal
#   (e) Empty list: empty records array clears selection and emits empty signal
#   (f) Stale clicks / removed actors: attempting to select an actor not in the records is ignored
#   (g) Duplicate / stable update: updating with identical actors and explicit selection preserves state without spurious signals

var _signals_received: Array = []

func _init() -> void:
	print("====================================================================")
	print(" CREATURE SELECTOR VALIDATOR (HEADLESS)")
	print("====================================================================")

	var selector_script = load("res://scripts/creature_selector.gd")
	var selector = selector_script.new()
	root.add_child(selector)
	await process_frame

	selector.creature_selected.connect(_on_creature_selected)

	# ------------------------------------------------------------------
	# (a) INITIAL SELECTION: unknown requested ID falls back to first actor
	# ------------------------------------------------------------------
	print("[RUN] (a) INITIAL SELECTION (fallback to first available)...")
	_signals_received.clear()
	var records_a = [
		{"id": "mochi-1", "name": "Mochi Alpha"},
		{"id": "mochi-2", "name": "Mochi Beta"}
	]
	selector.update_creatures(records_a, "non-existent-id")
	if selector.get_selected_id() != "mochi-1":
		_fail("(a) Expected fallback to mochi-1, got: " + selector.get_selected_id())
		return
	if _signals_received.size() != 1 or _signals_received[0] != "mochi-1":
		_fail("(a) Expected single creature_selected signal for mochi-1, got: " + str(_signals_received))
		return
	if selector.get_creature_count() != 2:
		_fail("(a) Expected 2 creatures, got: " + str(selector.get_creature_count()))
		return
	print("  [PASS] (a) Fallback to first actor succeeded, signal emitted once.")

	# ------------------------------------------------------------------
	# (b) UNCHANGED UPDATE: identical records and same selected ID
	# ------------------------------------------------------------------
	print("[RUN] (b) UNCHANGED UPDATE (no spurious signals)...")
	_signals_received.clear()
	selector.update_creatures(records_a, "mochi-1")
	if selector.get_selected_id() != "mochi-1":
		_fail("(b) Selection changed unexpectedly to: " + selector.get_selected_id())
		return
	if _signals_received.size() != 0:
		_fail("(b) Expected 0 signals on unchanged update, got: " + str(_signals_received))
		return
	print("  [PASS] (b) Unchanged update emitted 0 signals, preserved selection.")

	# ------------------------------------------------------------------
	# (c) USER SELECTION: manual click / selection
	# ------------------------------------------------------------------
	print("[RUN] (c) USER SELECTION (select second actor)...")
	_signals_received.clear()
	selector.select_creature("mochi-2")
	if selector.get_selected_id() != "mochi-2":
		_fail("(c) Expected mochi-2, got: " + selector.get_selected_id())
		return
	if _signals_received.size() != 1 or _signals_received[0] != "mochi-2":
		_fail("(c) Expected signal for mochi-2, got: " + str(_signals_received))
		return

	# Clicking already selected creature should do nothing
	selector.select_creature("mochi-2")
	if _signals_received.size() != 1:
		_fail("(c) Expected no duplicate signal when clicking already selected creature")
		return
	print("  [PASS] (c) User selection updated state and emitted signal once.")

	# ------------------------------------------------------------------
	# (d) ACTOR REMOVAL: removing selected actor falls back to first available
	# ------------------------------------------------------------------
	print("[RUN] (d) ACTOR REMOVAL (selected actor removed)...")
	_signals_received.clear()
	# Now only mochi-1 remains
	var records_d = [
		{"id": "mochi-1", "name": "Mochi Alpha"}
	]
	selector.update_creatures(records_d, "")
	if selector.get_selected_id() != "mochi-1":
		_fail("(d) Expected fallback to mochi-1 after mochi-2 removed, got: " + selector.get_selected_id())
		return
	if _signals_received.size() != 1 or _signals_received[0] != "mochi-1":
		_fail("(d) Expected signal for mochi-1 on removal fallback, got: " + str(_signals_received))
		return
	print("  [PASS] (d) Actor removal safely triggered fallback and signal.")

	# ------------------------------------------------------------------
	# (e) EMPTY LIST: empty records array clears selection
	# ------------------------------------------------------------------
	print("[RUN] (e) EMPTY LIST (clear selection)...")
	_signals_received.clear()
	selector.update_creatures([], "")
	if selector.get_selected_id() != "":
		_fail("(e) Expected empty selection, got: " + selector.get_selected_id())
		return
	if selector.get_creature_count() != 0:
		_fail("(e) Expected 0 creatures count, got: " + str(selector.get_creature_count()))
		return
	if _signals_received.size() != 1 or _signals_received[0] != "":
		_fail("(e) Expected signal with empty string, got: " + str(_signals_received))
		return
	print("  [PASS] (e) Empty list cleared selection and emitted empty string signal.")

	# ------------------------------------------------------------------
	# (f) STALE CLICKS: attempting to select actor not in list is ignored
	# ------------------------------------------------------------------
	print("[RUN] (f) STALE CLICKS / UNKNOWN ID SELECTION...")
	_signals_received.clear()
	var records_f = [
		{"id": "mochi-1", "name": "Mochi Alpha"},
		{"id": "mochi-2", "name": "Mochi Beta"}
	]
	selector.update_creatures(records_f, "mochi-1")
	_signals_received.clear()
	# Attempt to click an old or non-existent creature
	selector.select_creature("mochi-999")
	if selector.get_selected_id() != "mochi-1":
		_fail("(f) Selection should remain mochi-1, got: " + selector.get_selected_id())
		return
	if _signals_received.size() != 0:
		_fail("(f) Stale click should not emit signal, got: " + str(_signals_received))
		return
	print("  [PASS] (f) Stale / invalid selection safely ignored.")

	# ------------------------------------------------------------------
	# (g) DUPLICATE UPDATE: repeated update with unchanged selection
	# ------------------------------------------------------------------
	print("[RUN] (g) DUPLICATE UPDATE (explicit requested selection unchanged)...")
	_signals_received.clear()
	selector.update_creatures(records_f, "mochi-1")
	selector.update_creatures(records_f, "mochi-1")
	selector.update_creatures(records_f, "mochi-1")
	if _signals_received.size() != 0:
		_fail("(g) Repeated identical updates should emit 0 signals, got: " + str(_signals_received))
		return
	print("  [PASS] (g) Repeated updates produce zero spurious signals.")

	# Reviewer regressions: invalid explicit selection must not preserve a different
	# prior selection; keyboard controls and actual toggle clicks must stay usable.
	selector.select_creature("mochi-2")
	_signals_received.clear()
	selector.update_creatures(records_f, "missing")
	if selector.get_selected_id() != "mochi-1" or _signals_received != ["mochi-1"]:
		_fail("(h) Unknown explicit ID must fall back to first actor after a prior selection")
		return
	var first_button: Button = selector.get_button_for_id("mochi-1")
	if first_button.focus_mode != Control.FOCUS_ALL:
		_fail("(h) Selector buttons must support keyboard focus")
		return
	first_button.button_pressed = false
	first_button.pressed.emit()
	if not first_button.button_pressed:
		_fail("(h) Clicking the selected toggle must keep its selected appearance")
		return
	selector.update_creatures([records_f[0], records_f[0], records_f[1]], "mochi-1")
	if selector.get_creature_count() != 2 or selector.get_child_count() != 2:
		_fail("(h) Duplicate identities must not create duplicate controls")
		return
	var retained_button = selector.get_button_for_id("mochi-1")
	selector.update_creatures(records_f, "mochi-1")
	if selector.get_button_for_id("mochi-1") != retained_button:
		_fail("(h) Unchanged records must reuse their controls")
		return
	print("  [PASS] (h) Unknown-ID fallback, keyboard focus, actual toggle and duplicate identities.")

	print("====================================================================")
	# Maximum-length custom names must fit the compact toolbar and remain readable in a tooltip.
	var long_name := "Shalumarinovethalumarinov"
	selector.update_creatures([{"id": "mochi-1", "name": long_name}], "mochi-1")
	await process_frame
	await process_frame
	var named_button: Button = selector.get_button_for_id("mochi-1")
	if named_button.size.x > 100 or not named_button.tooltip_text.contains(long_name):
		_fail("Long creature name overflowed the selector or lost its tooltip")
		return

	# ------------------------------------------------------------------
	# (i) SCALABLE DROPDOWN MODE (4..6 creatures fit compact toolbar)
	# ------------------------------------------------------------------
	print("[RUN] (i) SCALABLE DROPDOWN MODE (6 creatures)...")
	_signals_received.clear()
	var records_six := []
	var six_names := ["Clover", "Pippin", "Hazel", "Sprout", "Willow", "Bramble"]
	for idx in range(six_names.size()):
		records_six.append({"id": "mochi-%d" % (idx + 1), "name": six_names[idx]})
	selector.update_creatures(records_six, "mochi-4")
	if not selector.is_compact_dropdown_mode():
		_fail("(i) Expected compact dropdown mode for 6 creatures")
		return
	if selector.get_selected_id() != "mochi-4":
		_fail("(i) Expected mochi-4 selected, got: " + selector.get_selected_id())
		return
	var dd: OptionButton = selector.get_dropdown()
	if dd == null or dd.item_count != 6 or dd.selected != 3:
		_fail("(i) Dropdown item_count or selected index mismatch")
		return
	if not dd.get_item_text(3).contains("Sprout"):
		_fail("(i) Expected Sprout in dropdown label, got: " + dd.get_item_text(3))
		return
	selector.select_next()
	if selector.get_selected_id() != "mochi-5":
		_fail("(i) select_next failed, got: " + selector.get_selected_id())
		return
	selector.select_prev()
	if selector.get_selected_id() != "mochi-4":
		_fail("(i) select_prev failed, got: " + selector.get_selected_id())
		return
	print("  [PASS] (i) Compact dropdown + prev/next verified for 6 creatures: " + dd.get_item_text(dd.selected))

	print(" [ALL PASS] All creature selector tests passed.")
	print("====================================================================")
	selector.queue_free()
	quit(0)


func _on_creature_selected(cid: String) -> void:
	_signals_received.append(cid)


func _fail(reason: String) -> void:
	push_error("TEST FAILED: " + reason)
	print("  [FAIL] " + reason)
	quit(1)
