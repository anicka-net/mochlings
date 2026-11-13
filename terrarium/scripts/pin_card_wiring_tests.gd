extends SceneTree

# Headless tests for the ambient notebook pin + ExplanationCard wiring in
# TerrariumView (Living Lab Modes 1 and 2).
# Run with: godot --headless --path terrarium -s scripts/pin_card_wiring_tests.gd
#
# Contract under test:
# - The pin appears only for non-quiet assembled ExplanationEvents and is the
#   single uniform notebook_pin glyph.
# - The hover title is rendered strictly from the runtime key registry loaded
#   from explanation_events.json (no GDScript copy of claim text).
# - open/close place the card via place_card_avoiding; Esc/[x] dismiss.
# - The selected actor's envelope explanation is used; a top-level explanation
#   is only joined when the selected envelope is the frame's primary actor.

const EVENTS_PATH := "res://art/guides/living-lab/explanation_events.json"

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
	print("=== Running Pin/Card Wiring Headless Tests ===")
	call_deferred("_run_all")


func _load_events() -> Dictionary:
	var raw := FileAccess.get_file_as_string(EVENTS_PATH)
	var parsed = JSON.parse_string(raw)
	return parsed if parsed is Dictionary else {}


func _base_state() -> Dictionary:
	return {
		"sim_time": 1.0,
		"tick": 10,
		"timeline_epoch": 1,
		"presentation_sync": false,
		"is_paused": false,
		"habitat_profile": "flat_debug",
		"bounds": {"width": 16.0, "height": 12.0},
		"nest": {"x": 2.5, "y": 2.5, "radius": 1.8},
		"day_cycle": {"illumination": 1.0, "is_night": false},
		"mochling": {
			"id": "mochling_0",
			"position": {"x": 6.0, "y": 6.0},
			"velocity": {"x": 0.0, "y": 0.0},
			"facing": {"x": 1.0, "y": 0.0},
			"posture": "idle",
			"locomotion_state": "idle",
		},
		"entities": [],
	}


func _run_all() -> void:
	var doc := _load_events()
	_assert(not doc.is_empty(), "explanation_events.json loads from the packaged resource tree")
	var events: Array = doc.get("events", [])
	var notable_ev: Dictionary = {}
	var quiet_ev: Dictionary = {}
	for ev in events:
		if str(ev.get("severity", "")) == "quiet" and quiet_ev.is_empty():
			quiet_ev = ev
		elif str(ev.get("severity", "")) != "quiet" and notable_ev.is_empty():
			notable_ev = ev
	_assert(not notable_ev.is_empty(), "found a notable event fixture")
	_assert(not quiet_ev.is_empty(), "found a quiet event fixture")

	var main_packed: PackedScene = load("res://scenes/main.tscn")
	var main_inst: Node = main_packed.instantiate()
	root.add_child(main_inst)
	await process_frame
	var view: Control = main_inst.get_node("TerrariumView")

	_test_pin_lifecycle(view, notable_ev, quiet_ev, doc)
	_test_card_open_close(view, notable_ev)
	_test_actor_envelope_selection(view, notable_ev)

	main_inst.free()
	print("=== Pin/Card Wiring Summary: %d passed, %d failed ===" % [_passes, _failures])
	quit(1 if _failures > 0 else 0)


func _test_pin_lifecycle(view: Control, notable_ev: Dictionary, quiet_ev: Dictionary, doc: Dictionary) -> void:
	print("\n--- Test 1: ambient pin lifecycle (notable vs quiet) ---")
	_assert(not view.has_explanation_event(), "no explanation event before any frame")

	view.update_world_state(_base_state())
	_assert(not view.has_explanation_event(), "frame without explanation carries no event")
	_assert(not view.is_ambient_pin_visible(), "no pin without an event")
	_assert(view.get_ambient_pin_title() == "", "no hover title without an event")

	var state := _base_state()
	state["explanation"] = notable_ev.duplicate(true)
	view.update_world_state(state)
	_assert(view.has_explanation_event(), "notable event is extracted from the frame")
	_assert(view.get_ambient_pin_glyph() == "notebook_pin",
		"notable event uses the single uniform notebook_pin glyph")
	var expected_title := str(view.get_explanation_card().format_from_keys(
		doc.get("keys", {}), str(notable_ev.get("title_key", "")), notable_ev.get("parameters", {})))
	_assert(view.get_ambient_pin_title() == expected_title,
		"hover title is rendered strictly from the runtime key registry")
	_assert(not view.get_ambient_pin_title().is_empty(), "hover title is non-empty for a notable event")

	# Quiet ticks are silent: no pin, no title.
	var quiet_state := _base_state()
	quiet_state["explanation"] = quiet_ev.duplicate(true)
	view.update_world_state(quiet_state)
	_assert(view.has_explanation_event(), "quiet event is still carried (card can inspect it)")
	_assert(view.get_ambient_pin_glyph() == "none", "quiet tick draws no ambient pin")
	_assert(view.get_ambient_pin_title() == "", "quiet tick has no hover title")


func _test_card_open_close(view: Control, notable_ev: Dictionary) -> void:
	print("\n--- Test 2: ExplanationCard open/close wiring ---")
	var state := _base_state()
	state["explanation"] = notable_ev.duplicate(true)
	view.update_world_state(state)

	_assert(not view.is_explanation_card_open(), "card starts closed")
	_assert(view.open_explanation_card(), "open_explanation_card succeeds with a carried event")
	var card: Control = view.get_explanation_card()
	_assert(view.is_explanation_card_open(), "card is open after open_explanation_card")
	_assert(card.get_global_rect().size.x > 0.0 and card.get_global_rect().size.y > 0.0,
		"card has a real placed rect (place_card_avoiding ran)")
	_assert(str(card.get_title_text()) != "", "card rendered a title from the key registry")

	# [x] button and Esc both route through dismiss_card.
	card.dismiss_card()
	_assert(not view.is_explanation_card_open(), "dismiss_card ([x]/Esc path) closes the card")

	view.open_explanation_card()
	_assert(view.is_explanation_card_open(), "card reopens after dismissal")
	view.close_explanation_card()
	_assert(not view.is_explanation_card_open(), "close_explanation_card closes the card")

	# No event -> open must fail honestly instead of showing an empty card.
	view.update_world_state(_base_state())
	_assert(not view.open_explanation_card(), "open fails honestly with no carried event")


func _test_actor_envelope_selection(view: Control, notable_ev: Dictionary) -> void:
	print("\n--- Test 3: population-frame envelope selection (no wrong-actor join) ---")
	view.set_selected_mochling_id("mochi-2")

	# Envelope explanation for the selected actor wins over the top-level one.
	var env_ev := notable_ev.duplicate(true)
	env_ev["event_id"] = "envelope-event"
	var other_ev := notable_ev.duplicate(true)
	other_ev["event_id"] = "top-level-event"
	var pop := _base_state()
	pop["mochlings"] = [
		{"id": "mochi-1", "state": {}, "explanation": other_ev},
		{"id": "mochi-2", "state": {}, "explanation": env_ev},
	]
	view.update_world_state(pop)
	_assert(str(view.get_explanation_event().get("event_id", "")) == "envelope-event",
		"selected actor's envelope explanation is used")

	# Top-level explanation is only joined for the primary actor.
	view.set_selected_mochling_id("mochi-1")
	view.update_world_state(pop)
	_assert(str(view.get_explanation_event().get("event_id", "")) == "top-level-event",
		"primary actor may join the top-level explanation")

	# A non-primary actor must never inherit the primary's top-level explanation.
	view.set_selected_mochling_id("mochi-2")
	var pop_no_env := _base_state()
	pop_no_env["mochlings"] = [
		{"id": "mochi-1", "state": {}, "explanation": other_ev},
		{"id": "mochi-2", "state": {}},
	]
	pop_no_env["explanation"] = other_ev
	view.update_world_state(pop_no_env)
	_assert(not view.has_explanation_event(),
		"non-primary actor without its own envelope gets no wrong-actor explanation")
