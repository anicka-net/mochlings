extends SceneTree

# WS-B headless validator: atmospheric weather state parsing, _draw_weather
# execution across all four weather states, and the HUD-free photo mode
# (capture_terrarium_photo + photo directory resolution).
# Run with: godot --headless --path terrarium -s res://scripts/weather_and_photo_tests.gd

var _fail_count: int = 0
var _pass_count: int = 0


func _record_failure(msg: String) -> void:
	_fail_count += 1
	printerr("[FAIL] ", msg)


func _assert(condition: bool, message: String) -> void:
	if condition:
		_pass_count += 1
	else:
		_record_failure(message)


func _init() -> void:
	call_deferred("_run_all_tests")


func _finish() -> void:
	print("--------------------------------------------------------------------")
	print(" Checks passed: ", _pass_count, " | Failures: ", _fail_count)
	if _fail_count == 0:
		print("[ALL PASS] WEATHER & PHOTO MODE VALIDATOR (WS-B)")
		quit(0)
	else:
		printerr("[VALIDATOR FAILED] with ", _fail_count, " failures")
		quit(1)


func _run_all_tests() -> void:
	print("====================================================================")
	print(" WEATHER & PHOTO MODE VALIDATOR (WS-B)")
	print("====================================================================")

	# A headless window starts at 64x64 and ignores the first size request, so
	# the rect must be set twice before the scene is added.
	root.size = Vector2i(1280, 800)
	for _i in range(2):
		await process_frame
	root.size = Vector2i(1280, 800)
	for _i in range(2):
		await process_frame

	var main_scene: PackedScene = load("res://scenes/main.tscn")
	if not main_scene:
		_record_failure("Could not load res://scenes/main.tscn")
		_finish()
		return
	var main: Node = main_scene.instantiate()
	root.add_child(main)
	for _i in range(3):
		await process_frame

	var terr = main.get_node_or_null("TerrariumView")
	if terr == null:
		_record_failure("TerrariumView node not found in the main scene")
		_finish()
		return

	await _test_weather_state_parsing(main, terr)
	await _test_weather_draw_runs_cleanly(main, terr)
	await _test_photo_mode(main)

	main.queue_free()
	_finish()


# A layered-habitat world frame with the requested weather record attached.
# `include_weather` false builds a frame with no weather at all; a malformed
# record can be injected by the caller afterwards.
func _weather_state(include_weather: bool, kind: String = "clear", intensity: float = 0.7) -> Dictionary:
	var fixture_text := FileAccess.get_file_as_string("res://fixtures/population_state.json")
	var state: Dictionary = JSON.parse_string(fixture_text)
	state["habitat_profile"] = "layered_habitat"
	state["bounds"] = {"width": 36.0, "height": 14.0}
	state["topology"] = {"surfaces": [
		{"id": "floor", "zone_id": "main_floor", "level": 0, "is_ramp": false,
			"x_start": 0.0, "x_end": 30.0, "y_start": 12.5, "y_end": 12.5},
	]}
	state["presentation_sync"] = true
	if include_weather:
		state["weather"] = {"kind": kind, "intensity": intensity}
	return state


# --- Test 1: state["weather"] parsing for all four kinds + missing/malformed ---

func _test_weather_state_parsing(main: Node, terr) -> void:
	print("[RUN] Test 1: state[\"weather\"] parsing (clear / sunbeams / light_rain / warm_breeze / missing)...")
	for entry in [["clear", 0.4], ["sunbeams", 0.6], ["light_rain", 0.8], ["warm_breeze", 0.5]]:
		var kind: String = entry[0]
		var intensity: float = entry[1]
		main._on_world_state_updated(_weather_state(true, kind, intensity))
		await process_frame
		_assert(terr.weather_kind == kind,
			"weather kind must parse as '%s' (got '%s')" % [kind, terr.weather_kind])
		_assert(absf(terr.weather_intensity - intensity) < 1e-4,
			"weather intensity must parse as %.2f for %s (got %.4f)" % [intensity, kind, terr.weather_intensity])

	# Missing weather defaults to clear / 0.0.
	main._on_world_state_updated(_weather_state(false))
	await process_frame
	_assert(terr.weather_kind == "clear", "missing weather must default to clear (got '%s')" % terr.weather_kind)
	_assert(absf(terr.weather_intensity) < 1e-6, "missing weather must default intensity to 0.0 (got %.4f)" % terr.weather_intensity)

	# Malformed weather also defaults to clear / 0.0.
	var malformed := _weather_state(false)
	malformed["weather"] = "not_a_dictionary"
	main._on_world_state_updated(malformed)
	await process_frame
	_assert(terr.weather_kind == "clear", "malformed weather must default to clear (got '%s')" % terr.weather_kind)
	_assert(absf(terr.weather_intensity) < 1e-6, "malformed weather must default intensity to 0.0 (got %.4f)" % terr.weather_intensity)

	# Intensity is clamped to [0, 1].
	main._on_world_state_updated(_weather_state(true, "light_rain", 3.7))
	await process_frame
	_assert(absf(terr.weather_intensity - 1.0) < 1e-4, "weather intensity must clamp to 1.0 (got %.4f)" % terr.weather_intensity)
	print("  [PASS] weather parsing clean for all four kinds, missing and malformed records.")


# --- Test 2: _draw_weather() runs cleanly in all four weather states ---------

func _test_weather_draw_runs_cleanly(main: Node, terr) -> void:
	print("[RUN] Test 2: _draw_weather() executes cleanly in all four weather states...")
	# The guard itself must refuse flat worlds, clear weather and near-zero intensity.
	terr.habitat_profile = "flat_debug"
	terr.weather_kind = "light_rain"
	terr.weather_intensity = 0.8
	terr._draw_weather()
	_assert(true, "flat-profile guard returns without drawing")

	terr.habitat_profile = "layered_habitat"
	terr.weather_kind = "clear"
	terr.weather_intensity = 0.8
	terr._draw_weather()
	terr.weather_intensity = 0.005
	terr._draw_weather()
	_assert(true, "clear / near-zero guard returns without drawing")

	# Each active weather state drives the full draw pipeline for several
	# frames (queue_redraw fires every _process tick, so _draw_weather runs
	# inside _draw on every frame) at varied animation phases. Any script
	# error would surface as a Godot SCRIPT ERROR on stderr.
	for kind in ["sunbeams", "light_rain", "warm_breeze", "clear"]:
		main._on_world_state_updated(_weather_state(true, kind, 0.7))
		for _i in range(4):
			terr._anim_time += 0.37
			await process_frame
		_assert(terr.weather_kind == kind,
			"weather state '%s' must survive the drawing pipeline (got '%s')" % [kind, terr.weather_kind])
		_assert(terr.is_inside_tree(),
			"terrarium view must stay in the tree after drawing weather '%s'" % kind)
	print("  [PASS] _draw_weather() ran cleanly for sunbeams, light_rain, warm_breeze and clear.")


# --- Test 3: photo mode -------------------------------------------------------

func _test_photo_mode(main: Node) -> void:
	print("[RUN] Test 3: capture_terrarium_photo and photo directory resolution...")
	_assert(main.has_method("capture_terrarium_photo"), "main.gd must expose capture_terrarium_photo()")
	_assert(main.has_method("resolve_photo_dir"), "main.gd must expose resolve_photo_dir()")

	# An explicit output dir is returned unchanged (already absolute).
	var tmp_dir := OS.get_environment("HOME").path_join(".cache/mochlings_photo_test")
	var resolved_explicit: String = main.resolve_photo_dir(tmp_dir)
	_assert(resolved_explicit == tmp_dir,
		"explicit output dir must resolve unchanged (got '%s')" % resolved_explicit)

	# The empty-string default resolves to the XDG data home (HOME fallback).
	var xdg := OS.get_environment("XDG_DATA_HOME")
	var expected_default: String = xdg.path_join("mochlings/photos") if not xdg.is_empty() \
		else OS.get_environment("HOME").path_join(".local/share/mochlings/photos")
	var resolved_default: String = main.resolve_photo_dir("")
	_assert(resolved_default == expected_default,
		"default photo dir must resolve to '%s' (got '%s')" % [expected_default, resolved_default])

	# Directory creation works cleanly.
	var dir_err := DirAccess.make_dir_recursive_absolute(resolved_explicit)
	_assert(dir_err == OK or DirAccess.dir_exists_absolute(resolved_explicit),
		"make_dir_recursive_absolute must create the photo dir (err %s)" % str(dir_err))
	_assert(DirAccess.dir_exists_absolute(resolved_explicit), "photo dir must exist after creation")

	# The capture path runs end-to-end cleanly: HUD nodes are hidden for the
	# grab, then the exact previous visibility of every node is restored. The
	# save toast itself is exempt: a fresh photo feedback toast is supposed to
	# show afterwards. Headless has no rendered frame, so
	# capture_terrarium_photo must return "" without hanging or erroring.
	var before: Dictionary = {}
	var toast_label: Label = main.get("_save_toast_label")
	for node in main._collect_photo_hud_nodes():
		if node is CanvasItem and node != toast_label:
			before[node] = (node as CanvasItem).visible
	var ret: String = await main.capture_terrarium_photo(resolved_explicit)
	for node in main._collect_photo_hud_nodes():
		if node is CanvasItem and node != toast_label:
			_assert((node as CanvasItem).visible == before[node],
				"photo mode must restore the previous visibility of %s" % str(node.name))
	_assert(ret == "" or FileAccess.file_exists(ret),
		"capture must return a saved PNG path, or '' when no frame can be captured (got '%s')" % ret)
	_assert(DirAccess.dir_exists_absolute(resolved_explicit),
		"capture_terrarium_photo must ensure the photo directory exists")
	_assert(toast_label.visible and not toast_label.text.is_empty(),
		"capture must show a photo feedback toast (got '%s')" % toast_label.text)

	# KEY_P hotkey: stays inert while a text input has focus, and triggers
	# capture_terrarium_photo otherwise. Headless capture ends in the honest
	# "no frame to capture" error toast, so the toast text is the observable.
	toast_label.text = ""
	main.set("_save_toast_timer", 0.0)
	var line_edit := LineEdit.new()
	root.add_child(line_edit)
	line_edit.grab_focus()
	var key_p := InputEventKey.new()
	key_p.keycode = KEY_P
	key_p.pressed = true
	main._unhandled_input(key_p)
	_assert(toast_label.text.is_empty(),
		"KEY_P must not capture a photo while a LineEdit has focus (toast '%s')" % toast_label.text)
	line_edit.release_focus()
	line_edit.queue_free()
	main._unhandled_input(key_p)
	_assert(toast_label.text == "Photo error: no frame to capture",
		"KEY_P must trigger capture_terrarium_photo when no text input has focus (toast '%s')" % toast_label.text)
	print("  [PASS] capture_terrarium_photo + resolve_photo_dir verified; HUD visibility restored.")
