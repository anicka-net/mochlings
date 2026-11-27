extends SceneTree

# Headless validator for the F1 Science telemetry overlay (layout + scrolling).
# Run with: godot --headless --path terrarium -s res://scripts/science_panel_tests.gd
#
# Covers the reported defect (content growing past the panel and off the screen) and the
# regression risks of the fix: viewport bounds at several logical sizes, overflow scrolling,
# wheel ownership, long names, repeated updates while scrolled, F1 behaviour, actor selection
# and the preserved CRT styling. Telemetry semantics are not exercised here; they are covered
# by the existing telemetry tests.

const VIEWPORT_SIZES := {
	"1280x800": Vector2i(1280, 800),
	"1024x600": Vector2i(1024, 600),
	"800x600": Vector2i(800, 600),
	"640x400": Vector2i(640, 400),
}

var _panel: PanelContainer
var _scroll: ScrollContainer
var _vbox: VBoxContainer
var _view: Control

func _fail(msg: String) -> void:
	printerr("[FAIL] ", msg)
	quit(1)

func _init() -> void:
	print("====================================================================")
	print(" SCIENCE (F1) PANEL LAYOUT VALIDATOR")
	print("====================================================================")

	var main_scene: PackedScene = load("res://scenes/main.tscn")
	if not main_scene:
		_fail("could not load res://scenes/main.tscn")
		return
	# A headless window starts at 64x64 and ignores the first size request, so the GUI hit
	# tests below need a real window rect set twice before the scene is added.
	root.size = Vector2i(1280, 800)
	for _i in range(2):
		await process_frame
	root.size = Vector2i(1280, 800)
	for _i in range(2):
		await process_frame
	var main_node: Node = main_scene.instantiate()
	root.add_child(main_node)
	for _i in range(3):
		await process_frame

	_panel = main_node.get_node_or_null("DebugOverlay")
	if _panel == null:
		_fail("DebugOverlay node not found")
		return
	_scroll = _panel.get_node_or_null("Scroll")
	if _scroll == null:
		_fail("DebugOverlay/Scroll (ScrollContainer) not found — the telemetry would overflow the panel")
		return
	if not (_scroll is ScrollContainer):
		_fail("DebugOverlay/Scroll is not a ScrollContainer")
		return
	_vbox = _scroll.get_node_or_null("VBox")
	if _vbox == null:
		_fail("DebugOverlay/Scroll/VBox not found")
		return
	_view = main_node.get_node_or_null("TerrariumView")
	if _view == null:
		_fail("TerrariumView node not found")
		return

	# (a) STRUCTURE: every telemetry node still exists under the scroll container, and the
	# overlay keeps its designed rect (hidden panels are not sorted until shown, so show it
	# through its own toggle, which keeps `visible` and `is_visible_overlay` in step).
	_panel.toggle_overlay()
	for _i in range(3):
		await process_frame
	if not _panel.visible or not _panel.is_visible_overlay:
		_fail("toggle_overlay must show the Science overlay")
		return

	print("[RUN] (a) STRUCTURE & DESIGNED RECT...")
	for path in ["VBox/HeaderLabel", "VBox/ModelInfoLabel", "VBox/LatencyLabel",
			"VBox/WorkingStateLabel", "VBox/ActionProbsText", "VBox/PhysioGrid/EnergyBar",
			"VBox/PhysioGrid/HungerBar", "VBox/PhysioGrid/FatigueBar", "VBox/PhysioGrid/CuriosityBar"]:
		if _scroll.get_node_or_null(path) == null:
			_fail("missing telemetry node Scroll/%s" % path)
			return
	if _scroll.horizontal_scroll_mode != ScrollContainer.SCROLL_MODE_DISABLED:
		_fail("horizontal scrolling must stay disabled so long lines wrap, not slide sideways")
		return
	if absf(_panel.size.x - 364.0) > 1.0:
		_fail("designed panel width changed: %f" % _panel.size.x)
		return
	if absf(_panel.size.y - 404.0) > 1.0:
		_fail("designed panel height changed: %f" % _panel.size.y)
		return
	if _scroll.size.y <= 1.0:
		_fail("scroll container was not fitted by the panel: %s" % str(_scroll.size))
		return
	print("  [PASS] (a) telemetry nodes live under Scroll; panel keeps its 364x404 rect.")

	# (b) VIEWPORT BOUNDS at several logical sizes: the panel never leaves the viewport and
	# never shrinks below something usable. `content_scale_size` is the logical window size
	# that the stretch transform maps the display onto, so this is also the resize path.
	print("[RUN] (b) VIEWPORT BOUNDS...")
	_panel.update_telemetry(_normal_telemetry())
	for label in VIEWPORT_SIZES.keys():
		var target: Vector2i = VIEWPORT_SIZES[label]
		root.content_scale_size = target
		for _i in range(3):
			await process_frame
		var vp: Rect2 = _panel.get_viewport_rect()
		var rect: Rect2 = _panel.get_global_rect()
		if rect.position.x < -0.5 or rect.position.y < -0.5:
			_fail("(%s) panel starts outside the viewport: %s" % [label, str(rect)])
			return
		if rect.end.x > vp.size.x + 0.5 or rect.end.y > vp.size.y + 0.5:
			_fail("(%s) panel overflows the viewport %s: %s" % [label, str(vp.size), str(rect)])
			return
		if rect.size.x < 200.0 or rect.size.y < 60.0:
			_fail("(%s) panel collapsed to an unusable size: %s" % [label, str(rect)])
			return
		print("  [ok] %s -> panel %s inside %s" % [label, str(rect), str(vp.size)])

	# A headless window reports a square logical rect, so exercise the short-viewport clamp
	# directly with an explicit size. The panel is right-anchored, so its offsets are relative
	# to the right edge: the rect they describe must fit the injected viewport.
	for size in [Vector2(1280, 300), Vector2(1280, 200), Vector2(420, 800), Vector2(260, 150)]:
		_panel._apply_viewport_layout(size)
		await process_frame
		var w: float = _panel.offset_right - _panel.offset_left
		var h: float = _panel.offset_bottom - _panel.offset_top
		var x: float = size.x + _panel.offset_left
		var y: float = _panel.offset_top
		if x < -0.5 or x + w > size.x + 0.5:
			_fail("(injected %s) panel leaves the viewport horizontally: x=%f w=%f" % [str(size), x, w])
			return
		if y < -0.5 or y + h > size.y + 0.5:
			_fail("(injected %s) panel leaves the viewport vertically: y=%f h=%f" % [str(size), y, h])
			return
		if h < 40.0:
			_fail("(injected %s) panel collapsed vertically: h=%f" % [str(size), h])
			return
	print("  [PASS] (b) panel stays inside the viewport at four logical sizes and four injected ones.")

	# (b2) TALK BAR COEXISTENCE: UIController sits above DebugOverlay in scene-tree & z-order
	# so chat inputs/buttons are never swallowed, and DebugOverlay reserves clearance above the
	# bottom Talk strip (ConversationBar + TalkChips) even on shorter windows like 1024x520.
	var ui_ctrl: Control = main_node.get_node_or_null("UIController")
	if ui_ctrl == null:
		_fail("UIController node not found")
		return
	if ui_ctrl.get_index() <= _panel.get_index() or ui_ctrl.z_index <= _panel.z_index:
		_fail("UIController must sit above DebugOverlay in tree and z_index so chat stays clickable (idx %d vs %d, z %d vs %d)" % [
			ui_ctrl.get_index(), _panel.get_index(), ui_ctrl.z_index, _panel.z_index])
		return
	_panel._apply_viewport_layout(Vector2(1024, 520))
	await process_frame
	if _panel.offset_bottom > 520.0 - 118.0 + 0.5:
		_fail("(1024x520) DebugOverlay overlapped Talk strip: bottom=%f > %f" % [_panel.offset_bottom, 520.0 - 118.0])
		return
	print("  [PASS] (b2) UIController sits above DebugOverlay and Science reserves Talk bar clearance.")

	# Restore the designed layout for the remaining checks (logical size == window size, so the
	# wheel positions below are in both coordinate systems at once).
	root.size = Vector2i(1280, 800)
	root.content_scale_size = VIEWPORT_SIZES["1280x800"]
	_panel._apply_viewport_layout()
	for _i in range(4):
		await process_frame

	# (c) OVERFLOW: the real telemetry is taller than the panel, so it must scroll inside it,
	# with a visible vertical scrollbar and every row reachable (top and bottom).
	print("[RUN] (c) OVERFLOW & SCROLLBAR...")
	_panel.update_telemetry(_extended_telemetry())
	for _i in range(3):
		await process_frame
	var bar := _scroll.get_v_scroll_bar()
	if _vbox.size.y <= _scroll.size.y + 1.0:
		_fail("this telemetry was expected to overflow the panel: content=%f viewport=%f" % [_vbox.size.y, _scroll.size.y])
		return
	if not bar.visible:
		_fail("a visible vertical scrollbar is required when the telemetry overflows")
		return
	if bar.max_value <= bar.page:
		_fail("scroll range must exceed one page: max=%f page=%f" % [bar.max_value, bar.page])
		return
	var panel_rect: Rect2 = _panel.get_global_rect()
	var vp_rect: Rect2 = _panel.get_viewport_rect()
	if panel_rect.end.y > vp_rect.size.y + 0.5:
		_fail("overflowing content must not push the panel past the viewport: %s" % str(panel_rect))
		return

	_scroll.scroll_vertical = 0
	await process_frame
	var top_label: Label = _scroll.get_node("VBox/HeaderLabel")
	var scroll_rect: Rect2 = _scroll.get_global_rect()
	if not scroll_rect.encloses(top_label.get_global_rect()):
		_fail("the top of the telemetry is not reachable: header=%s scroll=%s" % [str(top_label.get_global_rect()), str(scroll_rect)])
		return
	_scroll.scroll_vertical = int(bar.max_value)
	await process_frame
	var bottom_label: Label = _scroll.get_node("VBox/EpistemicLabel")
	scroll_rect = _scroll.get_global_rect()
	if not scroll_rect.intersects(bottom_label.get_global_rect()):
		_fail("the last telemetry row is unreachable by scrolling: %s vs %s" % [str(bottom_label.get_global_rect()), str(scroll_rect)])
		return
	_scroll.scroll_vertical = 0
	await process_frame
	print("  [PASS] (c) overflow scrolls inside the panel; scrollbar visible; first and last rows reachable.")

	# (d) WHEEL OWNERSHIP: a wheel event inside the panel scrolls the telemetry and is consumed;
	# the same event outside the panel does not touch it. The world camera must not react.
	print("[RUN] (d) MOUSE WHEEL INSIDE THE PANEL...")
	_scroll.scroll_vertical = 0
	await process_frame
	var camera_before: float = _view.camera_scroll_y
	var panning_before: bool = _view.is_panning_camera
	var inside: Vector2 = _scroll.get_global_rect().get_center()
	var wheel := InputEventMouseButton.new()
	wheel.button_index = MOUSE_BUTTON_WHEEL_DOWN
	wheel.pressed = true
	wheel.position = inside
	wheel.global_position = inside
	root.push_input(wheel)
	for _i in range(2):
		await process_frame
	if _scroll.scroll_vertical <= 0:
		_fail("mouse wheel inside the panel did not scroll the telemetry (scroll=%d)" % _scroll.scroll_vertical)
		return
	if not is_equal_approx(_view.camera_scroll_y, camera_before) or _view.is_panning_camera != panning_before:
		_fail("the wheel inside the panel leaked to the world camera")
		return
	print("  [ok] wheel inside scrolled to %d and did not move the camera." % _scroll.scroll_vertical)

	_scroll.scroll_vertical = 0
	await process_frame
	var outside := Vector2(40, _panel.get_viewport_rect().size.y * 0.5 + 120.0)
	var wheel_out := InputEventMouseButton.new()
	wheel_out.button_index = MOUSE_BUTTON_WHEEL_DOWN
	wheel_out.pressed = true
	wheel_out.position = outside
	wheel_out.global_position = outside
	root.push_input(wheel_out)
	for _i in range(2):
		await process_frame
	if _scroll.scroll_vertical != 0:
		_fail("a wheel event outside the panel must not scroll the telemetry (scroll=%d)" % _scroll.scroll_vertical)
		return
	print("  [PASS] (d) wheel is owned by the panel and never reaches the world.")

	# (e) LONG NAMES: a long actor name and model name must wrap inside the panel, not widen it,
	# and must not introduce a horizontal scrollbar.
	print("[RUN] (e) LONG MODEL / ACTOR NAMES...")
	var long_state := _extended_telemetry()
	long_state["inspected_actor"] = {"name": "Rezishae-the-very-patient-and-unhurried-mochling-of-the-lower-terrace-who-watches-the-bushes", "id": "mochi-1"}
	long_state["debug_telemetry"]["model_name"] = "MochiCausalBrain-with-a-long-experimental-checkpoint-descriptor-and-a-bridge"
	_panel.update_telemetry(long_state)
	for _i in range(3):
		await process_frame
	var rect_after: Rect2 = _panel.get_global_rect()
	var vp_after: Rect2 = _panel.get_viewport_rect()
	if rect_after.end.x > vp_after.size.x + 0.5 or rect_after.position.x < -0.5:
		_fail("long names pushed the panel out of the viewport: %s" % str(rect_after))
		return
	if absf(rect_after.size.x - 364.0) > 1.0:
		_fail("long names widened the panel instead of wrapping: %f" % rect_after.size.x)
		return
	var header: Label = _scroll.get_node("VBox/HeaderLabel") as Label
	if header.size.y <= header.get_theme_font_size("font_size") * 1.2:
		_fail("a long actor name must wrap onto more than one line, header height=%f" % header.size.y)
		return
	if _scroll.get_h_scroll_bar().visible:
		_fail("long names must not introduce a horizontal scrollbar")
		return
	print("  [PASS] (e) long actor/model names wrap inside the fixed-width panel.")

	# (f) REPEATED UPDATES WHILE SCROLLED: the reader's position survives telemetry refresh and
	# stays inside the valid range; the panel never leaves the viewport during churn.
	print("[RUN] (f) REPEATED UPDATES WHILE SCROLLED...")
	_scroll.scroll_vertical = int(bar.max_value * 0.5)
	await process_frame
	var mid := _scroll.scroll_vertical
	if mid <= 0:
		_fail("could not scroll to the middle of the overflowing telemetry")
		return
	for i in range(5):
		var updated := _extended_telemetry()
		updated["mochling"]["body"] = {"energy": 0.9 - 0.1 * i, "hunger": 0.1 + 0.1 * i,
			"fatigue": 0.2, "curiosity": 0.6}
		updated["debug_telemetry"]["decision_latency_ms"] = 120.0 + float(i)
		_panel.update_telemetry(updated)
		await process_frame
		if _scroll.scroll_vertical < 0 or _scroll.scroll_vertical > int(_scroll.get_v_scroll_bar().max_value):
			_fail("scroll position out of range after update %d: %d" % [i, _scroll.scroll_vertical])
			return
		var r: Rect2 = _panel.get_global_rect()
		if r.end.y > vp_after.size.y + 0.5:
			_fail("panel left the viewport during repeated updates: %s" % str(r))
			return
	if _scroll.scroll_vertical <= 0:
		_fail("repeated updates reset the reader's scroll position to the top")
		return
	print("  [PASS] (f) scroll position survived five telemetry refreshes.")

	# (g) F1 BEHAVIOUR & ACTOR SELECTION: the overlay still toggles by key and still shows the
	# inspected actor's name and id in its header.
	print("[RUN] (g) F1 TOGGLE & ACTOR HEADER...")
	var before_visible: bool = _panel.is_visible_overlay
	var f1 := InputEventKey.new()
	f1.keycode = KEY_F1
	f1.pressed = true
	root.push_input(f1)
	for _i in range(2):
		await process_frame
	if _panel.is_visible_overlay == before_visible or _panel.visible != _panel.is_visible_overlay:
		_fail("F1 no longer toggles the Science overlay cleanly (visible=%s state=%s)" % [str(_panel.visible), str(_panel.is_visible_overlay)])
		return
	var f1_again := InputEventKey.new()
	f1_again.keycode = KEY_F1
	f1_again.pressed = true
	root.push_input(f1_again)
	for _i in range(2):
		await process_frame
	if not _panel.is_visible_overlay or not _panel.visible:
		_fail("the second F1 press must reopen the overlay")
		return

	var two_actor_state := _extended_telemetry()
	two_actor_state["inspected_actor"] = {"name": "Maeni", "id": "mochi-2"}
	_panel.update_telemetry(two_actor_state)
	await process_frame
	var text_a := header.text
	if text_a.find("Maeni") == -1 or text_a.find("mochi-2") == -1:
		_fail("header must name the inspected actor: %s" % text_a)
		return
	var other_actor_state := _extended_telemetry()
	other_actor_state["inspected_actor"] = {"name": "Rezishae", "id": "mochi-1"}
	_panel.update_telemetry(other_actor_state)
	await process_frame
	if header.text.find("Rezishae") == -1 or header.text.find("mochi-1") == -1:
		_fail("header must follow the actor selection: %s" % header.text)
		return
	print("  [PASS] (g) F1 toggles and the header tracks the selected actor.")

	# (h) STYLING PRESERVED: the frosted CRT panel style and the liquid meters are untouched.
	print("[RUN] (h) STYLING...")
	var style: StyleBox = _panel.get_theme_stylebox("panel")
	if not (style is StyleBoxFlat):
		_fail("the overlay lost its flat CRT stylebox")
		return
	var flat := style as StyleBoxFlat
	if absf(flat.bg_color.a - 0.92) > 0.01:
		_fail("frosted background alpha changed: %f" % flat.bg_color.a)
		return
	if flat.border_color != Color("#2A9D8F"):
		_fail("phosphor border colour changed: %s" % str(flat.border_color))
		return
	if flat.corner_radius_top_left != 12:
		_fail("panel corner radius changed: %d" % flat.corner_radius_top_left)
		return
	for meter in ["EnergyBar", "HungerBar", "FatigueBar", "CuriosityBar"]:
		var bar_node: ProgressBar = _scroll.get_node("VBox/PhysioGrid/" + meter)
		var fill: StyleBox = bar_node.get_theme_stylebox("fill")
		if not (fill is StyleBoxFlat) or (fill as StyleBoxFlat).corner_radius_top_left != 8:
			_fail("liquid meter %s lost its pill styling" % meter)
			return
		if bar_node.show_percentage:
			_fail("liquid meter %s must not show a percentage label" % meter)
			return
	var vbar_track: StyleBox = bar.get_theme_stylebox("scroll")
	var vbar_grab: StyleBox = bar.get_theme_stylebox("grabber")
	var vbar_hi: StyleBox = bar.get_theme_stylebox("grabber_highlight")
	var vbar_pr: StyleBox = bar.get_theme_stylebox("grabber_pressed")
	if not (vbar_track is StyleBoxFlat and vbar_grab is StyleBoxFlat and vbar_hi is StyleBoxFlat and vbar_pr is StyleBoxFlat):
		_fail("scrollbar must use flat CRT styleboxes for track and grabber states")
		return
	if absf(bar.size.x - 6.0) > 1.0:
		_fail("scrollbar width must be ~6 px, got %f" % bar.size.x)
		return
	if (vbar_grab as StyleBoxFlat).corner_radius_top_left != 3 or (vbar_hi as StyleBoxFlat).corner_radius_top_left != 3:
		_fail("scrollbar grabber must stay uniformly rounded without hover size changes")
		return
	if _scroll.vertical_scroll_mode == ScrollContainer.SCROLL_MODE_SHOW_ALWAYS:
		_fail("vertical scroll mode must not be forced to SHOW_ALWAYS")
		return
	print("  [PASS] (h) CRT panel style, liquid meters, and scrollbar styling preserved.")

	print("[ALL PASS] SCIENCE PANEL VALIDATOR")
	quit(0)


func _normal_telemetry() -> Dictionary:
	return {
		"inspected_actor": {"name": "Rezishae", "id": "mochi-1"},
		"mochling": {
			"body": {"energy": 0.55, "hunger": 0.75, "fatigue": 0.15, "curiosity": 0.6},
			"working_state": {"last_action": "eat", "last_target_shape": "circle",
				"last_target_color": "green", "last_outcome_status": "success",
				"recently_inspected": true, "contact_state": true, "ticks_since_action": 0},
		},
		"debug_telemetry": {
			"model_name": "MochiCausalBrain",
			"trainable_parameters": 852000,
			"decision_latency_ms": 42.5,
			"exploration_fired": false,
			"exploration_probability": 0.05,
			"raw_verb_probs": {"look": 0.05, "approach": 0.10, "retreat": 0.02, "eat": 0.80, "push": 0.01, "wait": 0.02},
			"post_mask_verb_probs": {"look": 0.05, "approach": 0.10, "retreat": 0.02, "eat": 0.80, "push": 0.01, "wait": 0.02},
			"valid_verb_mask": {"look": true, "approach": true, "retreat": true, "eat": true, "push": true, "wait": true},
		},
	}


func _extended_telemetry() -> Dictionary:
	# Mirrors the language-telemetry block the overlay appends when a caretaker has spoken:
	# two utterances, a token count and a paired-delta table, which is what makes the content
	# taller than the panel in real use.
	var state := _normal_telemetry()
	state["debug_telemetry"]["last_caretaker_utterance"] = "come over here and sit beside the nest with me for a little while"
	state["debug_telemetry"]["last_mochi_utterance"] = "i am on my way back to the nest now"
	state["debug_telemetry"]["context_token_count"] = 14
	state["debug_telemetry"]["paired_prob_deltas"] = {
		"look": 0.012, "approach": -0.031, "retreat": 0.004, "eat": 0.018, "push": -0.002, "wait": 0.001,
	}
	state["debug_telemetry"]["execution_source"] = "physiology"
	state["debug_telemetry"]["executed_action"] = {"verb": "wait", "target_id": "nest"}
	state["mochling"]["is_exhausted"] = true
	state["mochling"]["exhausted_ticks"] = 37
	return state
