extends SceneTree

# Headless tests for LabNotebookPanel (Living Lab hypothesis notebook).
# Run with: godot --headless --path terrarium -s res://scripts/lab_notebook_panel_tests.gd
#
# Covers:
# - Hypothesis verb chip exclusivity & deselection
# - Step & Check epistemic honesty (proposed vs executed vs clamped)
# - Backend command acknowledgment & state verification (H2 memory & g1/g2 garden)
# - Dark translucent inspector styling parity & 6px CRT scrollbar
# - Internal scrolling & overflow reachability without panel expansion
# - Responsive sizing, viewport clamping & multi-panel coexistence in main.tscn
# - Click, motion, wheel, and keyboard focus isolation from TerrariumView behind it

const NotebookScript = preload("res://scripts/lab_notebook_panel.gd")

const VIEWPORT_SIZES := {
	"1280x800": Vector2i(1280, 800),
	"1024x600": Vector2i(1024, 600),
	"800x600": Vector2i(800, 600),
	"640x400": Vector2i(640, 400),
}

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
	print("=== Running Lab Notebook Panel Headless Tests ===")
	call_deferred("_run_all")


func _run_all() -> void:
	var panel: Control = NotebookScript.new()
	panel.visible = true
	root.add_child(panel)
	await process_frame

	_test_hypothesis_selection(panel)
	_test_step_and_check_honesty(panel)
	_test_memory_command_and_ack(panel)
	_test_garden_command_and_ack(panel)
	_test_garden_mode_observed_from_frame(panel)
	_test_dark_inspector_styling(panel)
	await _test_internal_scrolling(panel)

	_test_stale_and_duplicate_frames_blocked(panel)
	_test_worldstate_before_ack_resolves(panel)
	_test_ack_before_worldstate_resolves(panel)
	_test_actor_switch_cancels_pending(panel)
	_test_world_reset_and_bad_step_acks_cancel(panel)

	panel.queue_free()
	await process_frame

	await _test_integrated_layout_and_input_isolation()

	print("=== Lab Notebook Summary: %d passed, %d failed ===" % [_passes, _failures])
	quit(1 if _failures > 0 else 0)


func _test_hypothesis_selection(panel: Control) -> void:
	print("\n--- Test 1: hypothesis verb selection ---")
	_assert(panel.get_hypothesis_verb() == "", "no hypothesis before any click")

	var eat_btn: Button = panel.get_node("RootVBox/Scroll/VBox/VerbChips/EAT")
	var wait_btn: Button = panel.get_node("RootVBox/Scroll/VBox/VerbChips/WAIT")
	eat_btn.set_pressed_no_signal(true)
	eat_btn.toggled.emit(true)
	_assert(panel.get_hypothesis_verb() == "EAT", "EAT chip records the hypothesis")

	wait_btn.set_pressed_no_signal(true)
	wait_btn.toggled.emit(true)
	_assert(panel.get_hypothesis_verb() == "WAIT", "WAIT chip replaces the hypothesis")
	_assert(not eat_btn.button_pressed, "previous chip deselects (single hypothesis)")

	wait_btn.set_pressed_no_signal(false)
	wait_btn.toggled.emit(false)
	_assert(panel.get_hypothesis_verb() == "", "deselecting clears the hypothesis")


func _test_step_and_check_honesty(panel: Control) -> void:
	print("\n--- Test 2: Step & Check compares against BOTH proposed and executed ---")
	var cmds: Array = []
	panel.command_requested.connect(func(cmd: Dictionary) -> void: cmds.append(cmd))

	var eat_btn: Button = panel.get_node("RootVBox/Scroll/VBox/VerbChips/EAT")
	var step_btn: Button = panel.get_node("RootVBox/Scroll/VBox/StepCheckButton")
	_assert(step_btn != null, "Step & Check button exists")

	eat_btn.set_pressed_no_signal(true)
	eat_btn.toggled.emit(true)
	step_btn.pressed.emit()
	_assert(cmds.size() == 1 and str(cmds[0].get("command", "")) == "step",
		"Step & Check emits exactly {command: step}")
	_assert(panel.is_check_armed(), "check is armed while waiting for the next frame")

	panel.update_from_state({
		"inspected_actor": {"id": "mochi-1", "name": "Maya"},
		"mochling": {
			"action": {"verb": "eat", "target_id": "red_berry"},
			"executed_action": {"verb": "wait", "target_id": null, "status": "rejected"},
			"action_status": "rejected",
		},
	}, "mochi-1")
	var text: String = panel.get_last_check_text()
	_assert(not panel.is_check_armed(), "check resolves on the next frame")
	_assert(text.contains("You predicted: EAT"), "check names the player's hypothesis")
	_assert(text.contains("Brain proposed: EAT — match"), "check reports the proposal matched")
	_assert(text.contains("World executed: WAIT — no match"), "check reports the execution mismatch")
	_assert(text.contains("clamped"), "check explains the clamp honestly")
	var actor_lbl: Label = panel.get_node("RootVBox/HeaderBox/ActorLabel")
	_assert(actor_lbl.text.contains("Maya") and actor_lbl.text.contains("mochi-1"),
		"actor header displays inspected actor identity")

	# Frame where both match.
	eat_btn.set_pressed_no_signal(true)
	eat_btn.toggled.emit(true)
	step_btn.pressed.emit()
	panel.update_from_state({
		"mochling": {
			"action": {"verb": "eat", "target_id": "red_berry"},
			"executed_action": {"verb": "eat", "target_id": "red_berry", "status": "ok"},
		},
	}, "mochi-1")
	text = panel.get_last_check_text()
	_assert(text.contains("Hypothesis supported by both proposal and execution."),
		"both-match case reports support")

	# Frame where neither matches.
	var look_btn: Button = panel.get_node("RootVBox/Scroll/VBox/VerbChips/LOOK")
	look_btn.set_pressed_no_signal(true)
	look_btn.toggled.emit(true)
	step_btn.pressed.emit()
	panel.update_from_state({
		"mochling": {
			"action": {"verb": "approach", "target_id": "toy_1"},
			"executed_action": {"verb": "approach", "target_id": "toy_1", "status": "ok"},
		},
	}, "mochi-1")
	text = panel.get_last_check_text()
	_assert(text.contains("Hypothesis not supported this tick."),
		"no-match case reports lack of support (no fake success)")

	# Step without a hypothesis must not arm a check.
	look_btn.set_pressed_no_signal(false)
	look_btn.toggled.emit(false)
	step_btn.pressed.emit()
	_assert(not panel.is_check_armed(), "Step without a hypothesis does not arm a check")


func _test_memory_command_and_ack(panel: Control) -> void:
	print("\n--- Test 3: Memory toggle requires backend ACK / state verification ---")
	var cmds: Array = []
	panel.command_requested.connect(func(cmd: Dictionary) -> void: cmds.append(cmd))
	panel.update_from_state({"mochling": {"memory_enabled": true}}, "mochi-7")

	var mem_btn: Button = panel.get_node("RootVBox/Scroll/VBox/MemoryButton")
	_assert(mem_btn != null, "Memory toggle button exists")
	_assert(panel.get_memory_enabled() == true, "memory defaults to ON")

	mem_btn.set_pressed_no_signal(false)
	mem_btn.toggled.emit(false)
	_assert(cmds.size() == 1, "memory toggle emits one command")
	var cmd: Dictionary = cmds[0]
	_assert(str(cmd.get("command", "")) == "set_memory_enabled", "command is set_memory_enabled")
	_assert(cmd.get("enabled", null) == false, "enabled is a real bool false")
	_assert(str(cmd.get("actor_id", "")) == "mochi-7", "actor_id is the selected actor")
	_assert(panel.is_memory_pending(), "memory enters pending state until ACK arrives")
	_assert(panel.get_memory_enabled() == true, "confirmed memory state does not flip before ACK")

	# Rejected ACK reverts cleanly and exposes the backend message.
	panel.receive_player_ack({"command": "set_memory_enabled", "status": "error", "message": "Rejected for test"})
	_assert(not panel.is_memory_pending(), "rejected ACK clears pending flag")
	_assert(panel.get_memory_enabled() == true, "rejected ACK preserves real backend state")
	_assert(mem_btn.text == "Memory: ON (H2)", "rejected ACK reverts button label")
	_assert(panel.get_command_status_text().contains("Rejected for test"), "rejection reason is shown")

	# Confirmed ACK applies the new state.
	mem_btn.set_pressed_no_signal(false)
	mem_btn.toggled.emit(false)
	panel.receive_player_ack({"command": "set_memory_enabled", "status": "ok", "memory_enabled": false})
	_assert(not panel.is_memory_pending(), "ok ACK clears pending flag")
	_assert(panel.get_memory_enabled() == false, "ok ACK confirms OFF state")
	_assert(mem_btn.text == "Memory: OFF (H2)", "button label reflects confirmed OFF")

	# Switching actors syncs from frame mochling.memory_enabled.
	panel.update_from_state({"mochling": {"memory_enabled": true}}, "mochi-8")
	_assert(panel.get_memory_enabled() == true and mem_btn.text == "Memory: ON (H2)",
		"actor switch syncs memory state from frame")


func _test_garden_command_and_ack(panel: Control) -> void:
	print("\n--- Test 4: Garden toggle emits command & verifies ACK ---")
	var cmds: Array = []
	panel.command_requested.connect(func(cmd: Dictionary) -> void: cmds.append(cmd))

	var garden_btn: Button = panel.get_node("RootVBox/Scroll/VBox/GardenButton")
	_assert(garden_btn != null, "Garden toggle button exists")

	garden_btn.pressed.emit()
	_assert(cmds.size() == 1, "garden toggle emits one command")
	var cmd: Dictionary = cmds[0]
	_assert(str(cmd.get("command", "")) == "set_garden_mode", "command is set_garden_mode")
	_assert(str(cmd.get("mode", "")) == "g2_hidden", "first press requests g2_hidden")
	_assert(panel.get_garden_mode() == "", "unacknowledged request does not invent observed garden mode")

	# Backend rejects when garden is absent -> shows honest status, never claims g2.
	panel.receive_player_ack({"command": "set_garden_mode", "status": "error", "message": "No garden is enabled in this world"})
	_assert(panel.get_garden_mode() == "", "error ACK never sets garden mode")
	_assert(garden_btn.text != "Garden: Hidden (g2)", "error ACK never claims Hidden (g2)")
	_assert(panel.get_command_status_text().contains("No garden"), "error ACK displays real reason")

	# Backend confirms ok -> label and observed mode update cleanly.
	garden_btn.pressed.emit()
	panel.receive_player_ack({"command": "set_garden_mode", "status": "ok", "mode": "g2_hidden"})
	_assert(panel.get_garden_mode() == "g2_hidden", "ok ACK verifies g2_hidden")
	_assert(garden_btn.text == "Garden: Hidden (g2)", "button label updates after ACK")


func _test_garden_mode_observed_from_frame(panel: Control) -> void:
	print("\n--- Test 5: observed garden mode comes from frames, never invented ---")
	panel.update_from_state({
		"mochling": {},
		"garden": {"observation_mode": "g1_visible", "organism_can_perceive_ripeness": true, "plants": []},
	}, "mochi-1")
	_assert(panel.get_garden_mode() == "g1_visible", "observed mode is g1_visible from the frame")
	panel.update_from_state({
		"mochling": {},
		"garden": {"observation_mode": "g2_hidden", "organism_can_perceive_ripeness": false, "plants": []},
	}, "mochi-1")
	_assert(panel.get_garden_mode() == "g2_hidden", "observed mode tracks frame transitions to g2_hidden")
	var garden_btn: Button = panel.get_node("RootVBox/Scroll/VBox/GardenButton")
	_assert(garden_btn.text == "Garden: Hidden (g2)", "label follows the observed mode")


func _test_dark_inspector_styling(panel: Control) -> void:
	print("\n--- Test 6: Dark translucent inspector styling parity ---")
	var sb := panel.get_theme_stylebox("panel")
	_assert(sb is StyleBoxFlat, "notebook uses StyleBoxFlat panel")
	var flat := sb as StyleBoxFlat
	_assert(absf(flat.bg_color.r - 0.06) < 0.02 and absf(flat.bg_color.a - 0.92) < 0.02,
		"notebook background matches dark translucent inspector palette (alpha ~0.92)")
	_assert(flat.border_color == Color("#2A9D8F"), "notebook border matches #2A9D8F inspector accent")
	_assert(flat.corner_radius_top_left == 12 and flat.border_width_left == 2,
		"notebook corner radius (12) and border width (2) match Memories/Learning Plane")
	var scroll: ScrollContainer = panel.get_node("RootVBox/Scroll")
	_assert(scroll.horizontal_scroll_mode == ScrollContainer.SCROLL_MODE_DISABLED,
		"horizontal scrolling is disabled")
	var vbar := scroll.get_v_scroll_bar()
	_assert(vbar != null and absf(vbar.custom_minimum_size.x - 6.0) < 0.5,
		"vertical scrollbar matches 6px CRT inspector style")


func _test_internal_scrolling(panel: Control) -> void:
	print("\n--- Test 7: Internal scrolling & overflow reachability ---")
	# Populate longer readout and place inside a compact viewport height so scrolling activates.
	var step_btn: Button = panel.get_node("RootVBox/Scroll/VBox/StepCheckButton")
	var eat_btn: Button = panel.get_node("RootVBox/Scroll/VBox/VerbChips/EAT")
	eat_btn.set_pressed_no_signal(true)
	eat_btn.toggled.emit(true)
	step_btn.pressed.emit()
	panel.update_from_state({
		"mochling": {
			"action": {"verb": "eat", "target_id": "red_berry"},
			"executed_action": {"verb": "wait", "target_id": null, "status": "rejected_out_of_reach"},
			"action_status": "rejected_out_of_reach",
		},
	}, "mochi-long-name-1")
	panel._apply_viewport_layout(Vector2(800, 240), [])
	for _i in range(3):
		await process_frame
	var scroll: ScrollContainer = panel.get_node("RootVBox/Scroll")
	var vbox: VBoxContainer = panel.get_node("RootVBox/Scroll/VBox")
	var vbar := scroll.get_v_scroll_bar()
	_assert(panel.size.y <= 240.0 - 16.0 + 1.0,
		"compact viewport clamps panel height (%f <= 224)" % panel.size.y)
	_assert(vbox.size.y > scroll.size.y,
		"body overflows compact scroll viewport cleanly (%f > %f)" % [vbox.size.y, scroll.size.y])
	_assert(vbar.visible and vbar.max_value > vbar.page,
		"scrollbar appears when notebook overflows")
	scroll.scroll_vertical = 0
	await process_frame
	var top_ctrl: Control = panel.get_node("RootVBox/Scroll/VBox/PredictLabel")
	_assert(scroll.get_global_rect().intersects(top_ctrl.get_global_rect()),
		"top predict label is reachable at scroll 0")
	scroll.scroll_vertical = int(vbar.max_value)
	await process_frame
	var bot_ctrl: Control = panel.get_node("RootVBox/Scroll/VBox/GardenButton")
	_assert(scroll.get_global_rect().intersects(bot_ctrl.get_global_rect()),
		"bottom GardenButton is reachable when scrolled down")


func _test_integrated_layout_and_input_isolation() -> void:
	print("\n--- Test 8 & 9: Integrated main.tscn layout, coexistence & input isolation ---")
	var main_scene: PackedScene = load("res://scenes/main.tscn")
	_assert(main_scene != null, "res://scenes/main.tscn loads cleanly")

	root.size = VIEWPORT_SIZES["1280x800"]
	for _i in range(2):
		await process_frame
	root.size = VIEWPORT_SIZES["1280x800"]
	for _i in range(2):
		await process_frame

	var main_node: Node = main_scene.instantiate()
	root.add_child(main_node)
	for _i in range(4):
		await process_frame

	var notebook: Control = main_node.get_node_or_null("LabNotebookPanel")
	var view: Control = main_node.get_node_or_null("TerrariumView")
	var ui_ctrl: Control = main_node.get_node_or_null("UIController")
	var debug_panel: Control = main_node.get_node_or_null("DebugOverlay")
	var mem_panel: Control = main_node.get_node_or_null("MemoryViewer")
	var lp_panel: Control = main_node.get_node_or_null("LearningPlanePanel")
	_assert(notebook != null and view != null and ui_ctrl != null,
		"main.tscn instantiates LabNotebookPanel, TerrariumView, and UIController")

	# Toggle via TopBar/N path
	ui_ctrl.toggle_notebook_requested.emit()
	for _i in range(3):
		await process_frame
	_assert(notebook.visible, "toggle_notebook_requested opens LabNotebookPanel")
	var btn_nb: Button = ui_ctrl.get_node_or_null("TopBar/HBox/BtnNotebook")
	_assert(btn_nb != null and btn_nb.button_pressed, "BtnNotebook pressed state syncs ON")

	# Viewport clamping & Shelf avoidance at all supported sizes
	for label in VIEWPORT_SIZES.keys():
		var target: Vector2i = VIEWPORT_SIZES[label]
		root.content_scale_size = target
		main_node._update_lab_notebook_layout(true)
		for _i in range(3):
			await process_frame
		var vp: Rect2 = notebook.get_viewport_rect()
		var rect: Rect2 = notebook.get_global_rect()
		var inside := rect.position.x >= -0.5 and rect.position.y >= -0.5 and rect.end.x <= vp.size.x + 0.5 and rect.end.y <= vp.size.y + 0.5
		_assert(inside, "(%s) notebook rect %s fits inside viewport %s" % [label, str(rect), str(vp.size)])
		_assert(rect.size.x >= 180.0 and rect.size.y >= 110.0,
			"(%s) notebook remains usable size %s" % [label, str(rect.size)])
		var shelf_rect := Rect2(view.shelf_origin, view.shelf_size)
		_assert(not rect.intersects(shelf_rect),
			"(%s) notebook does not overlap supplies shelf %s" % [label, str(shelf_rect)])

	# Coexistence with GardenPanel at 1280x800
	root.content_scale_size = VIEWPORT_SIZES["1280x800"]
	view.update_world_state({
		"sim_time": 1.0,
		"tick": 2,
		"habitat_profile": "garden",
		"bounds": {"width": 16.0, "height": 12.0},
		"garden": {
			"observation_mode": "g1_visible",
			"organism_can_perceive_ripeness": true,
			"plants": [{"entity_id": "b1", "species": "berry_bush", "portions": 1, "capacity": 1, "ripe": true, "regrowth_seconds": 35.0}],
		},
		"mochling": {"id": "m1", "position": {"x": 5.0, "y": 5.0}, "body": {"energy": 0.8, "hunger": 0.2, "fatigue": 0.1, "curiosity": 0.5}},
		"entities": [],
	})
	main_node._update_lab_notebook_layout(true)
	for _i in range(3):
		await process_frame
	var gp: Control = view.get_garden_panel()
	_assert(gp != null and gp.visible, "GardenPanel becomes visible for garden frame")
	_assert(not notebook.get_global_rect().intersects(gp.get_global_rect()),
		"notebook does not overlap visible GardenPanel (%s vs %s)" % [str(notebook.get_global_rect()), str(gp.get_global_rect())])

	# Coexistence with F1 + F2 + F3 all open simultaneously at 1280x800
	debug_panel.toggle_overlay()
	mem_panel.toggle_viewer()
	lp_panel.toggle_plane()
	main_node._sync_mode_buttons()
	for _i in range(3):
		await process_frame
	var nb_rect := notebook.get_global_rect()
	_assert(not nb_rect.intersects(debug_panel.get_global_rect()),
		"at 1280x800 notebook does not overlap F1 DebugOverlay")
	_assert(not nb_rect.intersects(mem_panel.get_global_rect()),
		"at 1280x800 notebook does not overlap F2 MemoryViewer")
	_assert(not nb_rect.intersects(lp_panel.get_global_rect()),
		"at 1280x800 notebook does not overlap F3 LearningPlanePanel")

	# At 1024x600 with F1 open, F2/F3 closed -> docks cleanly without overlapping F1
	mem_panel.toggle_viewer()
	lp_panel.toggle_plane()
	root.content_scale_size = VIEWPORT_SIZES["1024x600"]
	main_node._sync_mode_buttons()
	for _i in range(3):
		await process_frame
	_assert(not notebook.get_global_rect().intersects(debug_panel.get_global_rect()),
		"at 1024x600 with F1 open, notebook avoids F1 DebugOverlay (%s vs %s)" % [str(notebook.get_global_rect()), str(debug_panel.get_global_rect())])

	# Restore 1280x800 & close F1 for input isolation checks
	debug_panel.toggle_overlay()
	root.content_scale_size = VIEWPORT_SIZES["1280x800"]
	main_node._sync_mode_buttons()
	for _i in range(3):
		await process_frame

	# Input isolation checks
	var terr_cmds: Array = []
	var ui_cmds: Array = []
	view.command_requested.connect(func(c: Dictionary) -> void: terr_cmds.append(c))
	ui_ctrl.command_requested.connect(func(c: Dictionary) -> void: ui_cmds.append(c))

	# Force an overflowing height on notebook so wheel scrolling has room to move
	notebook.update_from_state({
		"mochling": {"action": {"verb": "eat", "target_id": "berry"}, "executed_action": {"verb": "wait", "status": "clamped"}}
	}, "mochi-1")
	notebook.get_node("RootVBox/Scroll/VBox/CheckReadoutCard/CheckLabel").text = "Line 1\nLine 2\nLine 3\nLine 4\nLine 5"
	notebook._apply_viewport_layout(Vector2(1280, 230), [Rect2(view.shelf_origin, view.shelf_size)])
	for _i in range(2):
		await process_frame
	var scroll: ScrollContainer = notebook.get_node("RootVBox/Scroll")
	scroll.scroll_vertical = 0
	var step_target: Control = notebook.get_node("RootVBox/Scroll/VBox/StepCheckButton")
	var inside_pt: Vector2 = step_target.get_global_rect().get_center()

	# 1. Mouse motion inside notebook must not send move_hand
	var mm := InputEventMouseMotion.new()
	mm.position = inside_pt
	mm.global_position = inside_pt
	root.push_input(mm)
	await process_frame
	_assert(terr_cmds.is_empty(), "mouse motion inside notebook never emits world move_hand")

	# 2. Right click inside notebook must not emit point
	var rmb := InputEventMouseButton.new()
	rmb.button_index = MOUSE_BUTTON_RIGHT
	rmb.pressed = true
	rmb.position = inside_pt
	rmb.global_position = inside_pt
	root.push_input(rmb)
	await process_frame
	_assert(terr_cmds.is_empty(), "right click inside notebook never emits world point command")

	# 3. Middle click inside notebook must not start camera pan
	var mmb := InputEventMouseButton.new()
	mmb.button_index = MOUSE_BUTTON_MIDDLE
	mmb.pressed = true
	mmb.position = inside_pt
	mmb.global_position = inside_pt
	root.push_input(mmb)
	await process_frame
	_assert(not view.is_panning_camera, "middle click inside notebook never starts world camera pan")

	# 4. Wheel over button inside notebook scrolls notebook, never zooms/pans world
	var cam_y_before: float = view.camera_scroll_y
	var wheel := InputEventMouseButton.new()
	wheel.button_index = MOUSE_BUTTON_WHEEL_DOWN
	wheel.pressed = true
	wheel.position = inside_pt
	wheel.global_position = inside_pt
	root.push_input(wheel)
	for _i in range(2):
		await process_frame
	_assert(scroll.scroll_vertical > 0,
		"mouse wheel over button inside notebook scrolls notebook vertically (%d)" % scroll.scroll_vertical)
	_assert(is_equal_approx(view.camera_scroll_y, cam_y_before) and not view.is_panning_camera,
		"mouse wheel inside notebook never affects world camera")

	# 5. Keyboard focus inside notebook: arrows scroll/stay in notebook, Space never toggles Play/Pause
	var step_btn: Button = notebook.get_node("RootVBox/Scroll/VBox/StepCheckButton")
	step_btn.grab_focus()
	await process_frame
	_assert(notebook.has_focus_within(), "notebook control holds keyboard focus")
	view.camera_mode = "manual"
	var cam_x_before: float = view.target_camera_scroll_x
	var cam_ty_before: float = view.target_camera_scroll_y

	var down_key := InputEventKey.new()
	down_key.keycode = KEY_DOWN
	down_key.pressed = true
	root.push_input(down_key)
	await process_frame
	_assert(is_equal_approx(view.target_camera_scroll_x, cam_x_before) and is_equal_approx(view.target_camera_scroll_y, cam_ty_before),
		"Down arrow while notebook focused never pans world camera behind it")

	var space_key := InputEventKey.new()
	space_key.keycode = KEY_SPACE
	space_key.pressed = true
	root.push_input(space_key)
	await process_frame
	_assert(ui_cmds.is_empty(),
		"Space while notebook button focused never toggles world Play/Pause")

	var esc_key := InputEventKey.new()
	esc_key.keycode = KEY_ESCAPE
	esc_key.pressed = true
	root.push_input(esc_key)
	await process_frame
	_assert(not notebook.has_focus_within(),
		"Escape releases focus cleanly from notebook")

	# 6. Close button syncs TopBar button
	var close_btn: Button = notebook.get_node("RootVBox/HeaderBox/HeaderRow/BtnClose")
	close_btn.pressed.emit()
	await process_frame
	_assert(not notebook.visible and not btn_nb.button_pressed,
		"BtnClose hides notebook and unchecks TopBar BtnNotebook")

	main_node.queue_free()
	await process_frame


func _make_tracked_frame(world_id: String, epoch: int, actor_id: String, seq: int, dec_tick: int, prop_verb: String, prop_target: String, exec_verb: String, exec_target: String, status: String = "ok") -> Dictionary:
	return {
		"world_id": world_id,
		"timeline_epoch": epoch,
		"inspected_actor": {"id": actor_id, "name": actor_id.capitalize()},
		"mochling": {
			"action_event_seq": seq,
			"decision_tick": dec_tick,
			"action": {"verb": prop_verb, "target_id": prop_target},
			"executed_action": {"verb": exec_verb, "target_id": exec_target, "status": status},
			"action_status": status,
			"execution_source": "controller",
		},
	}


func _arm_with_seq(panel: Control, verb: String, seq_box: Array) -> int:
	var btn: Button = panel.get_node("RootVBox/Scroll/VBox/VerbChips/%s" % verb)
	btn.set_pressed_no_signal(true)
	btn.toggled.emit(true)
	var stamped := []
	var cb := func(c: Dictionary) -> void:
		if str(c.get("command", "")) == "step":
			seq_box[0] = int(seq_box[0]) + 1
			c["player_seq"] = seq_box[0]
			stamped.append(int(seq_box[0]))
	panel.command_requested.connect(cb)
	var step_btn: Button = panel.get_node("RootVBox/Scroll/VBox/StepCheckButton")
	step_btn.pressed.emit()
	panel.command_requested.disconnect(cb)
	return stamped[0] if not stamped.is_empty() else 0


func _test_stale_and_duplicate_frames_blocked(panel: Control) -> void:
	print("\n--- Test 9: Stale/duplicate frames never resolve pending prediction ---")
	panel.update_from_state(_make_tracked_frame("w-A", 1, "mochi-1", 10, 40, "wait", "", "wait", ""), "mochi-1")
	var seq_box := [100]
	var req_seq := _arm_with_seq(panel, "EAT", seq_box)
	_assert(panel.is_check_armed(), "tracked prediction arms cleanly")
	_assert(int(panel.get_pending_prediction().get("baseline_action_event_seq", 0)) == 10,
		"pending prediction captures baseline action_event_seq=10")

	# Delayed stale frame seq=9 or current baseline seq=10 must not resolve.
	panel.update_from_state(_make_tracked_frame("w-A", 1, "mochi-1", 9, 39, "eat", "berry_1", "eat", "berry_1"), "mochi-1")
	_assert(panel.is_check_armed(), "stale pre-step frame (seq=9) does not resolve check")
	panel.update_from_state(_make_tracked_frame("w-A", 1, "mochi-1", 10, 40, "eat", "berry_1", "eat", "berry_1"), "mochi-1")
	_assert(panel.is_check_armed(), "unchanged baseline frame (seq=10) does not resolve check")

	# Matching ACK + matching frame seq=11 resolves once.
	panel.receive_player_ack({
		"command": "step", "status": "ok", "player_seq": req_seq,
		"world_id": "w-A", "timeline_epoch": 1, "tick": 41, "decision_occurred": true,
		"actor_id": "mochi-1", "action_event_seq": 11, "decision_tick": 41,
		"proposed_action": {"verb": "eat", "target_id": "berry_1"},
		"executed_action": {"verb": "eat", "target_id": "berry_1", "status": "ok"},
		"action_status": "ok",
	})
	_assert(panel.is_check_armed(), "ACK without seq=11 WorldState waits cleanly for matching frame")
	panel.update_from_state(_make_tracked_frame("w-A", 1, "mochi-1", 11, 41, "eat", "berry_1", "eat", "berry_1"), "mochi-1")
	_assert(not panel.is_check_armed(), "matching seq=11 frame resolves check")

	# Re-arming and receiving duplicate seq=11 decision key must not resolve.
	var req_seq2 := _arm_with_seq(panel, "LOOK", seq_box)
	panel.receive_player_ack({
		"command": "step", "status": "ok", "player_seq": req_seq2,
		"world_id": "w-A", "timeline_epoch": 1, "tick": 41, "decision_occurred": true,
		"actor_id": "mochi-1", "action_event_seq": 11, "decision_tick": 41,
		"proposed_action": {"verb": "look", "target_id": "berry_1"},
		"executed_action": {"verb": "look", "target_id": "berry_1", "status": "ok"},
	})
	_assert(panel.is_check_armed(), "duplicate seq=11 key cannot resolve a second armed check")
	panel.receive_player_ack({"command": "step", "status": "error", "player_seq": req_seq2, "message": "cleanup"})


func _test_worldstate_before_ack_resolves(panel: Control) -> void:
	print("\n--- Test 10: WorldState-before-ACK server broadcast order resolves ---")
	panel.update_from_state(_make_tracked_frame("w-B", 2, "mochi-2", 20, 50, "wait", "", "wait", ""), "mochi-2")
	var seq_box := [200]
	var req_seq := _arm_with_seq(panel, "EAT", seq_box)
	panel.update_from_state(_make_tracked_frame("w-B", 2, "mochi-2", 21, 51, "eat", "berry_blue", "wait", "", "clamped"), "mochi-2")
	_assert(panel.is_check_armed(), "tracked stamped step waits for confirming step ACK")
	panel.receive_player_ack({
		"command": "step", "status": "ok", "player_seq": req_seq,
		"world_id": "w-B", "timeline_epoch": 2, "tick": 51, "decision_occurred": true,
		"actor_decisions": {
			"mochi-2": {
				"actor_id": "mochi-2", "action_event_seq": 21, "decision_tick": 51,
				"proposed_action": {"verb": "eat", "target_id": "berry_blue"},
				"executed_action": {"verb": "wait", "target_id": null, "status": "clamped"},
				"action_status": "clamped", "execution_source": "controller",
			},
		},
	})
	_assert(not panel.is_check_armed(), "confirming ACK resolves buffered WorldState immediately")
	var attr: Dictionary = panel.get_last_check_attribution()
	_assert(str(attr.get("actor_id", "")) == "mochi-2" and int(attr.get("decision_tick", 0)) == 51,
		"attribution records exact actor_id and decision_tick")
	_assert(panel.get_last_check_text().contains("berry_blue"),
		"check readout includes proposed target id")


func _test_ack_before_worldstate_resolves(panel: Control) -> void:
	print("\n--- Test 11: ACK-before-WorldState order resolves strictly on matching frame ---")
	panel.update_from_state(_make_tracked_frame("w-C", 3, "mochi-1", 30, 60, "wait", "", "wait", ""), "mochi-1")
	var seq_box := [300]
	var req_seq := _arm_with_seq(panel, "LOOK", seq_box)
	panel.receive_player_ack({
		"command": "step", "status": "ok", "player_seq": req_seq,
		"world_id": "w-C", "timeline_epoch": 3, "tick": 61, "decision_occurred": true,
		"actor_id": "mochi-1", "action_event_seq": 31, "decision_tick": 61,
		"proposed_action": {"verb": "look", "target_id": "stone_1"},
		"executed_action": {"verb": "look", "target_id": "stone_1", "status": "ok"},
	})
	# Wrong/stale frame seq=30 between ACK and real seq=31 frame must be ignored.
	panel.update_from_state(_make_tracked_frame("w-C", 3, "mochi-1", 30, 60, "eat", "berry_1", "eat", "berry_1"), "mochi-1")
	_assert(panel.is_check_armed(), "stale seq=30 frame rejected after ACK for seq=31")
	panel.update_from_state(_make_tracked_frame("w-C", 3, "mochi-1", 31, 61, "look", "stone_1", "look", "stone_1"), "mochi-1")
	_assert(not panel.is_check_armed(), "matching seq=31 frame resolves ACK-first flow")
	var attr: Dictionary = panel.get_last_check_attribution()
	_assert(str(attr.get("proposed_target", "")) == "stone_1" and str(attr.get("proposed_verb", "")) == "look",
		"attribution stores exact proposed verb and target")


func _test_actor_switch_cancels_pending(panel: Control) -> void:
	print("\n--- Test 12: Switching inspected actor cancels armed prediction ---")
	panel.update_from_state(_make_tracked_frame("w-D", 1, "mochi-1", 40, 70, "wait", "", "wait", ""), "mochi-1")
	var seq_box := [400]
	_arm_with_seq(panel, "APPROACH", seq_box)
	_assert(panel.is_check_armed(), "armed on mochi-1")
	panel.update_from_state(_make_tracked_frame("w-D", 1, "mochi-2", 41, 71, "approach", "berry_1", "approach", "berry_1"), "mochi-2")
	_assert(not panel.is_check_armed(), "switching selected actor cancels armed prediction")


func _test_world_reset_and_bad_step_acks_cancel(panel: Control) -> void:
	print("\n--- Test 13: World reset, epoch change, decision_occurred=false, and error ACK cancel cleanly ---")
	panel.update_from_state(_make_tracked_frame("w-E", 4, "mochi-1", 50, 80, "wait", "", "wait", ""), "mochi-1")
	var seq_box := [500]
	var req1 := _arm_with_seq(panel, "EAT", seq_box)
	panel.receive_player_ack({"command": "step", "status": "ok", "player_seq": req1, "world_id": "w-E", "timeline_epoch": 4, "decision_occurred": false})
	_assert(not panel.is_check_armed(), "decision_occurred=false cancels armed prediction cleanly")

	var req2 := _arm_with_seq(panel, "EAT", seq_box)
	# Unrelated older seq error ACK must NOT cancel current armed prediction.
	panel.receive_player_ack({"command": "step", "status": "error", "player_seq": req2 - 1, "message": "stale"})
	_assert(panel.is_check_armed(), "mismatched older player_seq ACK does not cancel current prediction")
	# Matching seq error ACK DOES cancel cleanly.
	panel.receive_player_ack({"command": "step", "status": "error", "player_seq": req2, "message": "Unknown mochling_id"})
	_assert(not panel.is_check_armed(), "matching error ACK cancels armed prediction")

	_arm_with_seq(panel, "WAIT", seq_box)
	panel.update_from_state(_make_tracked_frame("w-F", 5, "mochi-1", 1, 1, "wait", "", "wait", ""), "mochi-1")
	_assert(not panel.is_check_armed(), "world_id / timeline_epoch shift cancels armed prediction cleanly")
