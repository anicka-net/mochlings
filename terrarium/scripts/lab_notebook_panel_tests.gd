extends SceneTree

# Headless tests for LabNotebookPanel (Living Lab hypothesis notebook).
# Run with: godot --headless --path terrarium -s scripts/lab_notebook_panel_tests.gd
#
# Epistemic contract under test:
# - A prediction is the PLAYER's hypothesis; the check compares it against BOTH
#   the brain's proposed action and the world's executed action, honestly
#   reporting clamps and mismatches.
# - Memory / Garden buttons emit the exact backend command schemas and never
#   claim a state the frame has not shown.

const NotebookScript = preload("res://scripts/lab_notebook_panel.gd")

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
	root.add_child(panel)
	await process_frame

	_test_hypothesis_selection(panel)
	_test_step_check_honest_comparison(panel)
	_test_memory_command_schema(panel)
	_test_garden_command_schema(panel)
	_test_garden_mode_observed_from_frame(panel)

	panel.free()
	print("=== Lab Notebook Summary: %d passed, %d failed ===" % [_passes, _failures])
	quit(1 if _failures > 0 else 0)


func _test_hypothesis_selection(panel: Control) -> void:
	print("\n--- Test 1: hypothesis verb selection ---")
	_assert(panel.get_hypothesis_verb() == "", "no hypothesis before any click")
	var eat_btn: Button = panel.get_node("VBox/VerbChips/EAT")
	eat_btn.set_pressed_no_signal(true)
	eat_btn.toggled.emit(true)
	_assert(panel.get_hypothesis_verb() == "EAT", "EAT chip records the hypothesis")
	var wait_btn: Button = panel.get_node("VBox/VerbChips/WAIT")
	wait_btn.set_pressed_no_signal(true)
	wait_btn.toggled.emit(true)
	_assert(panel.get_hypothesis_verb() == "WAIT", "WAIT chip replaces the hypothesis")
	_assert(not eat_btn.button_pressed, "previous chip deselects (single hypothesis)")
	wait_btn.set_pressed_no_signal(false)
	wait_btn.toggled.emit(false)
	_assert(panel.get_hypothesis_verb() == "", "deselecting clears the hypothesis")


func _test_step_check_honest_comparison(panel: Control) -> void:
	print("\n--- Test 2: Step & Check compares against BOTH proposed and executed ---")
	var cmds: Array = []
	panel.command_requested.connect(func(cmd: Dictionary) -> void: cmds.append(cmd))

	var eat_btn: Button = panel.get_node("VBox/VerbChips/EAT")
	eat_btn.set_pressed_no_signal(true)
	eat_btn.toggled.emit(true)
# Step & Check is the first button after the chips row.
	var step_btn: Button = panel.get_node("VBox/StepCheckButton")
	_assert(step_btn != null, "Step & Check button exists")
	step_btn.pressed.emit()
	_assert(cmds.size() == 1 and str(cmds[0].get("command", "")) == "step",
		"Step & Check emits exactly {command: step}")
	_assert(panel.is_check_armed(), "check is armed while waiting for the next frame")

	# Frame: brain proposed EAT, world clamped to WAIT (honest mismatch case).
	panel.update_from_state({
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
	var look_btn: Button = panel.get_node("VBox/VerbChips/LOOK")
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


func _test_memory_command_schema(panel: Control) -> void:
	print("\n--- Test 3: Memory toggle emits the exact H2 command schema ---")
	var cmds: Array = []
	panel.command_requested.connect(func(cmd: Dictionary) -> void: cmds.append(cmd))
	panel.update_from_state({"mochling": {}}, "mochi-7")

	var mem_btn: Button = panel.get_node("VBox/MemoryButton")
	_assert(mem_btn != null, "Memory toggle button exists")
	_assert(panel.get_memory_enabled() == true, "memory defaults to ON")

	mem_btn.set_pressed_no_signal(false)
	mem_btn.toggled.emit(false)
	_assert(cmds.size() == 1, "memory toggle emits one command")
	var cmd: Dictionary = cmds[0]
	_assert(str(cmd.get("command", "")) == "set_memory_enabled", "command is set_memory_enabled")
	_assert(cmd.get("enabled", null) == false, "enabled is a real bool false")
	_assert(str(cmd.get("actor_id", "")) == "mochi-7", "actor_id is the selected actor")
	_assert(mem_btn.text == "Memory: OFF (H2)", "button label reflects OFF")

	mem_btn.set_pressed_no_signal(true)
	mem_btn.toggled.emit(true)
	_assert(cmds.size() == 2 and cmds[1].get("enabled", null) == true, "re-enabling emits enabled=true")


func _test_garden_command_schema(panel: Control) -> void:
	print("\n--- Test 4: Garden toggle emits the exact g1/g2 command schema ---")
	var cmds: Array = []
	panel.command_requested.connect(func(cmd: Dictionary) -> void: cmds.append(cmd))

	var garden_btn: Button = panel.get_node("VBox/GardenButton")
	_assert(garden_btn != null, "Garden toggle button exists")

	garden_btn.pressed.emit()
	_assert(cmds.size() == 1, "garden toggle emits one command")
	var cmd: Dictionary = cmds[0]
	_assert(str(cmd.get("command", "")) == "set_garden_mode", "command is set_garden_mode")
	_assert(str(cmd.get("mode", "")) == "g2_hidden", "first press requests g2_hidden")
	_assert(garden_btn.text == "Garden: Hidden (g2)", "label reflects the requested g2 mode")

	garden_btn.pressed.emit()
	_assert(cmds.size() == 2 and str(cmds[1].get("mode", "")) == "g1_visible",
		"second press cycles back to g1_visible")


func _test_garden_mode_observed_from_frame(panel: Control) -> void:
	print("\n--- Test 5: observed garden mode comes from frames, never invented ---")
	panel.update_from_state({
		"mochling": {},
		"garden": {"observation_mode": "g2_hidden", "organism_can_perceive_ripeness": false, "plants": []},
	}, "mochi-1")
	_assert(panel.get_garden_mode() == "g2_hidden", "observed mode is g2_hidden from the frame")
	var garden_btn: Button = panel.get_node("VBox/GardenButton")
	_assert(garden_btn.text == "Garden: Hidden (g2)", "label follows the observed mode")
