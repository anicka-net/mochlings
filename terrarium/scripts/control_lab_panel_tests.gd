extends SceneTree

# Headless tests for ControlLabPanel (playable Control Lab).
# Run with: godot --headless --path terrarium -s res://scripts/control_lab_panel_tests.gd
#
# Covers:
# - Responsive layout at 1280x800 and 960x640 (fits viewport, avoids TopBar /
#   Talk bar / shelf / sibling panels, leaves the world center clear)
# - CARE | BODY | BRAIN tabs; BRAIN shows the exact backend steering label and
#   the honest affect_status notice; never displays "happiness neuron"
# - Per-actor projection when switching mochi-1 -> mochi-2
# - BODY slider drag -> set_body_state on drag_ended only, no fight with 20Hz snapshots
# - BRAIN steering toggle / mode chips / alpha slider / quick buttons / Reset /
#   Preview / Snapshot / Restore / Pause / Step command payloads
# - Baseline vs Steered comparison card (prob deltas, Changed vs Sham/Baseline badge)
# - Honest ACK banner (errors shown, never claims success before ACK)
# - Input isolation from TerrariumView / UIController while focused inside the panel

const LabScript = preload("res://scripts/control_lab_panel.gd")
const InspectorStyle = preload("res://scripts/inspector_panel_style.gd")

const VIEWPORT_SIZES := {
	"1280x800": Vector2i(1280, 800),
	"960x640": Vector2i(960, 640),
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
	print("=== Running Control Lab Panel Headless Tests ===")
	call_deferred("_run_all")


func _run_all() -> void:
	var panel: Control = LabScript.new()
	panel.visible = true
	root.add_child(panel)
	await process_frame

	await _test_tabs_and_brain_honesty(panel)
	_test_actor_switch(panel)
	await _test_body_slider_drag(panel)
	_test_brain_commands(panel)
	_test_experiment_bar_commands(panel)
	_test_care_commands(panel)
	_test_comparison_card(panel)
	_test_ack_honesty(panel)

	panel.queue_free()
	await process_frame

	await _test_integrated_layout_and_input_isolation()

	print("=== Control Lab Summary: %d passed, %d failed ===" % [_passes, _failures])
	quit(1 if _failures > 0 else 0)


# ------------------------------------------------------------------ fixtures

func _make_control_lab() -> Dictionary:
	return {
		"steering": {
			"available": true, "reason": "ok", "direction_id": "satiety_action_query",
			"label": "Satiety-related neural direction (experimental)",
			"locus": "action_query_final", "max_abs_alpha": 25.0,
			"expected_effects": "Steers the [ACTION_QUERY] residual along the empirical satiated-minus-hungry direction. Experimental only; does not encode happiness.",
			"sha256": "899915fe", "enabled": false, "alpha": 0.0,
			"is_active": false, "is_sham": true, "mode": "continuous",
			"one_shot_armed": false, "one_shot_consumed_tick": null,
		},
		"body": {"energy": 0.8, "hunger": 0.2, "fatigue": 0.1, "curiosity": 0.5},
		"body_baseline": null,
		"has_body_baseline": false,
		"last_body_intervention": null,
		"last_preview": null,
		"last_execution_diff": null,
		"affect_status": {
			"supported": false,
			"label": "Functional affect (research paused)",
			"note": "No validated happiness/valence mechanism exists in the current organism runtime; exploratory PR #52 showed baseline degradation and stays separate.",
		},
	}


func _make_preview() -> Dictionary:
	var base_probs := {"eat": 0.62, "approach": 0.10, "look": 0.08, "push": 0.05, "retreat": 0.05, "wait": 0.10}
	var steered_probs := {"eat": 0.41, "approach": 0.12, "look": 0.12, "push": 0.10, "retreat": 0.05, "wait": 0.20}
	var deltas := {"eat": -0.21, "approach": 0.02, "look": 0.04, "push": 0.05, "retreat": 0.0, "wait": 0.10}
	return {
		"tick": 12, "direction_id": "satiety_action_query",
		"label": "Satiety-related neural direction (experimental)",
		"locus": "action_query_final", "enabled": true, "alpha": 15.0,
		"is_active": true, "is_sham": false,
		"baseline": {
			"raw_verb_probs": base_probs.duplicate(),
			"post_mask_verb_probs": base_probs.duplicate(),
			"target_probabilities": [], "exploration_fired": false,
			"proposed_action": {"verb": "eat", "target_id": "berry_1"},
		},
		"steered": {
			"raw_verb_probs": steered_probs.duplicate(),
			"post_mask_verb_probs": steered_probs.duplicate(),
			"target_probabilities": [], "exploration_fired": false,
			"proposed_action": {"verb": "wait", "target_id": null},
		},
		"prob_deltas": deltas, "raw_prob_deltas": {}, "action_changed": true,
	}


func _make_execution_diff() -> Dictionary:
	var base_probs := {"eat": 0.62, "approach": 0.10, "look": 0.08, "push": 0.05, "retreat": 0.05, "wait": 0.10}
	var steered_probs := {"eat": 0.41, "approach": 0.12, "look": 0.12, "push": 0.10, "retreat": 0.05, "wait": 0.20}
	return {
		"decision_tick": 13, "steering_was_active": true, "steering_alpha": 15.0,
		"direction_id": "satiety_action_query", "mode": "continuous",
		"baseline_probs": base_probs, "steered_probs": steered_probs,
		"prob_deltas": {"eat": -0.21, "wait": 0.10},
		"baseline_proposed_action": {"verb": "eat", "target_id": "berry_1"},
		"proposed_action": {"verb": "wait", "target_id": null},
		"executed_action": {"verb": "wait", "target_id": null},
		"action_status": "ok", "execution_source": "controller",
		"action_changed_vs_baseline": true,
		"body_before": {"energy": 0.80, "hunger": 0.20, "fatigue": 0.10, "curiosity": 0.50},
		"body_after": {"energy": 0.81, "hunger": 0.18, "fatigue": 0.10, "curiosity": 0.50},
		"body_deltas": {"delta_energy": 0.01, "delta_hunger": -0.02, "delta_fatigue": 0.0, "delta_curiosity": 0.0},
	}


func _make_state(actor_id: String, actor_name: String, opts: Dictionary = {}) -> Dictionary:
	var cl := _make_control_lab()
	if opts.get("with_preview", false):
		cl["last_preview"] = _make_preview()
	if opts.get("with_diff", false):
		cl["last_execution_diff"] = _make_execution_diff()
	if opts.get("sham_preview", false):
		var p := _make_preview()
		p["is_sham"] = true
		p["action_changed"] = false
		p["prob_deltas"] = {"eat": 0.0, "wait": 0.0}
		cl["last_preview"] = p
		cl["last_execution_diff"] = null
	if opts.get("body", null) != null:
		cl["body"] = opts["body"]
	if opts.get("has_baseline", false):
		cl["body_baseline"] = {"energy": 0.8, "hunger": 0.2, "fatigue": 0.1, "curiosity": 0.5}
		cl["has_body_baseline"] = true
	if opts.get("steering_unavailable", false):
		cl["steering"]["available"] = false
		cl["steering"]["reason"] = "steering artifact missing: experiments/steering_exp1/artifacts/d_explore.pt"
	var can_feed := bool(opts.get("can_feed", false))
	var care_row := {
		"mochling_id": actor_id,
		"can_feed": can_feed,
		"reason": "" if can_feed else "Move hand within 1.5m of the selected Mochling",
		"entity_id": "berry_9" if can_feed else null,
		"cue": "red circle" if can_feed else "",
		"warning": "",
		"rest": {"active": false, "ticks": 0, "minimum_ticks": 4, "source": "none"},
		"exhaustion": {"active": false, "enabled": true, "ticks": 0},
	}
	if opts.get("warning", false):
		care_row["warning"] = "Energy critically low: at 0% this Mochling will become exhausted."
	return {
		"tick": 42, "sim_time": 12.5, "is_paused": bool(opts.get("paused", true)),
		"speed_multiplier": 1.0, "world_id": "w-test", "timeline_epoch": 1,
		"bounds": {"width": 16.0, "height": 12.0},
		"inspected_actor": {"id": actor_id, "name": actor_name},
		"mochling": {
			"position": {"x": float(opts.get("pos_x", 4.0)), "y": float(opts.get("pos_y", 5.0))},
			"action": {"verb": "wait", "target_id": null},
			"body": cl["body"],
		},
		"player": {"is_touching": bool(opts.get("touching", false)), "cursor_pos": {"x": 1.0, "y": 1.0}},
		"care": {"profile": {"name": "legacy"}, "actors": [care_row], "events": []},
		"control_lab": cl,
		"experiment_snapshot": opts.get("snapshot", null),
	}


func _collect_texts(node: Node, out: Array[String]) -> void:
	if node is Label:
		out.append((node as Label).text)
	if node is Button:
		out.append((node as Button).text)
	if node is CheckBox:
		out.append((node as CheckBox).text)
	for c in node.get_children():
		_collect_texts(c, out)


# --------------------------------------------------------------------- tests

func _test_tabs_and_brain_honesty(panel: Control) -> void:
	print("\n--- Test 1: tabs render; BRAIN shows exact backend labels; no 'happiness neuron' ---")
	panel.update_from_state(_make_state("mochi-1", "Maya"), "mochi-1")
	_assert(panel.get_header_text() == "Control Lab — Maya", "header shows 'Control Lab — Maya' (got: %s)" % panel.get_header_text())

	var tab_care: Control = panel.get_node("RootVBox/Scroll/VBox/TabCARE")
	var tab_body: Control = panel.get_node("RootVBox/Scroll/VBox/TabBODY")
	var tab_brain: Control = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN")
	_assert(tab_care.visible and not tab_body.visible and not tab_brain.visible, "CARE tab is the default")

	var chip_body: Button = panel.get_node("RootVBox/TabChips/TabBODY")
	chip_body.set_pressed_no_signal(true)
	chip_body.toggled.emit(true)
	await process_frame
	_assert(not tab_care.visible and tab_body.visible and not tab_brain.visible, "BODY tab switches cleanly")
	_assert(panel.get_current_tab() == "body", "current tab is body")

	var chip_brain: Button = panel.get_node("RootVBox/TabChips/TabBRAIN")
	chip_brain.set_pressed_no_signal(true)
	chip_brain.toggled.emit(true)
	await process_frame
	_assert(tab_brain.visible and not tab_body.visible, "BRAIN tab switches cleanly")

	var dir_label: Label = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/DirectionCard/DirectionInfoLabel")
	_assert(dir_label.text.contains("Satiety-related neural direction (experimental)"),
		"BRAIN shows the exact backend steering.label")
	_assert(dir_label.text.contains("Locus: action_query_final"), "BRAIN shows locus action_query_final")
	_assert(dir_label.text.contains("does not encode happiness"), "BRAIN shows honest expected_effects")

	var affect_label: Label = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/AffectCard/AffectLabel")
	_assert(affect_label.text.contains("Functional affect (research paused)"), "affect card shows affect_status.label")
	_assert(affect_label.text.contains("No validated happiness/valence mechanism exists"),
		"affect card shows the honest affect_status.note")
	var affect_card: Control = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/AffectCard")
	_assert(affect_card.mouse_filter == Control.MOUSE_FILTER_IGNORE, "affect card is strictly non-interactive")

	var texts: Array[String] = []
	_collect_texts(panel, texts)
	var joined := " ".join(texts)
	_assert(not joined.contains("happiness neuron"), "panel never displays 'happiness neuron'")
	_assert(not joined.contains("exploration neuron"), "panel never displays 'exploration neuron'")

	# Unavailable steering disables controls and shows the real reason.
	panel.update_from_state(_make_state("mochi-1", "Maya", {"steering_unavailable": true}), "mochi-1")
	var controls: Control = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/SteeringControls")
	_assert(not controls.visible, "steering controls hidden when steering.available == false")
	_assert(dir_label.text.contains("steering artifact missing"), "unavailable reason shown honestly (got: %s)" % dir_label.text)
	panel.update_from_state(_make_state("mochi-1", "Maya"), "mochi-1")
	_assert(controls.visible, "steering controls return when available again")


func _test_actor_switch(panel: Control) -> void:
	print("\n--- Test 2: per-actor projection mochi-1 -> mochi-2 ---")
	panel.update_from_state(_make_state("mochi-1", "Maya", {"body": {"energy": 0.8, "hunger": 0.2, "fatigue": 0.1, "curiosity": 0.5}}), "mochi-1")
	var hunger_slider: HSlider = panel.get_node("RootVBox/Scroll/VBox/TabBODY/HungerRow/HungerSlider")
	_assert(is_equal_approx(hunger_slider.value, 0.2), "mochi-1 hunger slider = 0.2 (got %f)" % hunger_slider.value)
	_assert(panel.get_header_text() == "Control Lab — Maya", "header is Maya for mochi-1")

	panel.update_from_state(_make_state("mochi-2", "Brio", {"body": {"energy": 0.4, "hunger": 0.65, "fatigue": 0.3, "curiosity": 0.9}}), "mochi-2")
	_assert(panel.get_header_text() == "Control Lab — Brio", "header switches to Brio for mochi-2 (got %s)" % panel.get_header_text())
	_assert(is_equal_approx(hunger_slider.value, 0.65), "hunger slider follows mochi-2 body (got %f)" % hunger_slider.value)
	var energy_slider: HSlider = panel.get_node("RootVBox/Scroll/VBox/TabBODY/EnergyRow/EnergySlider")
	_assert(is_equal_approx(energy_slider.value, 0.4), "energy slider follows mochi-2 body (got %f)" % energy_slider.value)


func _test_body_slider_drag(panel: Control) -> void:
	print("\n--- Test 3: BODY slider drag emits set_body_state only on drag_ended ---")
	var cmds: Array = []
	var cb3 := func(c: Dictionary) -> void: cmds.append(c.duplicate(true))
	panel.command_requested.connect(cb3)
	panel.update_from_state(_make_state("mochi-1", "Maya"), "mochi-1")

	var slider: HSlider = panel.get_node("RootVBox/Scroll/VBox/TabBODY/HungerRow/HungerSlider")
	slider.drag_started.emit()
	slider.set_value(0.77)
	await process_frame
	_assert(cmds.is_empty(), "no command while the slider is being dragged")
	# 20Hz snapshots must not fight the user's drag.
	var st := _make_state("mochi-1", "Maya", {"body": {"energy": 0.8, "hunger": 0.10, "fatigue": 0.1, "curiosity": 0.5}})
	panel.update_from_state(st, "mochi-1")
	_assert(is_equal_approx(slider.value, 0.77), "snapshot does not overwrite the slider mid-drag (got %f)" % slider.value)
	_assert(cmds.is_empty(), "still no command from snapshot overwrite")

	slider.drag_ended.emit(true)
	await process_frame
	_assert(cmds.size() == 1, "drag_ended(true) emits exactly one command")
	var cmd: Dictionary = cmds[0]
	_assert(str(cmd.get("command", "")) == "set_body_state", "command is set_body_state")
	_assert(str(cmd.get("mochling_id", "")) == "mochi-1", "set_body_state targets mochi-1")
	_assert(cmd.has("hunger") and is_equal_approx(float(cmd["hunger"]), 0.77), "hunger sent as snapped 0.77 (got %s)" % str(cmd.get("hunger")))
	_assert(not cmd.has("energy") and not cmd.has("fatigue") and not cmd.has("curiosity"),
		"only the dragged drive is sent")

	# drag_ended(false) sends nothing.
	cmds.clear()
	slider.drag_started.emit()
	slider.set_value(0.5)
	slider.drag_ended.emit(false)
	_assert(cmds.is_empty(), "drag_ended(false) emits nothing")

	# After the drag ends, snapshots drive the slider again.
	panel.update_from_state(_make_state("mochi-1", "Maya", {"body": {"energy": 0.8, "hunger": 0.33, "fatigue": 0.1, "curiosity": 0.5}}), "mochi-1")
	_assert(is_equal_approx(slider.value, 0.33), "slider follows snapshots again after drag_ended (got %f)" % slider.value)

	# Preset chip sends a multi-drive set_body_state; restore button gating.
	cmds.clear()
	var preset_fed: Button = panel.get_node("RootVBox/Scroll/VBox/TabBODY/PresetChips/PresetFed")
	preset_fed.pressed.emit()
	_assert(cmds.size() == 1 and str(cmds[0].get("command", "")) == "set_body_state", "Fed preset emits set_body_state")
	_assert(float(cmds[0].get("hunger", 1.0)) == 0.05 and float(cmds[0].get("energy", 0.0)) == 0.95,
		"Fed preset sends hunger=0.05 energy=0.95")
	var restore_btn: Button = panel.get_node("RootVBox/Scroll/VBox/TabBODY/BtnRestoreBody")
	_assert(restore_btn.disabled, "Restore Pre-Edit Body disabled without a baseline")
	panel.update_from_state(_make_state("mochi-1", "Maya", {"has_baseline": true}), "mochi-1")
	_assert(not restore_btn.disabled, "Restore Pre-Edit Body enabled when has_body_baseline")
	cmds.clear()
	restore_btn.pressed.emit()
	_assert(cmds.size() == 1 and str(cmds[0].get("command", "")) == "restore_body_baseline"
		and str(cmds[0].get("mochling_id", "")) == "mochi-1",
		"Restore emits restore_body_baseline for mochi-1")
	panel.command_requested.disconnect(cb3)


func _test_brain_commands(panel: Control) -> void:
	print("\n--- Test 4: BRAIN steering controls emit honest set_steering / preview commands ---")
	var cmds: Array = []
	var cb := func(c: Dictionary) -> void: cmds.append(c.duplicate(true))
	panel.command_requested.connect(cb)
	panel.update_from_state(_make_state("mochi-1", "Maya"), "mochi-1")

	var enable: CheckBox = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/SteeringControls/BtnEnableSteering")
	enable.set_pressed_no_signal(true)
	enable.toggled.emit(true)
	_assert(cmds.size() == 1, "enable toggle emits one command")
	var c0: Dictionary = cmds[0]
	_assert(str(c0.get("command", "")) == "set_steering", "enable emits set_steering")
	_assert(str(c0.get("mochling_id", "")) == "mochi-1", "set_steering targets mochi-1")
	_assert(str(c0.get("direction_id", "")) == "satiety_action_query", "direction_id from backend catalog")
	_assert(c0.get("enabled") == true and c0.get("preview") == true, "enabled=true preview=true")
	_assert(str(c0.get("mode", "")) == "continuous", "default mode continuous")
	_assert(float(c0.get("alpha", 1.0)) == 0.0, "default alpha 0.0")

	# Mode chip -> one_shot
	cmds.clear()
	var chip_one: Button = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/SteeringControls/ModeRow/ModeChipOneShot")
	chip_one.set_pressed_no_signal(true)
	chip_one.toggled.emit(true)
	_assert(cmds.size() == 1 and str(cmds[0].get("mode", "")) == "one_shot", "one-shot chip sends mode=one_shot")

	# Alpha slider: live label while dragging, command only on drag_ended.
	cmds.clear()
	var alpha: HSlider = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/SteeringControls/AlphaRow/AlphaSlider")
	var alpha_lbl: Label = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/SteeringControls/AlphaRow/AlphaValueLabel")
	alpha.drag_started.emit()
	alpha.set_value(15.0)
	_assert(cmds.is_empty(), "no set_steering spam while dragging alpha")
	_assert(alpha_lbl.text.contains("+15.0"), "alpha label updates live while dragging (got %s)" % alpha_lbl.text)
	# Snapshot must not move the alpha slider mid-drag.
	panel.update_from_state(_make_state("mochi-1", "Maya"), "mochi-1")
	_assert(is_equal_approx(alpha.value, 15.0), "snapshot does not overwrite alpha mid-drag")
	alpha.drag_ended.emit(true)
	_assert(cmds.size() == 1 and str(cmds[0].get("command", "")) == "set_steering"
		and is_equal_approx(float(cmds[0].get("alpha", 0.0)), 15.0),
		"drag_ended sends set_steering with alpha=+15.0")

	# Quick buttons + reset.
	cmds.clear()
	var q_m15: Button = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/SteeringControls/AlphaQuickRow/BtnAlphaM15")
	q_m15.pressed.emit()
	_assert(cmds.size() == 1 and is_equal_approx(float(cmds[0].get("alpha", 0.0)), -15.0), "-15 quick button sends alpha=-15")
	var q_p15: Button = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/SteeringControls/AlphaQuickRow/BtnAlphaP15")
	q_p15.pressed.emit()
	_assert(is_equal_approx(float(cmds[1].get("alpha", 0.0)), 15.0), "+15 quick button sends alpha=+15")
	var q_reset: Button = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/SteeringControls/AlphaQuickRow/BtnResetAlpha")
	q_reset.pressed.emit()
	_assert(str(cmds[2].get("command", "")) == "set_steering" and is_equal_approx(float(cmds[2].get("alpha", 1.0)), 0.0),
		"Reset α = 0 sends alpha 0.0")
	_assert(is_equal_approx(alpha.value, 0.0), "reset moves the slider to 0")

	# Preview Now -> preview_control_lab with actor id.
	cmds.clear()
	var btn_preview: Button = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/SteeringControls/BtnPreview")
	btn_preview.pressed.emit()
	_assert(cmds.size() == 1 and str(cmds[0].get("command", "")) == "preview_control_lab"
		and str(cmds[0].get("mochling_id", "")) == "mochi-1",
		"Preview Now emits preview_control_lab for mochi-1")

	# Mode status labels reflect one-shot state from the backend.
	var st := _make_state("mochi-1", "Maya")
	st["control_lab"]["steering"]["one_shot_armed"] = true
	st["control_lab"]["steering"]["mode"] = "one_shot"
	panel.update_from_state(st, "mochi-1")
	var mode_lbl: Label = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/SteeringControls/ModeRow/ModeStatusLabel")
	_assert(mode_lbl.text == "Armed (next step)", "one-shot armed shows 'Armed (next step)' (got %s)" % mode_lbl.text)
	st["control_lab"]["steering"]["one_shot_armed"] = false
	st["control_lab"]["steering"]["one_shot_consumed_tick"] = 77
	panel.update_from_state(st, "mochi-1")
	_assert(mode_lbl.text == "Consumed @ tick 77", "consumed one-shot shows 'Consumed @ tick 77' (got %s)" % mode_lbl.text)

	panel.command_requested.disconnect(cb)


func _test_experiment_bar_commands(panel: Control) -> void:
	print("\n--- Test 5: experiment bar (Pause/Step/Snapshot/Restore) payloads ---")
	var cmds: Array = []
	var cb := func(c: Dictionary) -> void: cmds.append(c.duplicate(true))
	panel.command_requested.connect(cb)

	panel.update_from_state(_make_state("mochi-1", "Maya", {"paused": true}), "mochi-1")
	var btn_pause: Button = panel.get_node("RootVBox/ExperimentBar/BtnPauseResume")
	var btn_step: Button = panel.get_node("RootVBox/ExperimentBar/BtnStep")
	var btn_snap: Button = panel.get_node("RootVBox/ExperimentBar/BtnSnapshot")
	var btn_restore: Button = panel.get_node("RootVBox/ExperimentBar/BtnRestore")
	var snap_lbl: Label = panel.get_node("RootVBox/SnapshotTickLabel")
	_assert(btn_pause.text == "Resume", "paused world shows Resume")
	_assert(not btn_step.disabled, "Step 1 enabled while paused")
	_assert(btn_restore.disabled, "Restore disabled without a snapshot")
	_assert(snap_lbl.text.contains("no snapshot"), "snapshot indicator shows none")

	btn_pause.pressed.emit()
	_assert(str(cmds[0].get("command", "")) == "resume" and not cmds[0].has("mochling_id"),
		"Resume is world-level (no mochling_id)")
	btn_step.pressed.emit()
	_assert(str(cmds[1].get("command", "")) == "step" and str(cmds[1].get("mochling_id", "")) == "mochi-1",
		"Step 1 emits step with mochling_id")
	btn_snap.pressed.emit()
	_assert(str(cmds[2].get("command", "")) == "capture_experiment_snapshot" and not cmds[2].has("mochling_id"),
		"Snapshot emits capture_experiment_snapshot without mochling_id")

	# Unpaused world: Step disabled, button says Pause.
	panel.update_from_state(_make_state("mochi-1", "Maya", {"paused": false}), "mochi-1")
	_assert(btn_pause.text == "Pause" and btn_step.disabled, "running world shows Pause + disabled Step 1")
	cmds.clear()
	btn_pause.pressed.emit()
	_assert(str(cmds[0].get("command", "")) == "pause" and not cmds[0].has("mochling_id"), "Pause is world-level")

	# Snapshot present -> restore enabled + tick indicator.
	panel.update_from_state(_make_state("mochi-1", "Maya", {
		"snapshot": {"has_snapshot": true, "captured_tick": 123, "captured_sim_time": 40.0, "captured_world_id": "w-test"},
	}), "mochi-1")
	_assert(not btn_restore.disabled, "Restore enabled when experiment_snapshot.has_snapshot")
	_assert(snap_lbl.text.contains("t=123"), "snapshot tick indicator shows t=123 (got %s)" % snap_lbl.text)
	cmds.clear()
	btn_restore.pressed.emit()
	_assert(str(cmds[0].get("command", "")) == "restore_experiment_snapshot" and not cmds[0].has("mochling_id"),
		"Restore emits restore_experiment_snapshot without mochling_id")
	panel.command_requested.disconnect(cb)


func _test_care_commands(panel: Control) -> void:
	print("\n--- Test 6: CARE tab real world commands + honest feeding status ---")
	var cmds: Array = []
	var cb := func(c: Dictionary) -> void: cmds.append(c.duplicate(true))
	panel.command_requested.connect(cb)

	panel.update_from_state(_make_state("mochi-1", "Maya", {"pos_x": 4.0, "pos_y": 5.0}), "mochi-1")
	var status_lbl: Label = panel.get_node("RootVBox/Scroll/VBox/TabCARE/CareStatusLabel")
	var btn_feed: Button = panel.get_node("RootVBox/Scroll/VBox/TabCARE/BtnHandFeed")
	_assert(status_lbl.text.contains("Move hand within 1.5m"), "denial reason shown honestly (got %s)" % status_lbl.text)
	_assert(btn_feed.disabled, "Hand-Feed disabled when can_feed == false")
	btn_feed.pressed.emit()
	_assert(cmds.is_empty(), "disabled Hand-Feed emits nothing")

	panel.update_from_state(_make_state("mochi-1", "Maya", {"can_feed": true, "warning": true}), "mochi-1")
	_assert(not btn_feed.disabled, "Hand-Feed enabled when can_feed")
	_assert(status_lbl.text.contains("Energy critically low"), "warning shown from care row (got %s)" % status_lbl.text)
	btn_feed.pressed.emit()
	_assert(cmds.size() == 1 and str(cmds[0].get("command", "")) == "hand_feed"
		and str(cmds[0].get("mochling_id", "")) == "mochi-1"
		and str(cmds[0].get("entity_id", "")) == "berry_9",
		"Hand-Feed emits hand_feed with mochling_id + entity_id")

	cmds.clear()
	var btn_berry: Button = panel.get_node("RootVBox/Scroll/VBox/TabCARE/BtnDropBerry")
	btn_berry.pressed.emit()
	_assert(str(cmds[0].get("command", "")) == "spawn_object" and str(cmds[0].get("kind", "")) == "food"
		and str(cmds[0].get("shape", "")) == "circle" and str(cmds[0].get("color", "")) == "red"
		and is_equal_approx(float(cmds[0].get("x", 0.0)), 4.45) and is_equal_approx(float(cmds[0].get("y", 0.0)), 5.0)
		and not cmds[0].has("mochling_id"),
		"Drop Berry spawns real food beside the Mochling (x=4.45, y=5.0), world-level")

	var btn_toy: Button = panel.get_node("RootVBox/Scroll/VBox/TabCARE/BtnDropToy")
	btn_toy.pressed.emit()
	_assert(str(cmds[1].get("command", "")) == "spawn_object" and str(cmds[1].get("kind", "")) == "toy"
		and str(cmds[1].get("shape", "")) == "star" and str(cmds[1].get("color", "")) == "blue",
		"Drop Toy spawns a blue star toy")

	# Clamping near the right edge.
	panel.update_from_state(_make_state("mochi-1", "Maya", {"pos_x": 15.9, "pos_y": 11.9}), "mochi-1")
	cmds.clear()
	btn_berry.pressed.emit()
	_assert(is_equal_approx(float(cmds[0].get("x", 0.0)), 15.5) and is_equal_approx(float(cmds[0].get("y", 0.0)), 11.5),
		"spawn position clamped inside bounds (15.5, 11.5) (got %s, %s)" % [str(cmds[0].get("x")), str(cmds[0].get("y"))])

	var btn_hand: Button = panel.get_node("RootVBox/Scroll/VBox/TabCARE/BtnMoveHand")
	btn_hand.pressed.emit()
	_assert(str(cmds[1].get("command", "")) == "move_hand"
		and is_equal_approx(float(cmds[1].get("x", 0.0)), 15.9) and not cmds[1].has("mochling_id"),
		"Move Hand Here emits world-level move_hand at the Mochling position")

	var btn_pet: Button = panel.get_node("RootVBox/Scroll/VBox/TabCARE/BtnPet")
	btn_pet.set_pressed_no_signal(true)
	btn_pet.toggled.emit(true)
	_assert(str(cmds[2].get("command", "")) == "move_hand"
		and is_equal_approx(float(cmds[2].get("x", 0.0)), 15.9) and not cmds[2].has("mochling_id"),
		"Pet moves the caretaker hand to the Mochling first so petting never fails out of range")
	_assert(str(cmds[3].get("command", "")) == "touch_mochling" and cmds[3].get("is_touching") == true
		and str(cmds[3].get("mochling_id", "")) == "mochi-1",
		"Pet emits touch_mochling is_touching=true right after moving the hand")
	_assert(btn_pet.text == "Stop Petting", "Pet toggle reads Stop Petting while active")

	var btn_nest: Button = panel.get_node("RootVBox/Scroll/VBox/TabCARE/BtnGuideNest")
	btn_nest.pressed.emit()
	_assert(str(cmds[4].get("command", "")) == "guide_to_nest" and str(cmds[4].get("mochling_id", "")) == "mochi-1",
		"Guide to Nest emits guide_to_nest with mochling_id")

	# Pet button label syncs from the authoritative player.is_touching frame.
	panel.update_from_state(_make_state("mochi-1", "Maya", {"touching": true}), "mochi-1")
	_assert(btn_pet.button_pressed and btn_pet.text == "Stop Petting", "Pet state syncs from player.is_touching")
	panel.command_requested.disconnect(cb)


func _test_comparison_card(panel: Control) -> void:
	print("\n--- Test 7: Baseline vs Steered comparison card renders deltas + badge ---")
	panel.update_from_state(_make_state("mochi-1", "Maya", {"with_preview": true, "with_diff": true}), "mochi-1")
	var text: String = panel.get_comparison_text()
	_assert(text.contains("EAT"), "comparison lists EAT row")
	_assert(text.contains("Δ -21.0"), "EAT delta rendered signed (got: %s)" % text)
	_assert(text.contains("62%") and text.contains("41%"), "baseline 62% vs steered 41% shown")
	_assert(text.contains("Changed"), "action_changed badge shows Changed")
	_assert(text.contains("Executed: WAIT"), "latest executed action + status shown")
	_assert(text.contains("ΔE +0.010") and text.contains("ΔH -0.020"), "physiological deltas shown (ΔE/ΔH)")
	_assert(text.contains("decision t=13"), "decision tick shown")

	panel.update_from_state(_make_state("mochi-1", "Maya", {"sham_preview": true}), "mochi-1")
	text = panel.get_comparison_text()
	_assert(text.contains("Sham/Baseline"), "sham preview badge shows Sham/Baseline (got: %s)" % text)

	panel.update_from_state(_make_state("mochi-1", "Maya"), "mochi-1")
	text = panel.get_comparison_text()
	_assert(text.contains("no preview yet"), "empty state shows honest placeholder, not fabricated data")


func _test_ack_honesty(panel: Control) -> void:
	print("\n--- Test 8: ACK banner is honest — errors shown, no success before ACK ---")
	var cmds: Array = []
	var cb := func(c: Dictionary) -> void: cmds.append(c.duplicate(true))
	panel.command_requested.connect(cb)
	panel.update_from_state(_make_state("mochi-1", "Maya"), "mochi-1")

	var btn_snap: Button = panel.get_node("RootVBox/ExperimentBar/BtnSnapshot")
	btn_snap.pressed.emit()
	var banner: String = panel.get_ack_banner_text()
	_assert(banner.contains("waiting for backend ACK"), "after sending, banner says waiting (got %s)" % banner)
	_assert(not banner.contains("OK") and not banner.contains("confirmed"), "no client-side success before ACK")

	panel.on_player_ack({"command": "capture_experiment_snapshot", "status": "error", "message": "disk full"})
	banner = panel.get_ack_banner_text()
	_assert(banner.contains("Error") and banner.contains("disk full"), "error ACK displays the real backend message (got %s)" % banner)

	btn_snap.pressed.emit()
	panel.on_player_ack({"command": "capture_experiment_snapshot", "status": "ok", "snapshot": {"has_snapshot": true, "captured_tick": 5}})
	banner = panel.get_ack_banner_text()
	_assert(banner.contains("OK") and banner.contains("confirmed by backend"), "ok ACK shows backend confirmation (got %s)" % banner)

	# Steering pending flag clears on ack so snapshots can re-sync controls.
	var enable: CheckBox = panel.get_node("RootVBox/Scroll/VBox/TabBRAIN/SteeringControls/BtnEnableSteering")
	enable.set_pressed_no_signal(true)
	enable.toggled.emit(true)
	_assert(panel.is_steering_pending(), "set_steering marks pending until ACK")
	panel.on_player_ack({"command": "set_steering", "status": "ok"})
	_assert(not panel.is_steering_pending(), "ok ACK clears steering pending")
	panel.on_player_ack({"command": "set_steering", "status": "error", "message": "provenance mismatch"})
	_assert(panel.get_ack_banner_text().contains("provenance mismatch"), "steering rejection reason displayed")
	panel.command_requested.disconnect(cb)


# ------------------------------------------------------- integrated main.tscn

func _test_integrated_layout_and_input_isolation() -> void:
	print("\n--- Test 9 & 10: main.tscn layout at 1280x800 / 960x640 + input isolation ---")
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

	var panel: Control = main_node.get_node_or_null("ControlLabPanel")
	var view: Control = main_node.get_node_or_null("TerrariumView")
	var ui_ctrl: Control = main_node.get_node_or_null("UIController")
	_assert(panel != null and view != null and ui_ctrl != null,
		"main.tscn instantiates ControlLabPanel, TerrariumView, UIController")
	_assert(panel.name == "ControlLabPanel", "panel node is named ControlLabPanel")

	var btn_lab: Button = ui_ctrl.get_node_or_null("TopBar/HBox/BtnControlLab")
	_assert(btn_lab != null and btn_lab.text == "Control Lab (C)" and btn_lab.toggle_mode,
		"TopBar has BtnControlLab 'Control Lab (C)' toggle next to BtnNotebook")

	# Feed a world state so the panel has a selected actor and control_lab projection.
	var env := {
		"id": "mochi-1", "name": "Maya",
		"state": {"position": {"x": 4.0, "y": 5.0}, "action": {"verb": "wait", "target_id": null},
			"body": {"energy": 0.8, "hunger": 0.2, "fatigue": 0.1, "curiosity": 0.5}},
		"control_lab": _make_control_lab(),
	}
	main_node._on_world_state_updated({
		"tick": 42, "sim_time": 12.5, "is_paused": true, "speed_multiplier": 1.0,
		"bounds": {"width": 16.0, "height": 12.0}, "world_id": "w-test", "timeline_epoch": 1,
		"mochlings": [env],
		"mochling": env["state"], "player": {"is_touching": false},
		"care": {"actors": [{"mochling_id": "mochi-1", "can_feed": false, "reason": "Move hand within 1.5m", "entity_id": null}]},
		"experiment_snapshot": null,
	})
	await process_frame
	_assert(panel.get_header_text().contains("Maya"), "panel received projected control_lab + actor via _refresh_inspector_projections (got %s)" % panel.get_header_text())

	# _send_command must not inject mochling_id into world-level commands.
	var c_world := {"command": "capture_experiment_snapshot"}
	main_node._send_command(c_world)
	_assert(not c_world.has("mochling_id") and c_world.has("player_seq"),
		"_send_command stamps player_seq but no mochling_id on world-level commands")
	var c_spawn := {"command": "spawn_object", "kind": "food", "shape": "circle", "color": "red", "x": 1.0, "y": 1.0}
	main_node._send_command(c_spawn)
	_assert(not c_spawn.has("mochling_id"), "spawn_object gets no mochling_id injected")
	var c_hand := {"command": "move_hand", "x": 2.0, "y": 2.0}
	main_node._send_command(c_hand)
	_assert(not c_hand.has("mochling_id"), "move_hand gets no mochling_id injected")
	var c_step := {"command": "step"}
	main_node._send_command(c_step)
	_assert(str(c_step.get("mochling_id", "")) == "mochi-1", "actor-targeted step defaults mochling_id to the selection")

	# Toggle open via the UIController signal; button state syncs.
	ui_ctrl.toggle_control_lab_requested.emit()
	for _i in range(3):
		await process_frame
	_assert(panel.visible, "toggle_control_lab_requested opens ControlLabPanel")
	_assert(btn_lab.button_pressed, "BtnControlLab pressed state syncs ON")

	# Responsive layout at both sizes.
	var top_bar: Control = ui_ctrl.get_node("TopBar")
	var talk_toggle: Control = ui_ctrl.get_node("BtnTalkToggle")
	var conv_bar: Control = ui_ctrl.get_node("ConversationBar")
	for label in VIEWPORT_SIZES.keys():
		var target: Vector2i = VIEWPORT_SIZES[label]
		root.content_scale_size = target
		root.size = target
		main_node._update_control_lab_layout(true)
		for _i in range(3):
			await process_frame
		var vp: Rect2 = panel.get_viewport_rect()
		var rect: Rect2 = panel.get_global_rect()
		var inside := rect.position.x >= -0.5 and rect.position.y >= -0.5 and rect.end.x <= vp.size.x + 0.5 and rect.end.y <= vp.size.y + 0.5
		_assert(inside, "(%s) panel rect %s fits inside viewport %s" % [label, str(rect), str(vp.size)])
		_assert(rect.size.x >= 200.0 and rect.size.y >= 100.0, "(%s) panel remains usable %s" % [label, str(rect.size)])
		_assert(not rect.intersects(top_bar.get_global_rect()), "(%s) panel does not cover TopBar" % label)
		_assert(not rect.intersects(talk_toggle.get_global_rect()), "(%s) panel does not cover BtnTalkToggle" % label)
		_assert(not rect.intersects(conv_bar.get_global_rect()), "(%s) panel does not cover ConversationBar" % label)
		var shelf_rect := Rect2(view.shelf_origin, view.shelf_size)
		_assert(not rect.intersects(shelf_rect), "(%s) panel does not overlap supplies shelf" % label)
		var center := vp.size * 0.5
		_assert(not rect.has_point(center), "(%s) panel leaves the world center %s clear" % [label, str(center)])
		_assert(rect.position.y >= 28.0 - 0.5, "(%s) panel starts below the top bar (y=%f)" % [label, rect.position.y])

	# Coexistence with the Lab Notebook at 1280x800.
	root.content_scale_size = VIEWPORT_SIZES["1280x800"]
	root.size = VIEWPORT_SIZES["1280x800"]
	ui_ctrl.toggle_notebook_requested.emit()
	for _i in range(3):
		await process_frame
	var notebook: Control = main_node.get_node("LabNotebookPanel")
	main_node._update_control_lab_layout(true)
	main_node._update_lab_notebook_layout(true)
	for _i in range(3):
		await process_frame
	_assert(notebook.visible and panel.visible, "notebook and control lab can be open together")
	_assert(not panel.get_global_rect().intersects(notebook.get_global_rect()),
		"control lab and notebook do not overlap (%s vs %s)" % [str(panel.get_global_rect()), str(notebook.get_global_rect())])
	ui_ctrl.toggle_notebook_requested.emit()
	for _i in range(3):
		await process_frame

	# Coexistence with F1 DebugOverlay at 960x640.
	root.content_scale_size = VIEWPORT_SIZES["960x640"]
	root.size = VIEWPORT_SIZES["960x640"]
	var debug_panel: Control = main_node.get_node("DebugOverlay")
	debug_panel.toggle_overlay()
	main_node._sync_mode_buttons()
	for _i in range(3):
		await process_frame
	_assert(not panel.get_global_rect().intersects(debug_panel.get_global_rect()),
		"(960x640) control lab avoids open DebugOverlay (%s vs %s)" % [str(panel.get_global_rect()), str(debug_panel.get_global_rect())])
	debug_panel.toggle_overlay()
	main_node._sync_mode_buttons()
	root.content_scale_size = VIEWPORT_SIZES["1280x800"]
	root.size = VIEWPORT_SIZES["1280x800"]
	for _i in range(3):
		await process_frame

	# ---- Input isolation ----
	var terr_cmds: Array = []
	var ui_cmds: Array = []
	view.command_requested.connect(func(c: Dictionary) -> void: terr_cmds.append(c))
	ui_ctrl.command_requested.connect(func(c: Dictionary) -> void: ui_cmds.append(c))

	# Switch to BODY tab and force a compact panel so the scroll area overflows.
	var chip_body: Button = panel.get_node("RootVBox/TabChips/TabBODY")
	chip_body.set_pressed_no_signal(true)
	chip_body.toggled.emit(true)
	panel._apply_viewport_layout(Vector2(1280, 300), [Rect2(view.shelf_origin, view.shelf_size)])
	for _i in range(2):
		await process_frame
	var slider: HSlider = panel.get_node("RootVBox/Scroll/VBox/TabBODY/HungerRow/HungerSlider")
	var inside_pt: Vector2 = slider.get_global_rect().get_center()
	_assert(panel.get_global_rect().has_point(inside_pt), "slider point is inside the panel rect")
	_assert(view._is_point_over_blocking_panel(inside_pt), "_is_point_over_blocking_panel recognizes ControlLabPanel")

	var scroll: ScrollContainer = panel.get_node("RootVBox/Scroll")
	scroll.scroll_vertical = 0

	# Mouse motion inside panel: no world move_hand.
	var mm := InputEventMouseMotion.new()
	mm.position = inside_pt
	mm.global_position = inside_pt
	root.push_input(mm)
	await process_frame
	_assert(terr_cmds.is_empty(), "mouse motion inside ControlLabPanel never emits world commands")

	# Left click inside panel: no grab / touch.
	var lmb := InputEventMouseButton.new()
	lmb.button_index = MOUSE_BUTTON_LEFT
	lmb.pressed = true
	lmb.position = inside_pt
	lmb.global_position = inside_pt
	root.push_input(lmb)
	await process_frame
	lmb.pressed = false
	root.push_input(lmb)
	await process_frame
	_assert(terr_cmds.is_empty() and not view.is_dragging and not view.is_caretaker_touching,
		"left click inside panel never starts a world grab or caretaker touch")

	# Middle click inside panel: no camera pan.
	var mmb := InputEventMouseButton.new()
	mmb.button_index = MOUSE_BUTTON_MIDDLE
	mmb.pressed = true
	mmb.position = inside_pt
	mmb.global_position = inside_pt
	root.push_input(mmb)
	await process_frame
	_assert(not view.is_panning_camera, "middle click inside panel never starts camera pan")

	# Wheel over panel: scrolls the panel, never the camera.
	var cam_x: float = view.camera_scroll_x
	var cam_y: float = view.camera_scroll_y
	var wheel := InputEventMouseButton.new()
	wheel.button_index = MOUSE_BUTTON_WHEEL_DOWN
	wheel.pressed = true
	wheel.position = inside_pt
	wheel.global_position = inside_pt
	root.push_input(wheel)
	for _i in range(2):
		await process_frame
	_assert(scroll.scroll_vertical > 0, "wheel over panel scrolls the panel (%d)" % scroll.scroll_vertical)
	_assert(is_equal_approx(view.camera_scroll_x, cam_x) and is_equal_approx(view.camera_scroll_y, cam_y)
		and not view.is_panning_camera, "wheel inside panel never moves the world camera")

	# Keyboard focus inside panel: arrows/space/hotkeys never reach the world.
	slider.grab_focus()
	await process_frame
	_assert(panel.has_focus_within(), "slider inside panel holds keyboard focus")
	_assert(InspectorStyle.is_focus_in_panel(root, "ControlLabPanel"), "is_focus_in_panel detects ControlLabPanel focus")
	view.camera_mode = "manual"
	var cam_tx: float = view.target_camera_scroll_x
	var cam_ty: float = view.target_camera_scroll_y

	var key_down := InputEventKey.new()
	key_down.keycode = KEY_DOWN
	key_down.pressed = true
	root.push_input(key_down)
	await process_frame
	_assert(is_equal_approx(view.target_camera_scroll_x, cam_tx) and is_equal_approx(view.target_camera_scroll_y, cam_ty),
		"Down arrow while ControlLabPanel focused never pans the camera")

	var key_space := InputEventKey.new()
	key_space.keycode = KEY_SPACE
	key_space.pressed = true
	root.push_input(key_space)
	await process_frame
	_assert(ui_cmds.is_empty(), "Space inside ControlLabPanel never toggles world Play/Pause")

	var key_h := InputEventKey.new()
	key_h.keycode = KEY_H
	key_h.pressed = true
	root.push_input(key_h)
	await process_frame
	var help_panel: Control = ui_ctrl.get_node("HelpPanel")
	_assert(not help_panel.visible, "H inside ControlLabPanel never opens Help")

	var key_t := InputEventKey.new()
	key_t.keycode = KEY_T
	key_t.pressed = true
	root.push_input(key_t)
	await process_frame
	_assert(not conv_bar.visible, "T inside ControlLabPanel never opens the Talk bar")

	var key_c := InputEventKey.new()
	key_c.keycode = KEY_C
	key_c.pressed = true
	root.push_input(key_c)
	await process_frame
	_assert(panel.visible and btn_lab.button_pressed, "C inside ControlLabPanel never re-toggles the panel")

	var key_n := InputEventKey.new()
	key_n.keycode = KEY_N
	key_n.pressed = true
	root.push_input(key_n)
	await process_frame
	_assert(not notebook.visible, "N inside ControlLabPanel never opens the Notebook")

	# Escape releases focus; then C toggles closed from the world level.
	var key_esc := InputEventKey.new()
	key_esc.keycode = KEY_ESCAPE
	key_esc.pressed = true
	root.push_input(key_esc)
	await process_frame
	_assert(not panel.has_focus_within(), "Escape releases panel focus cleanly")
	root.push_input(key_c)
	await process_frame
	_assert(not panel.visible and not btn_lab.button_pressed, "C with no panel focus toggles Control Lab closed + button syncs")
	root.push_input(key_c)
	for _i in range(2):
		await process_frame
	_assert(panel.visible, "C reopens the Control Lab")

	# Close button hides the panel and unchecks the TopBar button.
	var close_btn: Button = panel.get_node("RootVBox/HeaderBox/HeaderRow/BtnClose")
	close_btn.pressed.emit()
	for _i in range(2):
		await process_frame
	_assert(not panel.visible and not btn_lab.button_pressed, "BtnClose hides panel and unchecks BtnControlLab")

	main_node.queue_free()
	await process_frame
