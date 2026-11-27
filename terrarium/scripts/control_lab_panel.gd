extends PanelContainer

# ControlLabPanel: playable Control Lab for the selected Mochling.
# Honesty rules preserved verbatim:
# - Every mutation goes through command_requested -> main._send_command and is
#   only treated as applied when the backend player_ack says so. The panel
#   never fabricates client-side success.
# - No fabricated affect: the BRAIN tab shows the backend's exact
#   steering.label and affect_status note. Nothing here is ever called a
#   "happiness neuron" or "exploration neuron".
# - BODY tab is an artificial physiology sandbox: it updates the live
#   BodyState via set_body_state and never claims to write engrams.

signal command_requested(cmd: Dictionary)
signal close_requested()

const InspectorStyle = preload("res://scripts/inspector_panel_style.gd")

const ACCENT := InspectorStyle.ACCENT
const ACTIVE := InspectorStyle.ACTIVE
const TEXT_MAIN := InspectorStyle.TEXT_MAIN
const TEXT_DIM := InspectorStyle.TEXT_DIM
const WARN := InspectorStyle.WARN

const PANEL_MAX_WIDTH := 360.0
const PANEL_MIN_WIDTH := 240.0
const PANEL_MIN_HEIGHT := 120.0
const VIEWPORT_MARGIN := 8.0
const TOP_BAR_CLEARANCE := 36.0
const DOCK_RIGHT_MARGIN := 16.0
const OBSTACLE_GAP := 10.0
const SCROLL_WHEEL_STEP := 28.0

const DRIVES := ["hunger", "energy", "fatigue", "curiosity"]
const DRIVE_LABELS := {"hunger": "Hunger", "energy": "Energy", "fatigue": "Fatigue", "curiosity": "Curiosity"}
const COMPARISON_VERBS := ["EAT", "APPROACH", "LOOK", "PUSH", "RETREAT", "WAIT"]
const ALPHA_MIN := -25.0
const ALPHA_MAX := 25.0
const ALPHA_STEP := 0.5
const DEFAULT_DIRECTION_ID := "satiety_action_query"

# Actor-targeted commands that may default mochling_id to the selected actor in
# main._send_command. World-level commands (pause/resume/step-world-level,
# spawn_object, move_hand, capture/restore_experiment_snapshot) are NOT here.
const ACTOR_COMMANDS := ["say", "touch", "touch_mochling", "release_touch", "step",
	"hand_feed", "set_body_state", "restore_body_baseline", "set_steering", "preview_control_lab"]

var _selected_actor_id: String = ""
var _actor_name: String = ""
var _is_paused: bool = false
var _bounds := Vector2(16.0, 12.0)
var _mochling_pos := Vector2(8.0, 6.0)
var _care_row: Dictionary = {}
var _player_touching: bool = false
var _control_lab: Dictionary = {}
var _has_snapshot: bool = false
var _snapshot_tick: int = -1
var _cached_avoid_rects: Array = []

var _tab: String = "care"
var _dragging_drive: String = "" # drive name while the user drags its slider
var _dragging_alpha: bool = false
var _steering_mode: String = "continuous"
var _steering_pending: bool = false
var _body_pending: bool = false
var _body_ref: Dictionary = {} # first-observed body for this actor (pre-edit reference)
var _last_sent_command: String = ""

var _lbl_header: Label
var _btn_close: Button
var _btn_pause_resume: Button
var _btn_step: Button
var _btn_snapshot: Button
var _btn_restore: Button
var _lbl_snapshot_tick: Label
var _tab_buttons: Dictionary = {}
var _scroll_box: ScrollContainer
var _tab_care: VBoxContainer
var _tab_body: VBoxContainer
var _tab_brain: VBoxContainer
var _lbl_care_status: Label
var _btn_hand_feed: Button
var _btn_drop_berry: Button
var _btn_drop_toy: Button
var _btn_move_hand: Button
var _btn_pet: Button
var _btn_guide_nest: Button
var _drive_sliders: Dictionary = {}
var _drive_value_labels: Dictionary = {}
var _drive_delta_labels: Dictionary = {}
var _btn_restore_body: Button
var _lbl_direction_info: Label
var _steering_controls: VBoxContainer
var _btn_enable_steering: CheckBox
var _mode_chips: Dictionary = {}
var _lbl_mode_status: Label
var _alpha_slider: HSlider
var _lbl_alpha_value: Label
var _btn_preview: Button
var _lbl_affect: Label
var _lbl_ack: Label
var _comparison_card: PanelContainer
var _lbl_comparison: Label


func _init() -> void:
	name = "ControlLabPanel"
	visible = false
	z_index = 2
	mouse_filter = Control.MOUSE_FILTER_STOP
	set_anchors_preset(Control.PRESET_TOP_LEFT)
	custom_minimum_size = Vector2.ZERO
	_build_ui()


func _ready() -> void:
	_apply_viewport_layout()
	var vp := get_viewport()
	if vp and not vp.size_changed.is_connected(_on_viewport_size_changed):
		vp.size_changed.connect(_on_viewport_size_changed)
	if not visibility_changed.is_connected(_on_visibility_changed):
		visibility_changed.connect(_on_visibility_changed)


func _on_viewport_size_changed() -> void:
	_apply_viewport_layout()


func _on_visibility_changed() -> void:
	if visible:
		call_deferred("_apply_viewport_layout")
	else:
		release_lab_focus()


func release_lab_focus() -> void:
	var vp := get_viewport()
	if vp == null:
		return
	var fo := vp.gui_get_focus_owner()
	if fo != null and (fo == self or is_ancestor_of(fo)):
		fo.release_focus()


func has_focus_within() -> bool:
	if not visible:
		return false
	var vp := get_viewport()
	if vp == null:
		return false
	var fo := vp.gui_get_focus_owner()
	return fo != null and (fo == self or is_ancestor_of(fo))


func set_avoid_rects(rects: Array) -> void:
	_cached_avoid_rects = rects.duplicate()
	_apply_viewport_layout()


# ---------------------------------------------------------------- UI build

func _build_ui() -> void:
	add_theme_stylebox_override("panel", InspectorStyle.make_panel_stylebox())

	var root_vbox := VBoxContainer.new()
	root_vbox.name = "RootVBox"
	root_vbox.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root_vbox.size_flags_vertical = Control.SIZE_EXPAND_FILL
	root_vbox.add_theme_constant_override("separation", 6)
	root_vbox.mouse_filter = Control.MOUSE_FILTER_PASS
	add_child(root_vbox)

	# Pinned header
	var header_box := VBoxContainer.new()
	header_box.name = "HeaderBox"
	header_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	header_box.add_theme_constant_override("separation", 3)
	header_box.mouse_filter = Control.MOUSE_FILTER_PASS
	root_vbox.add_child(header_box)

	var header_row := HBoxContainer.new()
	header_row.name = "HeaderRow"
	header_row.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	header_row.mouse_filter = Control.MOUSE_FILTER_PASS
	header_box.add_child(header_row)

	_lbl_header = _make_label("Control Lab — —", TEXT_MAIN, 14)
	_lbl_header.name = "HeaderLabel"
	_lbl_header.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_header.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	header_row.add_child(_lbl_header)

	_btn_close = Button.new()
	_btn_close.name = "BtnClose"
	_btn_close.text = "×"
	_btn_close.tooltip_text = "Close Control Lab (C)"
	_btn_close.focus_mode = Control.FOCUS_ALL
	_btn_close.mouse_filter = Control.MOUSE_FILTER_PASS
	_btn_close.custom_minimum_size = Vector2(24, 22)
	InspectorStyle.style_button(_btn_close, true, false)
	_btn_close.pressed.connect(_on_close_pressed)
	_wire_child_input(_btn_close)
	header_row.add_child(_btn_close)
	header_box.add_child(InspectorStyle.make_divider())

	# Always-reachable experiment bar + snapshot badge on its own compact line
	var exp_bar := HBoxContainer.new()
	exp_bar.name = "ExperimentBar"
	exp_bar.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	exp_bar.add_theme_constant_override("separation", 5)
	exp_bar.mouse_filter = Control.MOUSE_FILTER_PASS
	root_vbox.add_child(exp_bar)

	_btn_pause_resume = _make_compact_button("Pause", "Pause or resume the world simulation.")
	_btn_pause_resume.name = "BtnPauseResume"
	_btn_pause_resume.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_pause_resume.pressed.connect(_on_pause_resume_pressed)
	exp_bar.add_child(_btn_pause_resume)

	_btn_step = _make_compact_button("Step 1", "Advance exactly one tick while paused.")
	_btn_step.name = "BtnStep"
	_btn_step.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_step.disabled = true
	_btn_step.pressed.connect(_on_step_pressed)
	exp_bar.add_child(_btn_step)

	_btn_snapshot = _make_compact_button("Snapshot", "Capture an in-memory experiment snapshot of the whole world.")
	_btn_snapshot.name = "BtnSnapshot"
	_btn_snapshot.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_snapshot.pressed.connect(func() -> void: _emit_command({"command": "capture_experiment_snapshot"}))
	exp_bar.add_child(_btn_snapshot)

	_btn_restore = _make_compact_button("Restore", "Restore the most recently captured experiment snapshot.")
	_btn_restore.name = "BtnRestore"
	_btn_restore.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_restore.disabled = true
	_btn_restore.pressed.connect(func() -> void: _emit_command({"command": "restore_experiment_snapshot"}))
	exp_bar.add_child(_btn_restore)

	_lbl_snapshot_tick = _make_label("○ no snapshot", TEXT_DIM, 10)
	_lbl_snapshot_tick.name = "SnapshotTickLabel"
	_lbl_snapshot_tick.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_snapshot_tick.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	root_vbox.add_child(_lbl_snapshot_tick)

	# Tab selector
	var chips := HBoxContainer.new()
	chips.name = "TabChips"
	chips.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	chips.add_theme_constant_override("separation", 5)
	chips.mouse_filter = Control.MOUSE_FILTER_PASS
	root_vbox.add_child(chips)
	for tab_id in ["care", "body", "brain"]:
		var chip := Button.new()
		chip.name = "Tab" + tab_id.to_upper()
		chip.text = tab_id.to_upper()
		chip.toggle_mode = true
		chip.focus_mode = Control.FOCUS_ALL
		chip.mouse_filter = Control.MOUSE_FILTER_PASS
		chip.tooltip_text = {
			"care": "CARE — ordinary interaction through real world commands.",
			"body": "BODY — artificial physiology sandbox (no engrams written).",
			"brain": "BRAIN — activation steering experiment (counterfactual preview).",
		}[tab_id]
		_style_chip(chip, tab_id == _tab)
		chip.toggled.connect(func(pressed: bool) -> void: _on_tab_toggled(tab_id, pressed))
		_wire_child_input(chip)
		chips.add_child(chip)
		_tab_buttons[tab_id] = chip

	# Scrollable tab content
	_scroll_box = ScrollContainer.new()
	_scroll_box.name = "Scroll"
	_scroll_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_scroll_box.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_scroll_box.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_scroll_box.vertical_scroll_mode = ScrollContainer.SCROLL_MODE_AUTO
	_scroll_box.follow_focus = true
	_scroll_box.mouse_filter = Control.MOUSE_FILTER_PASS
	InspectorStyle.style_scrollbar(_scroll_box)
	_scroll_box.gui_input.connect(_on_scroll_gui_input)
	root_vbox.add_child(_scroll_box)

	var vbox := VBoxContainer.new()
	vbox.name = "VBox"
	vbox.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	vbox.add_theme_constant_override("separation", 6)
	vbox.mouse_filter = Control.MOUSE_FILTER_PASS
	_scroll_box.add_child(vbox)

	_tab_care = _build_care_tab()
	vbox.add_child(_tab_care)
	_tab_body = _build_body_tab()
	vbox.add_child(_tab_body)
	_tab_brain = _build_brain_tab()
	vbox.add_child(_tab_brain)
	_show_tab(_tab)

	# Pinned bottom: ACK banner + persistent live comparison card
	root_vbox.add_child(InspectorStyle.make_divider())
	var bottom_box := VBoxContainer.new()
	bottom_box.name = "BottomBox"
	bottom_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	bottom_box.add_theme_constant_override("separation", 4)
	bottom_box.mouse_filter = Control.MOUSE_FILTER_PASS
	root_vbox.add_child(bottom_box)

	_lbl_ack = _make_label("", TEXT_DIM, 11)
	_lbl_ack.name = "AckBanner"
	_lbl_ack.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_ack.visible = false
	bottom_box.add_child(_lbl_ack)

	_comparison_card = PanelContainer.new()
	_comparison_card.name = "ComparisonCard"
	_comparison_card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_comparison_card.mouse_filter = Control.MOUSE_FILTER_PASS
	_comparison_card.add_theme_stylebox_override("panel", InspectorStyle.make_card_stylebox(Color(ACCENT, 0.45)))
	bottom_box.add_child(_comparison_card)

	_lbl_comparison = _make_label("Baseline vs Steered: no preview yet — press Preview Now or Step 1.", TEXT_DIM, 10)
	_lbl_comparison.name = "ComparisonLabel"
	_lbl_comparison.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_lbl_comparison.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_comparison_card.add_child(_lbl_comparison)


func _build_care_tab() -> VBoxContainer:
	var tab := VBoxContainer.new()
	tab.name = "TabCARE"
	tab.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	tab.add_theme_constant_override("separation", 5)
	tab.mouse_filter = Control.MOUSE_FILTER_PASS

	var title := _make_label("Ordinary Interaction — real world mechanics only", TEXT_MAIN, 12)
	title.name = "CareTitle"
	title.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	tab.add_child(title)

	_lbl_care_status = _make_label("No care data yet.", TEXT_DIM, 11)
	_lbl_care_status.name = "CareStatusLabel"
	_lbl_care_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	tab.add_child(_lbl_care_status)

	_btn_hand_feed = _make_button("Hand-Feed", "Feed one real reachable food item to the selected Mochling.")
	_btn_hand_feed.name = "BtnHandFeed"
	_btn_hand_feed.disabled = true
	_btn_hand_feed.pressed.connect(_on_hand_feed_pressed)
	tab.add_child(_btn_hand_feed)

	_btn_drop_berry = _make_button("Drop Berry", "Spawn a real red berry beside the selected Mochling.")
	_btn_drop_berry.name = "BtnDropBerry"
	_btn_drop_berry.pressed.connect(func() -> void: _emit_command(_spawn_command("food", "circle", "red")))
	tab.add_child(_btn_drop_berry)

	_btn_drop_toy = _make_button("Drop Toy", "Spawn a real blue star toy beside the selected Mochling.")
	_btn_drop_toy.name = "BtnDropToy"
	_btn_drop_toy.pressed.connect(func() -> void: _emit_command(_spawn_command("toy", "star", "blue")))
	tab.add_child(_btn_drop_toy)

	_btn_move_hand = _make_button("Move Hand Here", "Move the caretaker hand to the selected Mochling's position.")
	_btn_move_hand.name = "BtnMoveHand"
	_btn_move_hand.pressed.connect(func() -> void: _emit_command({"command": "move_hand", "x": _mochling_pos.x, "y": _mochling_pos.y}))
	tab.add_child(_btn_move_hand)

	_btn_pet = _make_button("Pet", "Move the caretaker hand to the selected Mochling and pet it.")
	_btn_pet.name = "BtnPet"
	_btn_pet.toggle_mode = true
	_btn_pet.toggled.connect(_on_pet_toggled)
	tab.add_child(_btn_pet)

	_btn_guide_nest = _make_button("Guide to Nest", "Ask the selected Mochling to head to the nest.")
	_btn_guide_nest.name = "BtnGuideNest"
	_btn_guide_nest.pressed.connect(func() -> void: _emit_command({"command": "guide_to_nest", "mochling_id": _actor_id()}))
	tab.add_child(_btn_guide_nest)
	return tab


func _build_body_tab() -> VBoxContainer:
	var tab := VBoxContainer.new()
	tab.name = "TabBODY"
	tab.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	tab.add_theme_constant_override("separation", 5)
	tab.mouse_filter = Control.MOUSE_FILTER_PASS

	var tag := _make_label("Artificial physiology sandbox — updates live BodyState; writes NO engrams.", WARN, 11)
	tag.name = "BodyTagLabel"
	tag.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	tab.add_child(tag)

	for drive in DRIVES:
		var row := HBoxContainer.new()
		row.name = DRIVE_LABELS[drive] + "Row"
		row.add_theme_constant_override("separation", 6)
		row.mouse_filter = Control.MOUSE_FILTER_PASS
		tab.add_child(row)

		var name_lbl := _make_label(DRIVE_LABELS[drive], TEXT_MAIN, 11)
		name_lbl.name = DRIVE_LABELS[drive] + "NameLabel"
		name_lbl.custom_minimum_size = Vector2(64, 0)
		row.add_child(name_lbl)

		var slider := HSlider.new()
		slider.name = DRIVE_LABELS[drive] + "Slider"
		slider.min_value = 0.0
		slider.max_value = 1.0
		slider.step = 0.01
		slider.value = 0.0
		slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		slider.focus_mode = Control.FOCUS_ALL
		slider.tooltip_text = "Experiment override for %s (sent as set_body_state on release)." % drive
		slider.drag_started.connect(func() -> void: _on_drive_drag_started(drive))
		slider.value_changed.connect(func(v: float) -> void: _on_drive_value_changed(drive, v))
		slider.drag_ended.connect(func(changed: bool) -> void: _on_drive_drag_ended(drive, changed))
		_wire_child_input(slider)
		row.add_child(slider)
		_drive_sliders[drive] = slider

		var val_lbl := _make_label("0.00", TEXT_MAIN, 11)
		val_lbl.name = DRIVE_LABELS[drive] + "ValueLabel"
		val_lbl.custom_minimum_size = Vector2(38, 0)
		row.add_child(val_lbl)
		_drive_value_labels[drive] = val_lbl

		var delta_lbl := _make_label("—", TEXT_DIM, 10)
		delta_lbl.name = DRIVE_LABELS[drive] + "DeltaLabel"
		delta_lbl.custom_minimum_size = Vector2(48, 0)
		row.add_child(delta_lbl)
		_drive_delta_labels[drive] = delta_lbl

	var presets := HFlowContainer.new()
	presets.name = "PresetChips"
	presets.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	presets.add_theme_constant_override("h_separation", 5)
	presets.add_theme_constant_override("v_separation", 5)
	presets.mouse_filter = Control.MOUSE_FILTER_PASS
	tab.add_child(presets)
	_make_preset_chip(presets, "PresetHungry", "Hungry", {"hunger": 0.9})
	_make_preset_chip(presets, "PresetFed", "Fed", {"hunger": 0.05, "energy": 0.95})
	_make_preset_chip(presets, "PresetRested", "Rested", {"fatigue": 0.05, "energy": 0.9})
	_make_preset_chip(presets, "PresetCurious", "Curious", {"curiosity": 0.9})

	_btn_restore_body = _make_button("Restore Pre-Edit Body", "Restore the auto-captured pre-override body baseline.")
	_btn_restore_body.name = "BtnRestoreBody"
	_btn_restore_body.disabled = true
	_btn_restore_body.pressed.connect(func() -> void: _emit_command({"command": "restore_body_baseline", "mochling_id": _actor_id()}))
	tab.add_child(_btn_restore_body)
	return tab


func _build_brain_tab() -> VBoxContainer:
	var tab := VBoxContainer.new()
	tab.name = "TabBRAIN"
	tab.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	tab.add_theme_constant_override("separation", 5)
	tab.mouse_filter = Control.MOUSE_FILTER_PASS

	var dir_card := PanelContainer.new()
	dir_card.name = "DirectionCard"
	dir_card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	dir_card.mouse_filter = Control.MOUSE_FILTER_PASS
	dir_card.add_theme_stylebox_override("panel", InspectorStyle.make_card_stylebox(Color(ACCENT, 0.45)))
	tab.add_child(dir_card)
	_lbl_direction_info = _make_label("Steering direction: —", TEXT_DIM, 10)
	_lbl_direction_info.name = "DirectionInfoLabel"
	_lbl_direction_info.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	dir_card.add_child(_lbl_direction_info)

	_steering_controls = VBoxContainer.new()
	_steering_controls.name = "SteeringControls"
	_steering_controls.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_steering_controls.add_theme_constant_override("separation", 5)
	_steering_controls.mouse_filter = Control.MOUSE_FILTER_PASS
	tab.add_child(_steering_controls)

	_btn_enable_steering = CheckBox.new()
	_btn_enable_steering.name = "BtnEnableSteering"
	_btn_enable_steering.text = "Enable Steering"
	_btn_enable_steering.focus_mode = Control.FOCUS_ALL
	_btn_enable_steering.mouse_filter = Control.MOUSE_FILTER_PASS
	_btn_enable_steering.add_theme_color_override("font_color", TEXT_MAIN)
	_btn_enable_steering.add_theme_font_size_override("font_size", 12)
	_btn_enable_steering.toggled.connect(func(on: bool) -> void: _on_steering_toggled(on))
	_wire_child_input(_btn_enable_steering)
	_steering_controls.add_child(_btn_enable_steering)

	var mode_row := HBoxContainer.new()
	mode_row.name = "ModeRow"
	mode_row.add_theme_constant_override("separation", 5)
	mode_row.mouse_filter = Control.MOUSE_FILTER_PASS
	_steering_controls.add_child(mode_row)
	for mode_id in ["continuous", "one_shot"]:
		var chip := Button.new()
		chip.name = "ModeChipContinuous" if mode_id == "continuous" else "ModeChipOneShot"
		chip.text = "Continuous" if mode_id == "continuous" else "1-Decision (One-Shot)"
		chip.toggle_mode = true
		chip.focus_mode = Control.FOCUS_ALL
		chip.mouse_filter = Control.MOUSE_FILTER_PASS
		_style_chip(chip, mode_id == _steering_mode)
		chip.toggled.connect(func(pressed: bool) -> void: _on_mode_chip(mode_id, pressed))
		_wire_child_input(chip)
		mode_row.add_child(chip)
		_mode_chips[mode_id] = chip
	_lbl_mode_status = _make_label("", TEXT_DIM, 10)
	_lbl_mode_status.name = "ModeStatusLabel"
	_lbl_mode_status.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_lbl_mode_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	mode_row.add_child(_lbl_mode_status)

	var alpha_row := HBoxContainer.new()
	alpha_row.name = "AlphaRow"
	alpha_row.add_theme_constant_override("separation", 6)
	alpha_row.mouse_filter = Control.MOUSE_FILTER_PASS
	_steering_controls.add_child(alpha_row)
	_alpha_slider = HSlider.new()
	_alpha_slider.name = "AlphaSlider"
	_alpha_slider.min_value = ALPHA_MIN
	_alpha_slider.max_value = ALPHA_MAX
	_alpha_slider.step = ALPHA_STEP
	_alpha_slider.value = 0.0
	_alpha_slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_alpha_slider.focus_mode = Control.FOCUS_ALL
	_alpha_slider.tooltip_text = "Signed steering alpha (sent as set_steering on release)."
	_alpha_slider.drag_started.connect(func() -> void: _dragging_alpha = true)
	_alpha_slider.value_changed.connect(func(v: float) -> void: _lbl_alpha_value.text = "α = %+.1f" % v)
	_alpha_slider.drag_ended.connect(_on_alpha_drag_ended)
	_wire_child_input(_alpha_slider)
	alpha_row.add_child(_alpha_slider)
	_lbl_alpha_value = _make_label("α = +0.0", TEXT_MAIN, 11)
	_lbl_alpha_value.name = "AlphaValueLabel"
	_lbl_alpha_value.custom_minimum_size = Vector2(64, 0)
	alpha_row.add_child(_lbl_alpha_value)

	var markers := HBoxContainer.new()
	markers.name = "AlphaMarkers"
	markers.add_theme_constant_override("separation", 4)
	markers.mouse_filter = Control.MOUSE_FILTER_PASS
	_steering_controls.add_child(markers)
	var m_min := _make_label("-25", TEXT_DIM, 9)
	m_min.name = "AlphaMinLabel"
	var m_mid := _make_label("0.0 Baseline", TEXT_DIM, 9)
	m_mid.name = "AlphaBaselineLabel"
	m_mid.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	m_mid.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	var m_max := _make_label("+25", TEXT_DIM, 9)
	m_max.name = "AlphaMaxLabel"
	markers.add_child(m_min)
	markers.add_child(m_mid)
	markers.add_child(m_max)

	var quick_row := HBoxContainer.new()
	quick_row.name = "AlphaQuickRow"
	quick_row.add_theme_constant_override("separation", 5)
	quick_row.mouse_filter = Control.MOUSE_FILTER_PASS
	_steering_controls.add_child(quick_row)
	_make_quick_alpha(quick_row, "BtnAlphaM15", "-15", -15.0)
	_make_quick_alpha(quick_row, "BtnAlpha0", "0", 0.0)
	_make_quick_alpha(quick_row, "BtnAlphaP15", "+15", 15.0)
	var btn_reset := Button.new()
	btn_reset.name = "BtnResetAlpha"
	btn_reset.text = "Reset α = 0"
	btn_reset.tooltip_text = "Send set_steering with alpha 0.0 (pure baseline/sham pass)."
	btn_reset.focus_mode = Control.FOCUS_ALL
	btn_reset.mouse_filter = Control.MOUSE_FILTER_PASS
	InspectorStyle.style_button(btn_reset, true, false)
	btn_reset.pressed.connect(func() -> void: _set_alpha_and_send(0.0))
	_wire_child_input(btn_reset)
	quick_row.add_child(btn_reset)

	_btn_preview = _make_button("Preview Now", "Recompute the non-mutating baseline-vs-steered counterfactual preview.")
	_btn_preview.name = "BtnPreview"
	_btn_preview.pressed.connect(func() -> void: _emit_command({"command": "preview_control_lab", "mochling_id": _actor_id()}))
	_steering_controls.add_child(_btn_preview)

	# Strictly non-interactive affect notice card.
	var affect_card := PanelContainer.new()
	affect_card.name = "AffectCard"
	affect_card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	affect_card.mouse_filter = Control.MOUSE_FILTER_IGNORE
	affect_card.add_theme_stylebox_override("panel", InspectorStyle.make_card_stylebox(Color(TEXT_DIM, 0.5)))
	tab.add_child(affect_card)
	_lbl_affect = _make_label("", TEXT_DIM, 10)
	_lbl_affect.name = "AffectLabel"
	_lbl_affect.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	affect_card.add_child(_lbl_affect)
	return tab


func _make_label(p_text: String, color: Color, size: int) -> Label:
	var lbl := Label.new()
	lbl.text = p_text
	lbl.add_theme_color_override("font_color", color)
	lbl.add_theme_font_size_override("font_size", size)
	lbl.mouse_filter = Control.MOUSE_FILTER_PASS
	return lbl


func _make_button(p_text: String, tooltip: String = "", expand: bool = true) -> Button:
	var btn := Button.new()
	btn.text = p_text
	btn.tooltip_text = tooltip
	btn.focus_mode = Control.FOCUS_ALL
	btn.mouse_filter = Control.MOUSE_FILTER_PASS
	if expand:
		btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn.clip_text = true
	InspectorStyle.style_button(btn, false, false)
	_wire_child_input(btn)
	return btn


func _make_compact_button(p_text: String, tooltip: String = "") -> Button:
	var btn := Button.new()
	btn.text = p_text
	btn.tooltip_text = tooltip
	btn.focus_mode = Control.FOCUS_ALL
	btn.mouse_filter = Control.MOUSE_FILTER_PASS
	btn.clip_text = false
	InspectorStyle.style_button(btn, true, false)
	_wire_child_input(btn)
	return btn


func _make_preset_chip(parent: Control, chip_name: String, label_text: String, drives: Dictionary) -> void:
	var chip := Button.new()
	chip.name = chip_name
	chip.text = label_text
	chip.tooltip_text = "Send set_body_state for the selected Mochling."
	chip.focus_mode = Control.FOCUS_ALL
	chip.mouse_filter = Control.MOUSE_FILTER_PASS
	InspectorStyle.style_button(chip, true, false)
	chip.pressed.connect(func() -> void: _on_body_preset(drives))
	_wire_child_input(chip)
	parent.add_child(chip)


func _make_quick_alpha(parent: Control, chip_name: String, label_text: String, alpha: float) -> void:
	var chip := Button.new()
	chip.name = chip_name
	chip.text = label_text
	chip.tooltip_text = "Set alpha to %s and send set_steering." % label_text
	chip.focus_mode = Control.FOCUS_ALL
	chip.mouse_filter = Control.MOUSE_FILTER_PASS
	InspectorStyle.style_button(chip, true, false)
	chip.pressed.connect(func() -> void: _set_alpha_and_send(alpha))
	_wire_child_input(chip)
	parent.add_child(chip)


func _style_chip(btn: Button, selected: bool) -> void:
	InspectorStyle.style_button(btn, true, selected)


# ------------------------------------------------------------ input routing

func _wire_child_input(ctrl: Control) -> void:
	ctrl.gui_input.connect(_on_child_gui_input)


func _on_child_gui_input(event: InputEvent) -> void:
	_route_gui_event(event, true)


func _on_scroll_gui_input(event: InputEvent) -> void:
	_route_gui_event(event, false)


func _gui_input(event: InputEvent) -> void:
	_route_gui_event(event, false)


func _route_gui_event(event: InputEvent, allow_left_click: bool) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP or mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_handle_wheel_event(mb)
			return
		if not allow_left_click or mb.button_index != MOUSE_BUTTON_LEFT:
			_consume_event()
			return
	elif event is InputEventMouseMotion:
		_consume_event()
		return
	elif event is InputEventKey and event.pressed:
		_handle_focused_key_event(event as InputEventKey)


func _handle_wheel_event(mb: InputEventMouseButton) -> void:
	if mb.pressed and _scroll_box != null:
		var delta := SCROLL_WHEEL_STEP * maxf(1.0, mb.factor)
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP:
			_scroll_box.scroll_vertical = maxi(0, _scroll_box.scroll_vertical - int(round(delta)))
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			var vbar := _scroll_box.get_v_scroll_bar()
			var max_scroll := int(maxf(0.0, vbar.max_value - vbar.page)) if vbar else 0
			_scroll_box.scroll_vertical = mini(max_scroll, _scroll_box.scroll_vertical + int(round(delta)))
	_consume_event()


func _handle_focused_key_event(ke: InputEventKey) -> void:
	if not visible:
		return
	if ke.keycode == KEY_ESCAPE:
		release_lab_focus()
		_consume_event()
		return
	if ke.keycode in [KEY_UP, KEY_DOWN, KEY_PAGEUP, KEY_PAGEDOWN, KEY_HOME, KEY_END]:
		if _scroll_box != null:
			var vbar := _scroll_box.get_v_scroll_bar()
			var max_scroll := int(maxf(0.0, vbar.max_value - vbar.page)) if vbar else 0
			if ke.keycode == KEY_UP:
				_scroll_box.scroll_vertical = maxi(0, _scroll_box.scroll_vertical - int(SCROLL_WHEEL_STEP))
			elif ke.keycode == KEY_DOWN:
				_scroll_box.scroll_vertical = mini(max_scroll, _scroll_box.scroll_vertical + int(SCROLL_WHEEL_STEP))
			elif ke.keycode == KEY_PAGEUP:
				_scroll_box.scroll_vertical = maxi(0, _scroll_box.scroll_vertical - int(maxf(SCROLL_WHEEL_STEP, (vbar.page * 0.8) if vbar else 120.0)))
			elif ke.keycode == KEY_PAGEDOWN:
				_scroll_box.scroll_vertical = mini(max_scroll, _scroll_box.scroll_vertical + int(maxf(SCROLL_WHEEL_STEP, (vbar.page * 0.8) if vbar else 120.0)))
			elif ke.keycode == KEY_HOME:
				_scroll_box.scroll_vertical = 0
			elif ke.keycode == KEY_END:
				_scroll_box.scroll_vertical = max_scroll
		_consume_event()
		return
	if ke.keycode in [KEY_LEFT, KEY_RIGHT]:
		_step_tab_focus(1 if ke.keycode == KEY_RIGHT else -1)
		_consume_event()
		return
	if ke.keycode == KEY_SPACE or ke.keycode == KEY_ENTER or ke.keycode == KEY_KP_ENTER:
		var vp := get_viewport()
		var fo := vp.gui_get_focus_owner() if vp else null
		if fo is BaseButton:
			var btn := fo as BaseButton
			if not btn.disabled and not ke.echo:
				if btn.toggle_mode:
					btn.button_pressed = not btn.button_pressed
				else:
					btn.pressed.emit()
		_consume_event()


func _step_tab_focus(dir: int) -> void:
	var chips := get_node_or_null("RootVBox/TabChips") as HBoxContainer
	if chips == null:
		return
	var vp := get_viewport()
	var fo := vp.gui_get_focus_owner() if vp else null
	if fo == null or not chips.is_ancestor_of(fo):
		return
	var children := chips.get_children()
	var idx := children.find(fo)
	if idx == -1 or children.is_empty():
		return
	var next_ctrl := children[wrapi(idx + dir, 0, children.size())] as Control
	if next_ctrl:
		next_ctrl.grab_focus()


func _consume_event() -> void:
	accept_event()
	var vp := get_viewport()
	if vp:
		vp.set_input_as_handled()


func _on_close_pressed() -> void:
	if close_requested.get_connections().size() > 0:
		close_requested.emit()
	else:
		visible = false


# ---------------------------------------------------------------- commands

func _actor_id() -> String:
	return _selected_actor_id if not _selected_actor_id.is_empty() else "mochi-1"


func _emit_command(cmd: Dictionary) -> void:
	_last_sent_command = str(cmd.get("command", ""))
	_set_ack_banner("Sent %s — waiting for backend ACK..." % _last_sent_command, false)
	command_requested.emit(cmd)


func _on_pause_resume_pressed() -> void:
	# World-level: no mochling_id injected.
	_emit_command({"command": "resume" if _is_paused else "pause"})


func _on_step_pressed() -> void:
	_emit_command({"command": "step", "mochling_id": _actor_id()})


func _spawn_command(kind: String, shape: String, color: String) -> Dictionary:
	var x: float = clampf(_mochling_pos.x + 0.45, 0.5, maxf(0.5, _bounds.x - 0.5))
	var y: float = clampf(_mochling_pos.y, 0.5, maxf(0.5, _bounds.y - 0.5))
	return {"command": "spawn_object", "kind": kind, "shape": shape, "color": color, "x": snapped(x, 0.05), "y": snapped(y, 0.05)}


func _on_hand_feed_pressed() -> void:
	if not bool(_care_row.get("can_feed", false)):
		return
	var entity_id := str(_care_row.get("entity_id", ""))
	if entity_id.is_empty():
		return
	_emit_command({"command": "hand_feed", "mochling_id": _actor_id(), "entity_id": entity_id})


func _on_pet_toggled(pressed: bool) -> void:
	_btn_pet.text = "Stop Petting" if pressed else "Pet"
	if pressed:
		_emit_command({"command": "move_hand", "x": _mochling_pos.x, "y": _mochling_pos.y})
	_emit_command({"command": "touch_mochling", "is_touching": pressed, "mochling_id": _actor_id()})


func _on_body_preset(drives: Dictionary) -> void:
	var cmd: Dictionary = {"command": "set_body_state", "mochling_id": _actor_id()}
	for k in drives.keys():
		cmd[k] = drives[k]
	_body_pending = true
	_emit_command(cmd)


func _on_drive_drag_started(drive: String) -> void:
	_dragging_drive = drive


func _on_drive_value_changed(drive: String, value: float) -> void:
	var lbl: Label = _drive_value_labels.get(drive)
	if lbl:
		lbl.text = "%.2f" % value


func _on_drive_drag_ended(drive: String, value_changed: bool) -> void:
	_dragging_drive = ""
	if not value_changed:
		return
	var slider: HSlider = _drive_sliders.get(drive)
	if slider == null:
		return
	var snapped_value: float = snapped(slider.value, 0.01)
	_body_pending = true
	_emit_command({"command": "set_body_state", "mochling_id": _actor_id(), drive: snapped_value})


func _on_steering_toggled(on: bool) -> void:
	_send_steering()


func _on_mode_chip(mode_id: String, pressed: bool) -> void:
	if not pressed:
		# Re-assert the active mode chip (modes are exclusive).
		_style_chip(_mode_chips[_steering_mode], true)
		_style_chip(_mode_chips[mode_id], mode_id == _steering_mode)
		return
	_steering_mode = mode_id
	for other in _mode_chips.keys():
		_style_chip(_mode_chips[other], other == mode_id)
	_send_steering()


func _on_alpha_drag_ended(value_changed: bool) -> void:
	_dragging_alpha = false
	if value_changed:
		_send_steering()


func _set_alpha_and_send(alpha: float) -> void:
	_alpha_slider.value = alpha # updates the live label via value_changed
	_send_steering()


func _send_steering() -> void:
	var steering: Dictionary = _control_lab.get("steering", {}) if _control_lab.get("steering", null) is Dictionary else {}
	var direction_id := str(steering.get("direction_id", DEFAULT_DIRECTION_ID))
	if direction_id == "":
		direction_id = DEFAULT_DIRECTION_ID
	var cmd: Dictionary = {
		"command": "set_steering",
		"mochling_id": _actor_id(),
		"direction_id": direction_id,
		"enabled": _btn_enable_steering.button_pressed,
		"alpha": snapped(_alpha_slider.value, ALPHA_STEP),
		"mode": _steering_mode,
		"preview": true,
	}
	_steering_pending = true
	_emit_command(cmd)


# ------------------------------------------------------------------- tabs

func _on_tab_toggled(tab_id: String, pressed: bool) -> void:
	if not pressed:
		_style_chip(_tab_buttons[_tab], true)
		return
	_show_tab(tab_id)


func _show_tab(tab_id: String) -> void:
	_tab = tab_id
	_tab_care.visible = tab_id == "care"
	_tab_body.visible = tab_id == "body"
	_tab_brain.visible = tab_id == "brain"
	for t in _tab_buttons.keys():
		_style_chip(_tab_buttons[t], t == tab_id)


func get_current_tab() -> String:
	return _tab


# ------------------------------------------------------------ state sync

func update_from_state(state: Dictionary, selected_actor_id: String) -> void:
	var actor_changed := selected_actor_id != _selected_actor_id
	_selected_actor_id = selected_actor_id
	if actor_changed:
		_dragging_drive = ""
		_dragging_alpha = false
		_steering_pending = false
		_body_pending = false
		_body_ref = {}
		_care_row = {}
		_set_ack_banner("", false)

	var actor_raw = state.get("inspected_actor", null)
	_actor_name = ""
	if actor_raw is Dictionary and not (actor_raw as Dictionary).is_empty():
		_actor_name = str((actor_raw as Dictionary).get("name", ""))
	var header_actor := _actor_name if not _actor_name.is_empty() else _actor_id()
	_lbl_header.text = "Control Lab — %s" % header_actor

	_is_paused = bool(state.get("is_paused", false))
	_btn_pause_resume.text = "Resume" if _is_paused else "Pause"
	_btn_step.disabled = not _is_paused

	var bounds_raw = state.get("bounds", null)
	if bounds_raw is Dictionary:
		_bounds = Vector2(float((bounds_raw as Dictionary).get("width", 16.0)), float((bounds_raw as Dictionary).get("height", 12.0)))

	var moch: Dictionary = state.get("mochling", {}) if state.get("mochling", null) is Dictionary else {}
	var pos_raw = moch.get("position", null)
	if pos_raw is Dictionary:
		_mochling_pos = Vector2(float((pos_raw as Dictionary).get("x", 8.0)), float((pos_raw as Dictionary).get("y", 6.0)))

	var player_raw = state.get("player", null)
	if player_raw is Dictionary:
		_player_touching = bool((player_raw as Dictionary).get("is_touching", false))
	_btn_pet.set_pressed_no_signal(_player_touching)
	_btn_pet.text = "Stop Petting" if _player_touching else "Pet"

	_sync_care(state)

	var cl_raw = state.get("control_lab", null)
	_control_lab = cl_raw.duplicate(true) if cl_raw is Dictionary else {}
	_sync_control_lab(_control_lab)

	var snap_raw = state.get("experiment_snapshot", null)
	_has_snapshot = false
	_snapshot_tick = -1
	if snap_raw is Dictionary and bool((snap_raw as Dictionary).get("has_snapshot", false)):
		_has_snapshot = true
		_snapshot_tick = int((snap_raw as Dictionary).get("captured_tick", -1))
	if _has_snapshot:
		_lbl_snapshot_tick.text = "● snapshot t=%d" % _snapshot_tick
		_lbl_snapshot_tick.add_theme_color_override("font_color", ACCENT)
	else:
		_lbl_snapshot_tick.text = "○ no snapshot"
		_lbl_snapshot_tick.add_theme_color_override("font_color", TEXT_DIM)
	_btn_restore.disabled = not _has_snapshot


func _sync_care(state: Dictionary) -> void:
	_care_row = {}
	var care_raw = state.get("care", null)
	var actors: Array = []
	if care_raw is Dictionary:
		var raw_actors = (care_raw as Dictionary).get("actors", [])
		if raw_actors is Array:
			actors = raw_actors
	# Defensive: some frames may carry a per-actor `feeding` row directly.
	var feeding_raw = (care_raw as Dictionary).get("feeding", null) if care_raw is Dictionary else null
	if feeding_raw is Dictionary and _care_row.is_empty():
		_care_row = feeding_raw
	for act in actors:
		if act is Dictionary and str(act.get("mochling_id", "")) == _actor_id():
			_care_row = act
			break
	if _care_row.is_empty() and not actors.is_empty() and actors[0] is Dictionary and _selected_actor_id.is_empty():
		_care_row = actors[0]

	_lbl_care_status.text = _care_status_text(_care_row)
	var can_feed := bool(_care_row.get("can_feed", false))
	_btn_hand_feed.disabled = not can_feed
	if not can_feed and not str(_care_row.get("reason", "")).is_empty():
		_btn_hand_feed.tooltip_text = str(_care_row.get("reason", ""))
	else:
		_btn_hand_feed.tooltip_text = "Feed one real reachable food item to the selected Mochling."


func _care_status_text(row: Dictionary) -> String:
	if row.is_empty():
		return "No care data for this Mochling."
	var parts: Array[String] = []
	var warning := str(row.get("warning", "")).strip_edges()
	var reason := str(row.get("reason", "")).strip_edges()
	if warning != "":
		parts.append(warning)
	elif reason != "":
		parts.append(reason)
	var rest = row.get("rest", null)
	if rest is Dictionary and bool((rest as Dictionary).get("active", false)):
		parts.append("Resting (t=%d)" % int((rest as Dictionary).get("ticks", 0)))
	var ex = row.get("exhaustion", null)
	if ex is Dictionary and bool((ex as Dictionary).get("active", false)):
		parts.append("Exhausted (t=%d)" % int((ex as Dictionary).get("ticks", 0)))
	if parts.is_empty():
		parts.append("Ready")
	return " | ".join(parts)


func _sync_control_lab(cl: Dictionary) -> void:
	var steering: Dictionary = cl.get("steering", {}) if cl.get("steering", null) is Dictionary else {}
	var available := bool(steering.get("available", false))

	# Direction info card: exact backend label/locus/expected effects only.
	var label := str(steering.get("label", ""))
	var locus := str(steering.get("locus", ""))
	var effects := str(steering.get("expected_effects", ""))
	var lines: Array[String] = []
	if label != "":
		lines.append(label)
	if locus != "":
		lines.append("Locus: %s" % locus)
	if effects != "":
		lines.append(effects)
	if not available:
		lines.append("Unavailable: %s" % str(steering.get("reason", "unknown reason")))
	_lbl_direction_info.text = "\n".join(lines) if not lines.is_empty() else "Steering direction: —"
	_lbl_direction_info.add_theme_color_override("font_color", TEXT_MAIN if available else WARN)
	_steering_controls.visible = available

	# Sync controls from the observed state unless the user is mid-edit or a
	# request is awaiting its ACK.
	if not _steering_pending:
		_btn_enable_steering.set_pressed_no_signal(bool(steering.get("enabled", false)))
		var obs_mode := str(steering.get("mode", "continuous"))
		if obs_mode == "one_shot" or obs_mode == "continuous":
			_steering_mode = obs_mode
		for m in _mode_chips.keys():
			_style_chip(_mode_chips[m], m == _steering_mode)
	if not _dragging_alpha:
		_alpha_slider.set_value(float(steering.get("alpha", 0.0)))
	_lbl_alpha_value.text = "α = %+.1f" % float(steering.get("alpha", 0.0))

	var mode_status := ""
	if bool(steering.get("one_shot_armed", false)):
		mode_status = "Armed (next step)"
	elif steering.get("one_shot_consumed_tick", null) != null:
		mode_status = "Consumed @ tick %d" % int(steering.get("one_shot_consumed_tick"))
	_lbl_mode_status.text = mode_status

	# BODY tab
	var body: Dictionary = cl.get("body", {}) if cl.get("body", null) is Dictionary else {}
	if body.is_empty() and _control_lab.get("body", null) is Dictionary:
		body = _control_lab.get("body", {})
	if _body_ref.is_empty() and not body.is_empty():
		_body_ref = body.duplicate(true)
	var baseline = cl.get("body_baseline", null)
	var has_baseline := bool(cl.get("has_body_baseline", false)) and baseline is Dictionary
	var ref: Dictionary = baseline if has_baseline else _body_ref
	for drive in DRIVES:
		var slider: HSlider = _drive_sliders[drive]
		var cur := float(body.get(drive, slider.value))
		if _dragging_drive != drive:
			slider.set_value(cur)
		var val_lbl: Label = _drive_value_labels[drive]
		val_lbl.text = "%.2f" % cur
		var delta_lbl: Label = _drive_delta_labels[drive]
		if not ref.is_empty() and ref.has(drive):
			var d := cur - float(ref.get(drive, cur))
			delta_lbl.text = "Δ %+.2f" % d
			delta_lbl.add_theme_color_override("font_color", ACTIVE if absf(d) > 0.0001 else TEXT_DIM)
		else:
			delta_lbl.text = "—"
	_btn_restore_body.disabled = not has_baseline

	# Affect notice (read-only, honest)
	var affect: Dictionary = cl.get("affect_status", {}) if cl.get("affect_status", null) is Dictionary else {}
	var a_lines: Array[String] = []
	var a_label := str(affect.get("label", ""))
	var a_note := str(affect.get("note", ""))
	if a_label != "":
		a_lines.append(a_label)
	if a_note != "":
		a_lines.append(a_note)
	_lbl_affect.text = "\n".join(a_lines)

	_render_comparison(cl)


func _preview_supersedes_diff(preview: Variant, diff: Variant, interv: Variant) -> bool:
	if not (preview is Dictionary):
		return false
	if not (diff is Dictionary):
		return true
	var p := preview as Dictionary
	var d := diff as Dictionary
	var p_tick := int(p.get("tick", -1))
	var d_tick := int(d.get("decision_tick", -1))
	if p_tick > d_tick:
		return true
	if p_tick < d_tick:
		return false
	# Same tick while paused: preview supersedes if steering config or body changed since last decision.
	if bool(p.get("is_active", false)) != bool(d.get("steering_was_active", false)):
		return true
	if absf(float(p.get("alpha", 0.0)) - float(d.get("steering_alpha", 0.0))) > 1e-4:
		return true
	if interv is Dictionary and int((interv as Dictionary).get("tick", -1)) >= d_tick:
		return true
	return false


func _render_comparison(cl: Dictionary) -> void:
	var preview = cl.get("last_preview", null)
	var diff = cl.get("last_execution_diff", null)
	var interv = cl.get("last_body_intervention", null)
	if not (preview is Dictionary) and not (diff is Dictionary):
		_lbl_comparison.text = "Baseline vs Steered: no preview yet — press Preview Now or Step 1."
		_lbl_comparison.add_theme_color_override("font_color", TEXT_DIM)
		_comparison_card.add_theme_stylebox_override("panel", InspectorStyle.make_card_stylebox(Color(ACCENT, 0.45)))
		return

	var base_probs: Dictionary = {}
	var steered_probs: Dictionary = {}
	var deltas: Dictionary = {}
	var base_action: Dictionary = {}
	var steered_action: Dictionary = {}
	var badge := "Sham/Baseline"
	var executed_text := ""
	var tick_note := ""
	var body_deltas: Dictionary = {}

	if _preview_supersedes_diff(preview, diff, interv):
		var p := preview as Dictionary
		var pb: Dictionary = p.get("baseline", {}) if p.get("baseline", null) is Dictionary else {}
		var ps: Dictionary = p.get("steered", {}) if p.get("steered", null) is Dictionary else {}
		base_probs = pb.get("post_mask_verb_probs", {}) if pb.get("post_mask_verb_probs", null) is Dictionary else {}
		steered_probs = ps.get("post_mask_verb_probs", {}) if ps.get("post_mask_verb_probs", null) is Dictionary else {}
		deltas = p.get("prob_deltas", {}) if p.get("prob_deltas", null) is Dictionary else {}
		base_action = pb.get("proposed_action", {}) if pb.get("proposed_action", null) is Dictionary else {}
		steered_action = ps.get("proposed_action", {}) if ps.get("proposed_action", null) is Dictionary else {}
		tick_note = "preview t=%d" % int(p.get("tick", 0))
		if bool(p.get("is_sham", false)):
			badge = "Sham/Baseline"
		else:
			badge = "Changed" if bool(p.get("action_changed", false)) else "Unchanged"
		if diff is Dictionary:
			var d_prev := diff as Dictionary
			var ex_act: Dictionary = d_prev.get("executed_action", {}) if d_prev.get("executed_action", null) is Dictionary else {}
			var ex_verb := str(ex_act.get("verb", ""))
			if ex_verb != "":
				executed_text = "Last exec t=%d: %s (%s)" % [
					int(d_prev.get("decision_tick", 0)),
					ex_verb.to_upper(),
					str(d_prev.get("action_status", "—")),
				]
	else:
		var d := diff as Dictionary
		base_probs = d.get("baseline_probs", {}) if d.get("baseline_probs", null) is Dictionary else {}
		steered_probs = d.get("steered_probs", {}) if d.get("steered_probs", null) is Dictionary else {}
		deltas = d.get("prob_deltas", {}) if d.get("prob_deltas", null) is Dictionary else {}
		base_action = d.get("baseline_proposed_action", {}) if d.get("baseline_proposed_action", null) is Dictionary else {}
		var prop: Dictionary = d.get("proposed_action", {}) if d.get("proposed_action", null) is Dictionary else {}
		steered_action = prop
		var exec_act: Dictionary = d.get("executed_action", {}) if d.get("executed_action", null) is Dictionary else {}
		var exec_verb := str(exec_act.get("verb", ""))
		var exec_target := str(exec_act.get("target_id", "")) if exec_act.get("target_id", null) != null else ""
		var status := str(d.get("action_status", ""))
		executed_text = "Executed: %s%s (%s)" % [exec_verb.to_upper(), (" -> " + exec_target) if exec_target != "" else "", status if status != "" else "—"]
		tick_note = "decision t=%d" % int(d.get("decision_tick", 0))
		if bool(d.get("steering_was_active", false)):
			badge = "Changed" if bool(d.get("action_changed_vs_baseline", false)) else "Unchanged"
		else:
			badge = "Sham/Baseline"
		body_deltas = d.get("body_deltas", {}) if d.get("body_deltas", null) is Dictionary else {}

	var lines: Array[String] = []
	lines.append("Baseline vs Steered (post-mask) · %s · %s" % [tick_note, badge])
	for i in range(0, COMPARISON_VERBS.size(), 2):
		var pair_cells: Array[String] = []
		for j in range(2):
			if i + j < COMPARISON_VERBS.size():
				var verb: String = COMPARISON_VERBS[i + j]
				var key := verb.to_lower()
				var b := float(base_probs.get(key, 0.0))
				var s := float(steered_probs.get(key, 0.0))
				var dl := float(deltas.get(key, s - b))
				pair_cells.append("%s %2.0f%%→%2.0f%% (Δ %+.1f)" % [verb.substr(0, 4), b * 100.0, s * 100.0, dl * 100.0])
		lines.append("  |  ".join(pair_cells))
	var ba_verb := str(base_action.get("verb", ""))
	var ba_target := str(base_action.get("target_id", "")) if base_action.get("target_id", null) != null else ""
	var sa_verb := str(steered_action.get("verb", ""))
	var sa_target := str(steered_action.get("target_id", "")) if steered_action.get("target_id", null) != null else ""
	lines.append("Proposed: %s%s vs %s%s" % [
		ba_verb.to_upper(), ("->" + ba_target) if ba_target != "" else "",
		sa_verb.to_upper(), ("->" + sa_target) if sa_target != "" else "",
	])
	if executed_text != "":
		lines.append(executed_text)
	if not body_deltas.is_empty():
		lines.append("ΔE %+.3f  ΔH %+.3f  ΔF %+.3f  ΔC %+.3f" % [
			float(body_deltas.get("delta_energy", 0.0)),
			float(body_deltas.get("delta_hunger", 0.0)),
			float(body_deltas.get("delta_fatigue", 0.0)),
			float(body_deltas.get("delta_curiosity", 0.0)),
		])
	elif interv is Dictionary:
		var ideltas = (interv as Dictionary).get("deltas", {}) if (interv as Dictionary).get("deltas", null) is Dictionary else {}
		lines.append("Body ΔE %+.2f  ΔH %+.2f  ΔF %+.2f  ΔC %+.2f" % [
			float(ideltas.get("delta_energy", 0.0)),
			float(ideltas.get("delta_hunger", 0.0)),
			float(ideltas.get("delta_fatigue", 0.0)),
			float(ideltas.get("delta_curiosity", 0.0)),
		])
	_lbl_comparison.text = "\n".join(lines)
	_lbl_comparison.add_theme_color_override("font_color", TEXT_MAIN)
	var border := ACCENT
	if badge == "Changed":
		border = ACTIVE
	elif badge == "Sham/Baseline":
		border = Color(TEXT_DIM, 0.5)
	_comparison_card.add_theme_stylebox_override("panel", InspectorStyle.make_card_stylebox(border))


# ------------------------------------------------------------------- ACK

func on_player_ack(ack: Dictionary) -> void:
	var cmd := str(ack.get("command", ""))
	var status := str(ack.get("status", ""))
	if cmd == "set_steering" or cmd == "preview_control_lab":
		_steering_pending = false
	if cmd == "set_body_state" or cmd == "restore_body_baseline":
		_body_pending = false
	if status == "error":
		_set_ack_banner("Error (%s): %s" % [cmd, str(ack.get("message", "rejected"))], true)
	elif status == "stale":
		_set_ack_banner("Stale %s — ignored by backend." % cmd, false)
	elif status == "ok":
		_set_ack_banner("OK: %s confirmed by backend." % cmd, false)


func _set_ack_banner(msg: String, is_error: bool) -> void:
	_lbl_ack.text = msg
	_lbl_ack.visible = msg != ""
	_lbl_ack.add_theme_color_override("font_color", WARN if is_error else TEXT_DIM)


func get_ack_banner_text() -> String:
	return _lbl_ack.text if _lbl_ack else ""


func get_comparison_text() -> String:
	return _lbl_comparison.text if _lbl_comparison else ""


func get_care_status_text() -> String:
	return _lbl_care_status.text if _lbl_care_status else ""


func get_header_text() -> String:
	return _lbl_header.text if _lbl_header else ""


func is_steering_pending() -> bool:
	return _steering_pending


func is_body_pending() -> bool:
	return _body_pending


# ----------------------------------------------------------------- layout

# Responsive placement + viewport clamping. Can be called with explicit
# `viewport_size` and `avoid_rects` in headless tests or via resize/visibility.
func _apply_viewport_layout(viewport_size: Vector2 = Vector2.ZERO, avoid_rects: Variant = null) -> void:
	if avoid_rects is Array:
		_cached_avoid_rects = (avoid_rects as Array).duplicate()
	var vp: Vector2 = viewport_size if viewport_size != Vector2.ZERO else get_viewport_rect().size
	if vp.x <= 0.0 or vp.y <= 0.0:
		return

	var safe_left := VIEWPORT_MARGIN
	var safe_right := maxf(safe_left + 40.0, vp.x - VIEWPORT_MARGIN)
	var max_w := maxf(60.0, safe_right - safe_left)
	var min_w := minf(PANEL_MIN_WIDTH, max_w)
	var target_w := minf(PANEL_MAX_WIDTH, vp.x * 0.46) if vp.x < 780.0 else PANEL_MAX_WIDTH
	var width := clampf(target_w, min_w, max_w)

	var safe_top := minf(TOP_BAR_CLEARANCE, maxf(VIEWPORT_MARGIN, vp.y - PANEL_MIN_HEIGHT - VIEWPORT_MARGIN))
	var safe_bottom := maxf(safe_top + 40.0, vp.y - VIEWPORT_MARGIN)
	var ideal_h := clampf(vp.y - safe_top - VIEWPORT_MARGIN, PANEL_MIN_HEIGHT, vp.y - VIEWPORT_MARGIN)

	# Candidate columns: right dock first, then left dock, then beside obstacles.
	var cand_cols: Array[Vector2] = []
	var x_right := clampf(vp.x - DOCK_RIGHT_MARGIN - width, safe_left, maxf(safe_left, safe_right - width))
	cand_cols.append(Vector2(x_right, width))
	for raw_r in _cached_avoid_rects:
		if raw_r is Rect2:
			var r := raw_r as Rect2
			if r.position.x <= vp.x and r.end.x >= x_right - OBSTACLE_GAP:
				var x_left_of := r.position.x - OBSTACLE_GAP - width
				if x_left_of >= safe_left - 0.5:
					_append_col_if_new(cand_cols, clampf(x_left_of, safe_left, maxf(safe_left, safe_right - width)), width)
	var x_left_dock := clampf(VIEWPORT_MARGIN + 8.0, safe_left, maxf(safe_left, safe_right - width))
	_append_col_if_new(cand_cols, x_left_dock, width)

	var best_rect := Rect2(x_right, safe_top, width, minf(ideal_h, safe_bottom - safe_top))
	var best_score := -1.0e18
	for col_idx in range(cand_cols.size()):
		var cx: float = cand_cols[col_idx].x
		var cw: float = cand_cols[col_idx].y
		var x_pref_bonus := 40.0 if col_idx == 0 else 5.0
		for band in _free_y_bands(cx, cw, safe_top, safe_bottom):
			var band_top := float(band.x)
			var band_bottom := float(band.y)
			var band_h := band_bottom - band_top
			if band_h < 60.0:
				continue
			var h := minf(ideal_h, band_h)
			var candidate := Rect2(cx, band_top, cw, h)
			var score := minf(h, 600.0) * 2.0 + x_pref_bonus
			if score > best_score:
				best_score = score
				best_rect = candidate

	# Final unconditional clamp inside viewport (below the TopBar when possible).
	best_rect.size.x = minf(best_rect.size.x, maxf(60.0, vp.x - 2.0 * VIEWPORT_MARGIN))
	best_rect.size.y = minf(best_rect.size.y, maxf(60.0, vp.y - VIEWPORT_MARGIN - minf(safe_top, VIEWPORT_MARGIN)))
	best_rect.position.x = clampf(best_rect.position.x, safe_left, maxf(safe_left, safe_right - best_rect.size.x))
	var max_y := maxf(VIEWPORT_MARGIN, vp.y - VIEWPORT_MARGIN - best_rect.size.y)
	var min_y := safe_top if safe_top + best_rect.size.y <= vp.y - VIEWPORT_MARGIN else VIEWPORT_MARGIN
	best_rect.position.y = clampf(best_rect.position.y, minf(min_y, max_y), max_y)

	offset_left = best_rect.position.x
	offset_top = best_rect.position.y
	offset_right = best_rect.position.x + best_rect.size.x
	offset_bottom = best_rect.position.y + best_rect.size.y
	position = best_rect.position
	size = best_rect.size


func _append_col_if_new(arr: Array[Vector2], cx: float, cw: float) -> void:
	for item in arr:
		if absf(item.x - cx) < 2.0 and absf(item.y - cw) < 2.0:
			return
	arr.append(Vector2(cx, cw))


func _free_y_bands(x: float, width: float, safe_top: float, safe_bottom: float) -> Array[Vector2]:
	var blocked: Array[Vector2] = []
	for raw_r in _cached_avoid_rects:
		if not (raw_r is Rect2):
			continue
		var r := raw_r as Rect2
		if not r.has_area():
			continue
		if x < r.end.x + OBSTACLE_GAP * 0.5 and x + width > r.position.x - OBSTACLE_GAP * 0.5:
			var b_top := maxf(safe_top, r.position.y - OBSTACLE_GAP)
			var b_bot := minf(safe_bottom, r.end.y + OBSTACLE_GAP)
			if b_bot > b_top:
				blocked.append(Vector2(b_top, b_bot))
	if blocked.is_empty():
		return [Vector2(safe_top, safe_bottom)]
	blocked.sort_custom(func(a: Vector2, b: Vector2) -> bool: return a.x < b.x)
	var free: Array[Vector2] = []
	var cursor := safe_top
	for seg in blocked:
		if seg.x > cursor + 1.0:
			free.append(Vector2(cursor, seg.x))
		cursor = maxf(cursor, seg.y)
	if safe_bottom > cursor + 1.0:
		free.append(Vector2(cursor, safe_bottom))
	return free
