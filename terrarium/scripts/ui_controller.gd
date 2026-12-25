extends Control

signal command_requested(cmd: Dictionary)
signal toggle_debug_requested()
signal toggle_memory_requested()
signal toggle_learning_requested()
signal toggle_notebook_requested()
signal toggle_control_lab_requested()
signal toggle_build_requested()
signal toggle_mute_requested()
signal save_slots_requested(mode: String)

const InspectorStyle = preload("res://scripts/inspector_panel_style.gd")

# Unified dark slate-moss / pressed-paper chrome palette.
const CHROME_BG := Color("#222823")
const CHROME_BORDER := Color("#4A5648")
const CHROME_BORDER_WOOD := Color("#5C4033")
const CHROME_TEXT := Color("#E8E2D2")
const CHROME_TEXT_DIM := Color("#A8B0A4")
const CHROME_ACCENT := Color("#2A9D8F")

# Four crisp, non-overlapping quick prompts. Kept to four so the chip row
# never wraps or hides behind the TalkFactBanner on narrow windows.
const TALK_CHIPS := [
	"Are you hungry?",
	"What do you see?",
	"Want to play?",
	"Did that work?",
]

const SPEECH_TIMEOUT_SEC: float = 10.0
# WS-5 Field Notes toast: a subtle non-blocking note when a new observational
# milestone is observed. It fades itself out and never captures input.
const _BotanicalTheme = preload("res://scripts/ui/botanical_theme.gd")
const MILESTONE_TOAST_SEC: float = 3.5
const MILESTONE_TOAST_FADE_SEC: float = 0.7

var is_paused: bool = false
var speed_multiplier: float = 1.0
var _is_speech_pending: bool = false
var _pending_seq: int = 0
var _pending_text: String = ""
var _speech_timeout_timer: float = 0.0
var _is_connected: bool = false
var _has_active_feedback: bool = false
var is_science_mode: bool = false
var _talk_chips: HFlowContainer = null
var _talk_fact_banner: PanelContainer = null
var _lbl_speech_fact: Label = null
var _milestone_toast: Label = null
var _milestone_toast_timeleft: float = 0.0
# Last observed Field Notes achieved flags (id -> bool). A toast fires only on
# a genuine False -> True transition, so load and reset never announce
# milestones by themselves.
var _milestone_achieved_seen: Dictionary = {}

@onready var btn_play_pause: Button = $TopBar/HBox/BtnPlayPause
@onready var btn_step: Button = $TopBar/HBox/BtnStep
@onready var btn_speed_1x: Button = $TopBar/HBox/BtnSpeed1
@onready var btn_speed_2x: Button = $TopBar/HBox/BtnSpeed2
@onready var btn_speed_4x: Button = $TopBar/HBox/BtnSpeed4
@onready var btn_save: Button = $TopBar/HBox/BtnSave
@onready var btn_load: Button = $TopBar/HBox/BtnLoad
@onready var btn_reset: Button = $TopBar/HBox/BtnReset
@onready var btn_debug: Button = $TopBar/HBox/BtnDebug
@onready var btn_memory: Button = $TopBar/HBox/BtnMemory
@onready var btn_learning: Button = $TopBar/HBox/BtnLearning
@onready var btn_notebook: Button = $TopBar/HBox/BtnNotebook if has_node("TopBar/HBox/BtnNotebook") else null
@onready var btn_control_lab: Button = $TopBar/HBox/BtnControlLab if has_node("TopBar/HBox/BtnControlLab") else null
@onready var btn_build: Button = $TopBar/HBox/BtnBuild if has_node("TopBar/HBox/BtnBuild") else null
@onready var btn_mute: Button = $TopBar/HBox/BtnMute if has_node("TopBar/HBox/BtnMute") else null
@onready var btn_help: Button = $TopBar/HBox/BtnHelp

@onready var lbl_status: Label = $TopBar/HBox/StatusLabel
@onready var panel_help: PanelContainer = $HelpPanel

@onready var bar_conversation: PanelContainer = $ConversationBar if has_node("ConversationBar") else null
@onready var btn_talk_toggle: Button = $BtnTalkToggle if has_node("BtnTalkToggle") else null
@onready var line_dialogue: LineEdit = $ConversationBar/HBox/DialogueInput if has_node("ConversationBar/HBox/DialogueInput") else null
@onready var btn_say: Button = $ConversationBar/HBox/BtnSay if has_node("ConversationBar/HBox/BtnSay") else null
@onready var lbl_dialogue_history: Label = $ConversationBar/HBox/DialogueHistory if has_node("ConversationBar/HBox/DialogueHistory") else null


func _ready() -> void:
	lbl_status.visible = false
	btn_play_pause.pressed.connect(_on_play_pause_pressed)
	btn_step.pressed.connect(_on_step_pressed)
	btn_speed_1x.pressed.connect(func(): _set_speed(1.0))
	btn_speed_2x.pressed.connect(func(): _set_speed(2.0))
	btn_speed_4x.pressed.connect(func(): _set_speed(4.0))
	btn_save.pressed.connect(func():
		if save_slots_requested.get_connections().size() > 0:
			save_slots_requested.emit("save")
		else:
			_on_save_pressed()
	)
	btn_load.pressed.connect(func():
		if save_slots_requested.get_connections().size() > 0:
			save_slots_requested.emit("load")
		else:
			_on_load_pressed()
	)
	btn_reset.pressed.connect(_on_reset_pressed)
	btn_debug.pressed.connect(func(): toggle_debug_requested.emit())
	btn_memory.pressed.connect(func(): toggle_memory_requested.emit())
	btn_learning.pressed.connect(func(): toggle_learning_requested.emit())
	if btn_notebook:
		btn_notebook.toggle_mode = true
		btn_notebook.pressed.connect(func(): toggle_notebook_requested.emit())
	if btn_control_lab:
		btn_control_lab.toggle_mode = true
		btn_control_lab.pressed.connect(func(): toggle_control_lab_requested.emit())
	if btn_build:
		btn_build.toggle_mode = true
		btn_build.pressed.connect(func(): toggle_build_requested.emit())
	if btn_mute:
		btn_mute.toggle_mode = true
		btn_mute.pressed.connect(func(): toggle_mute_requested.emit())
	btn_help.pressed.connect(_toggle_help)

	_style_toolbar()
	_style_help_panel()
	_style_talk_bar()
	_build_talk_chips()
	_build_talk_fact_banner()
	_build_milestone_toast()
	if btn_talk_toggle:
		_style_talk_toggle()
		btn_talk_toggle.pressed.connect(_toggle_talk)
	if line_dialogue:
		line_dialogue.max_length = 128
		line_dialogue.editable = _is_connected and not _is_speech_pending
		line_dialogue.text_submitted.connect(_on_say_submitted)
		line_dialogue.gui_input.connect(_on_dialogue_gui_input)
	if btn_say:
		btn_say.disabled = not _is_connected or _is_speech_pending
		btn_say.pressed.connect(_on_say_pressed)


func _process(delta: float) -> void:
	if _is_speech_pending:
		_speech_timeout_timer += delta
		if _speech_timeout_timer >= SPEECH_TIMEOUT_SEC:
			handle_speech_timeout()
	if _milestone_toast and _milestone_toast_timeleft > 0.0:
		_milestone_toast_timeleft = maxf(0.0, _milestone_toast_timeleft - delta)
		if _milestone_toast_timeleft == 0.0:
			_milestone_toast.visible = false
		else:
			_milestone_toast.modulate.a = clampf(
				_milestone_toast_timeleft / MILESTONE_TOAST_FADE_SEC, 0.0, 1.0)


# Player-facing help shares the strip's material language; it is the only place affordance claims
# (e.g. what a toy or a fruit looks like) are allowed to be spelled out.
func _style_help_panel() -> void:
	if not panel_help:
		return
	var box := StyleBoxFlat.new()
	box.bg_color = Color(CHROME_BG.r, CHROME_BG.g, CHROME_BG.b, 0.97)
	box.border_color = CHROME_BORDER
	box.set_border_width_all(1)
	box.set_corner_radius_all(8)
	box.shadow_color = Color(0, 0, 0, 0.45)
	box.shadow_size = 14
	box.content_margin_left = 18
	box.content_margin_right = 18
	box.content_margin_top = 14
	box.content_margin_bottom = 14
	panel_help.add_theme_stylebox_override("panel", box)

	var title := panel_help.get_node_or_null("VBox/HelpTitle") as Label
	if title:
		title.add_theme_font_size_override("font_size", 15)
		title.add_theme_color_override("font_color", CHROME_TEXT)
	var body := panel_help.get_node_or_null("VBox/HelpText") as RichTextLabel
	if body:
		body.add_theme_font_size_override("normal_font_size", 12)
		body.add_theme_color_override("default_color", CHROME_TEXT_DIM)


# One material language for the player chrome: a matte instrument strip with flat controls.
# Nothing here carries meaning beyond affordance; active Lab-scanner modes are shown only when the
# panel is genuinely open (see set_mode_states).
func _style_toolbar() -> void:
	var bar := $TopBar as PanelContainer
	if bar:
		var strip := StyleBoxFlat.new()
		strip.bg_color = Color(CHROME_BG.r, CHROME_BG.g, CHROME_BG.b, 0.97)
		strip.border_color = CHROME_BORDER
		strip.border_width_bottom = 1
		strip.content_margin_left = 8
		strip.content_margin_right = 8
		strip.content_margin_top = 3
		strip.content_margin_bottom = 3
		bar.add_theme_stylebox_override("panel", strip)

	for btn in [btn_play_pause, btn_step, btn_speed_1x, btn_speed_2x, btn_speed_4x,
			btn_save, btn_load, btn_reset, btn_debug, btn_memory, btn_learning, btn_notebook, btn_control_lab, btn_build, btn_mute, btn_help]:
		if btn:
			_style_strip_button(btn)

	if lbl_status:
		lbl_status.add_theme_color_override("font_color", CHROME_TEXT_DIM)
		lbl_status.add_theme_font_size_override("font_size", 12)
		lbl_status.clip_text = true
		lbl_status.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS

	var box := bar.get_node_or_null("HBox") as HBoxContainer if bar else null
	if box:
		for child in box.get_children():
			if child is VSeparator:
				child.modulate = Color(1, 1, 1, 0.18)


func _style_strip_button(btn: Button) -> void:
	btn.add_theme_font_size_override("font_size", 12)
	btn.add_theme_color_override("font_color", CHROME_TEXT)
	btn.add_theme_color_override("font_hover_color", Color("#F4EFE2"))
	btn.add_theme_color_override("font_pressed_color", CHROME_ACCENT)
	btn.add_theme_color_override("font_disabled_color", Color("#6C756E"))
	btn.add_theme_stylebox_override("normal", _strip_box(Color(0, 0, 0, 0), Color(0, 0, 0, 0)))
	btn.add_theme_stylebox_override("hover", _strip_box(Color("#2E3630"), CHROME_BORDER))
	btn.add_theme_stylebox_override("pressed", _strip_box(Color("#1B201D"), CHROME_ACCENT))
	btn.add_theme_stylebox_override("disabled", _strip_box(Color(0, 0, 0, 0), Color(0, 0, 0, 0)))
	btn.add_theme_stylebox_override("focus", StyleBoxEmpty.new())


func _strip_box(bg: Color, border: Color) -> StyleBoxFlat:
	var box := StyleBoxFlat.new()
	box.bg_color = bg
	box.border_color = border
	box.set_border_width_all(1)
	box.set_corner_radius_all(3)
	box.content_margin_left = 7
	box.content_margin_right = 7
	box.content_margin_top = 1
	box.content_margin_bottom = 1
	return box


# Toggled buttons must reflect the real panel state, including when a mode is switched by key.
func set_mode_states(science_active: bool, memory_active: bool, learning_active: bool = false) -> void:
	if btn_debug:
		btn_debug.set_pressed_no_signal(science_active)
	if btn_memory:
		btn_memory.set_pressed_no_signal(memory_active)
	if btn_learning:
		btn_learning.set_pressed_no_signal(learning_active)


# The talk bar is collapsed to a single control in player mode. It must read as a control, not as
# inert chrome in the HUD band, and it stays marked experimental in its tooltip.
func _style_talk_toggle() -> void:
	if not btn_talk_toggle:
		return
	btn_talk_toggle.text = "Talk (T)"
	btn_talk_toggle.tooltip_text = "Experimental prefix dialogue. Show or hide the Talk bar (T)."
	btn_talk_toggle.add_theme_font_size_override("font_size", 12)
	btn_talk_toggle.add_theme_color_override("font_color", CHROME_TEXT)
	btn_talk_toggle.add_theme_color_override("font_hover_color", Color("#F4EFE2"))
	btn_talk_toggle.add_theme_color_override("font_pressed_color", CHROME_ACCENT)
	btn_talk_toggle.add_theme_stylebox_override("normal", _talk_box(Color("#2A302B"), CHROME_BORDER))
	btn_talk_toggle.add_theme_stylebox_override("hover", _talk_box(Color("#343D36"), CHROME_ACCENT))
	btn_talk_toggle.add_theme_stylebox_override("pressed", _talk_box(Color("#1B201D"), CHROME_ACCENT))
	btn_talk_toggle.add_theme_stylebox_override("focus", StyleBoxEmpty.new())


func _talk_box(bg: Color, border: Color) -> StyleBoxFlat:
	var box := StyleBoxFlat.new()
	box.bg_color = bg
	box.border_color = border
	box.set_border_width_all(1)
	box.set_corner_radius_all(4)
	box.content_margin_left = 8
	box.content_margin_right = 8
	box.content_margin_top = 4
	box.content_margin_bottom = 4
	return box


# The talk bar docks as a solid instrument strip. Without a panel style it drew nothing, so the
# dialogue text bled straight over the world (and the creature) and was unreadable.
func _style_talk_bar() -> void:
	if not bar_conversation:
		return
	var box := StyleBoxFlat.new()
	box.bg_color = Color(CHROME_BG.r, CHROME_BG.g, CHROME_BG.b, 0.94)
	box.border_color = CHROME_BORDER
	box.set_border_width_all(1)
	box.set_corner_radius_all(6)
	box.content_margin_left = 10
	box.content_margin_right = 10
	box.content_margin_top = 6
	box.content_margin_bottom = 6
	bar_conversation.add_theme_stylebox_override("panel", box)

	# Inner fields share the strip's material language and must stay opaque over the world.
	if line_dialogue:
		var field := StyleBoxFlat.new()
		field.bg_color = Color("#1B201D")
		field.border_color = CHROME_BORDER
		field.set_border_width_all(1)
		field.set_corner_radius_all(4)
		field.content_margin_left = 8
		field.content_margin_right = 8
		line_dialogue.add_theme_stylebox_override("normal", field)
		var focus := field.duplicate() as StyleBoxFlat
		focus.border_color = CHROME_ACCENT
		line_dialogue.add_theme_stylebox_override("focus", focus)
		line_dialogue.add_theme_color_override("font_color", CHROME_TEXT)
		line_dialogue.add_theme_color_override("font_placeholder_color", Color("#6C756E"))
	if btn_say:
		btn_say.add_theme_font_size_override("font_size", 12)
		btn_say.add_theme_color_override("font_color", CHROME_TEXT)
		btn_say.add_theme_color_override("font_hover_color", Color("#F4EFE2"))
		btn_say.add_theme_stylebox_override("normal", _talk_box(Color("#2A302B"), CHROME_BORDER))
		btn_say.add_theme_stylebox_override("hover", _talk_box(Color("#343D36"), CHROME_ACCENT))
		btn_say.add_theme_stylebox_override("pressed", _talk_box(Color("#1B201D"), CHROME_ACCENT))
		btn_say.add_theme_stylebox_override("focus", StyleBoxEmpty.new())


# Four compact one-click Talk chips docked just above the ConversationBar input.
# Clicking a chip submits its text through the same sequenced `say` path as typing.
func _build_talk_chips() -> void:
	if not bar_conversation:
		return
	var chips := HFlowContainer.new()
	chips.name = "TalkChips"
	chips.visible = false
	chips.anchor_left = bar_conversation.anchor_left
	chips.anchor_right = bar_conversation.anchor_right
	chips.anchor_top = bar_conversation.anchor_top
	chips.anchor_bottom = bar_conversation.anchor_bottom
	chips.offset_left = bar_conversation.offset_left
	chips.offset_right = bar_conversation.offset_right
	chips.offset_top = bar_conversation.offset_top - 34.0
	chips.offset_bottom = bar_conversation.offset_top - 6.0
	chips.grow_horizontal = 2
	chips.add_theme_constant_override("h_separation", 6)
	chips.mouse_filter = Control.MOUSE_FILTER_IGNORE
	for chip_text in TALK_CHIPS:
		var chip := Button.new()
		chip.text = chip_text
		chip.tooltip_text = "Send to the creature: %s" % chip_text
		chip.focus_mode = Control.FOCUS_ALL
		chip.add_theme_font_size_override("font_size", 11)
		chip.add_theme_color_override("font_color", CHROME_TEXT)
		chip.add_theme_color_override("font_hover_color", Color("#F4EFE2"))
		chip.add_theme_color_override("font_pressed_color", CHROME_ACCENT)
		chip.add_theme_stylebox_override("normal", _talk_box(Color("#2A302B"), CHROME_BORDER))
		chip.add_theme_stylebox_override("hover", _talk_box(Color("#343D36"), CHROME_ACCENT))
		chip.add_theme_stylebox_override("pressed", _talk_box(Color("#1B201D"), CHROME_ACCENT))
		chip.add_theme_stylebox_override("focus", StyleBoxEmpty.new())
		chip.pressed.connect(func() -> void: _on_say_submitted(chip_text))
		chips.add_child(chip)
	add_child(chips)
	_talk_chips = chips


# WS-5 Field Notes toast: a small top-center label that fades out after
# MILESTONE_TOAST_SEC. It never intercepts the mouse (MOUSE_FILTER_IGNORE), so
# it can never block the world hand, a panel or the Talk bar.
func _build_milestone_toast() -> void:
	var toast := Label.new()
	toast.name = "MilestoneToast"
	toast.visible = false
	toast.anchor_left = 0.5
	toast.anchor_right = 0.5
	toast.anchor_top = 0.0
	toast.anchor_bottom = 0.0
	toast.offset_left = -220.0
	toast.offset_right = 220.0
	toast.offset_top = 56.0
	toast.offset_bottom = 84.0
	toast.grow_horizontal = Control.GROW_DIRECTION_BOTH
	toast.mouse_filter = Control.MOUSE_FILTER_IGNORE
	toast.z_index = 16
	toast.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	toast.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	toast.add_theme_font_size_override("font_size", 12)
	add_child(toast)
	_milestone_toast = toast
	apply_botanical_theme(0.0)


func apply_botanical_theme(nf: float) -> void:
	if _milestone_toast == null:
		return
	var tok := _BotanicalTheme.tokens(nf)
	_milestone_toast.add_theme_color_override("font_color", tok["text_primary"])
	_milestone_toast.add_theme_stylebox_override("normal", _BotanicalTheme.make_pill_box(nf, false, 14, 14, 5))


# Field Notes observation: announce only a genuine newly-achieved milestone.
# The first frame that carries milestone data initializes the seen map without
# announcing anything, and load/reset never flip a flag True by themselves.
func _check_milestone_toast(state: Dictionary) -> void:
	var care_val = state.get("care", null)
	if not (care_val is Dictionary):
		return
	var raw = (care_val as Dictionary).get("milestones", null)
	if not (raw is Array) or (raw as Array).is_empty():
		return
	var first_sight := _milestone_achieved_seen.is_empty()
	var newly: Array[String] = []
	for entry in raw:
		if not (entry is Dictionary):
			continue
		var ed := entry as Dictionary
		var mid := str(ed.get("id", ""))
		if mid.is_empty():
			continue
		var achieved := bool(ed.get("achieved", false))
		if mid in _milestone_achieved_seen \
				and achieved and not bool(_milestone_achieved_seen[mid]):
			var label := str(ed.get("label", mid))
			if not label.is_empty():
				newly.append(label)
		_milestone_achieved_seen[mid] = achieved
	if first_sight or newly.is_empty():
		return
	if _milestone_toast == null:
		_build_milestone_toast()
	_milestone_toast.text = "Field note: " + " · ".join(PackedStringArray(newly))
	_milestone_toast.modulate.a = 1.0
	_milestone_toast.visible = true
	_milestone_toast_timeleft = MILESTONE_TOAST_SEC


# Dismiss the Field Notes toast immediately (also used by tests).
func dismiss_milestone_toast() -> void:
	_milestone_toast_timeleft = 0.0
	if _milestone_toast:
		_milestone_toast.visible = false


func _build_talk_fact_banner() -> void:
	if not bar_conversation:
		return
	var banner := PanelContainer.new()
	banner.name = "TalkFactBanner"
	banner.visible = false
	banner.anchor_left = 0.44
	banner.anchor_right = bar_conversation.anchor_right
	banner.anchor_top = bar_conversation.anchor_top
	banner.anchor_bottom = bar_conversation.anchor_bottom
	banner.offset_left = 0.0
	banner.offset_right = bar_conversation.offset_right
	banner.offset_top = bar_conversation.offset_top - 34.0
	banner.offset_bottom = bar_conversation.offset_top - 6.0
	banner.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var style := _talk_box(Color(CHROME_BG.r, CHROME_BG.g, CHROME_BG.b, 0.92), CHROME_BORDER)
	style.content_margin_left = 8
	style.content_margin_right = 8
	style.content_margin_top = 3
	style.content_margin_bottom = 3
	banner.add_theme_stylebox_override("panel", style)
	var lbl := Label.new()
	lbl.name = "LblSpeechFact"
	lbl.add_theme_font_size_override("font_size", 11)
	lbl.add_theme_color_override("font_color", CHROME_TEXT_DIM)
	lbl.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	lbl.text = "Speech only (not a motor command)"
	banner.add_child(lbl)
	add_child(banner)
	_talk_fact_banner = banner
	_lbl_speech_fact = lbl


func _sync_talk_chips_visible() -> void:
	if _talk_chips and bar_conversation:
		_talk_chips.visible = bar_conversation.visible
	if _talk_fact_banner and bar_conversation:
		_talk_fact_banner.visible = bar_conversation.visible


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		# Strict input isolation: while keyboard focus is inside a blocking
		# inspector panel (Lab Notebook or Control Lab), world hotkeys must not
		# fire from that panel.
		var notebook_focused := InspectorStyle.is_focus_in_panel(get_viewport(), "LabNotebookPanel")
		var lab_focused := InspectorStyle.is_focus_in_panel(get_viewport(), "ControlLabPanel")
		var panel_focused := notebook_focused or lab_focused
		if event.keycode == KEY_SPACE:
			if not panel_focused:
				_on_play_pause_pressed()
		elif event.keycode == KEY_R and event.ctrl_pressed:
			_on_reset_pressed()
		elif event.keycode == KEY_S and event.ctrl_pressed:
			_on_save_pressed()
		elif event.keycode == KEY_L and event.ctrl_pressed:
			_on_load_pressed()
		elif event.keycode == KEY_H:
			if not panel_focused:
				_toggle_help()
		elif event.keycode == KEY_T and not event.ctrl_pressed and not event.alt_pressed:
			var focus_owner = get_viewport().gui_get_focus_owner()
			if not (focus_owner is LineEdit) and not panel_focused:
				_toggle_talk()
		elif event.keycode == KEY_N and not event.ctrl_pressed and not event.alt_pressed:
			var focus_owner_n = get_viewport().gui_get_focus_owner()
			if not (focus_owner_n is LineEdit) and not panel_focused:
				toggle_notebook_requested.emit()
		elif event.keycode == KEY_C and not event.ctrl_pressed and not event.alt_pressed:
			var focus_owner_c = get_viewport().gui_get_focus_owner()
			if not (focus_owner_c is LineEdit) and not panel_focused:
				toggle_control_lab_requested.emit()
		elif event.keycode == KEY_B and not event.ctrl_pressed and not event.alt_pressed:
			var focus_owner_b = get_viewport().gui_get_focus_owner()
			if not (focus_owner_b is LineEdit) and not panel_focused:
				toggle_build_requested.emit()
		elif event.keycode == KEY_M and not event.ctrl_pressed and not event.alt_pressed:
			var focus_owner_m = get_viewport().gui_get_focus_owner()
			if not (focus_owner_m is LineEdit) and not panel_focused:
				toggle_mute_requested.emit()
		elif event.keycode == KEY_ESCAPE:
			if line_dialogue and line_dialogue.has_focus():
				_close_talk()


func _safe_str(val: Variant) -> String:
	if val == null:
		return ""
	var s := str(val)
	if s == "<null>":
		return ""
	return s


func update_from_state(state: Dictionary) -> void:
	is_paused = bool(state.get("is_paused", false))
	btn_play_pause.text = "Resume" if is_paused else "Pause"
	btn_step.disabled = not is_paused

	speed_multiplier = float(state.get("speed_multiplier", 1.0))

	var tick := int(state.get("tick", 0))
	var sim_t := float(state.get("sim_time", 0.0))
	var moch: Dictionary = state.get("mochling", {})
	var act: Dictionary = moch.get("action", {})
	var verb := _safe_str(act.get("verb", "wait")).to_upper()
	var tid := _safe_str(act.get("target_id", ""))

	var ckpt_text := "unknown"
	var ckpt_val = state.get("checkpoint_identity", null)
	if ckpt_val is Dictionary and not ckpt_val.is_empty():
		var cid := _safe_str(ckpt_val.get("checkpoint_id", ""))
		var csha := _safe_str(ckpt_val.get("sha256", ""))
		var sha8 := csha.substr(0, 8) if csha.length() >= 8 else csha
		if cid != "" and sha8 != "":
			ckpt_text = "%s (%s)" % [cid, sha8]
		elif cid != "":
			ckpt_text = cid
		elif sha8 != "":
			ckpt_text = sha8

	lbl_status.text = "Tick: %d (%.1fs) | Model: %s | Action: %s %s" % [
		tick, sim_t, ckpt_text, verb, ("-> " + tid if tid != "" and tid != "None" else "")
	]

	var p: Dictionary = state.get("player", {})
	var last_caretaker_msg := _safe_str(p.get("last_utterance", ""))
	var last_mochi_msg := _safe_str(moch.get("last_utterance", ""))
	if lbl_dialogue_history and not _is_speech_pending and not _has_active_feedback:
		if last_mochi_msg != "":
			lbl_dialogue_history.text = "Mochi: \"%s\"" % last_mochi_msg
		elif last_caretaker_msg != "":
			lbl_dialogue_history.text = "You: \"%s\"" % last_caretaker_msg

	if _lbl_speech_fact:
		var body_d: Dictionary = moch.get("body", {})
		var e_val = body_d.get("energy", null)
		var h_val = body_d.get("hunger", null)
		var e_str := ("%.0f%%" % (float(e_val) * 100.0)) if (e_val is float or e_val is int) else "--"
		var h_str := ("%.0f%%" % (float(h_val) * 100.0)) if (h_val is float or h_val is int) else "--"
		var st_str := _safe_str(act.get("status", "success"))
		var act_str := "%s%s" % [verb, (" -> " + tid if tid != "" and tid != "None" else "")]
		_lbl_speech_fact.text = "Speech != command | Actual body: E %s H %s | Action: %s (%s)" % [
			e_str, h_str, act_str, st_str
		]

	# WS-5 Field Notes: a subtle toast fires only on a newly achieved milestone.
	_check_milestone_toast(state)


func _toggle_talk() -> void:
	if not bar_conversation:
		return
	bar_conversation.visible = not bar_conversation.visible
	_sync_talk_chips_visible()
	if bar_conversation.visible:
		if line_dialogue:
			line_dialogue.grab_focus()
	else:
		if line_dialogue and line_dialogue.has_focus():
			line_dialogue.release_focus()


func _close_talk() -> void:
	if bar_conversation:
		bar_conversation.visible = false
	_sync_talk_chips_visible()
	if line_dialogue and line_dialogue.has_focus():
		line_dialogue.release_focus()


# Keeps the Notebook toggle button honest when the panel is toggled elsewhere.
func set_notebook_active(active: bool) -> void:
	if btn_notebook:
		btn_notebook.set_pressed_no_signal(active)


# Keeps the Control Lab toggle button honest when the panel is toggled elsewhere.
func set_control_lab_active(active: bool) -> void:
	if btn_control_lab:
		btn_control_lab.set_pressed_no_signal(active)


# Keeps the Build (B) toggle button honest with the real build-mode state.
func set_build_active(active: bool) -> void:
	if btn_build:
		btn_build.set_pressed_no_signal(active)


# Keeps the Sound toggle button honest with the SoundManager's real mute state.
func set_mute_state(muted: bool) -> void:
	if btn_mute:
		btn_mute.text = "Muted (M)" if muted else "Sound (M)"
		btn_mute.set_pressed_no_signal(muted)


func _on_dialogue_gui_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_ESCAPE:
			_close_talk()
			get_viewport().set_input_as_handled()


func _on_say_pressed() -> void:
	if _is_speech_pending or not _is_connected:
		return
	if line_dialogue and line_dialogue.text.strip_edges() != "":
		_on_say_submitted(line_dialogue.text)


func _on_say_submitted(text: String) -> void:
	if _is_speech_pending or not _is_connected:
		return
	var clean := _safe_str(text).strip_edges()
	if clean.length() == 0:
		return
	if clean.length() > 128:
		clean = clean.substr(0, 128)

	_is_speech_pending = true
	_has_active_feedback = true
	_pending_text = clean
	_speech_timeout_timer = 0.0

	if line_dialogue:
		line_dialogue.text = ""
		line_dialogue.editable = false
	if btn_say:
		btn_say.disabled = true
	if lbl_dialogue_history:
		lbl_dialogue_history.text = "You: \"%s\" (Waiting for reply...)" % clean

	command_requested.emit({"command": "say", "text": clean})


func notify_say_sent(seq: int, text: String) -> void:
	_pending_seq = seq
	if not _is_speech_pending:
		_is_speech_pending = true
		_has_active_feedback = true
		_pending_text = _safe_str(text).strip_edges()
		if _pending_text.length() > 128:
			_pending_text = _pending_text.substr(0, 128)
		_speech_timeout_timer = 0.0
		if line_dialogue:
			line_dialogue.text = ""
			line_dialogue.editable = false
		if btn_say:
			btn_say.disabled = true
		if lbl_dialogue_history:
			lbl_dialogue_history.text = "You: \"%s\" (Waiting for reply...)" % _pending_text


func receive_player_ack(ack: Dictionary) -> void:
	if not _is_speech_pending:
		return

	var cmd := _safe_str(ack.get("command", ""))
	var ack_seq := int(ack.get("player_seq", ack.get("last_applied_player_seq", 0)))

	if cmd != "say" or ack_seq != _pending_seq:
		return

	var status := _safe_str(ack.get("status", "ok"))
	if status == "ok":
		var reply := _safe_str(ack.get("mochi_response", ""))
		if reply != "":
			if lbl_dialogue_history:
				lbl_dialogue_history.text = "Mochi: \"%s\"" % reply
		_clear_speech_pending()
	else:
		var err := _safe_str(ack.get("message", ack.get("error", status)))
		if lbl_dialogue_history:
			lbl_dialogue_history.text = "Error: Speech rejected (%s)" % err
		_fail_speech_pending()


func _clear_speech_pending() -> void:
	_is_speech_pending = false
	_pending_seq = 0
	_pending_text = ""
	_speech_timeout_timer = 0.0
	if line_dialogue:
		line_dialogue.editable = _is_connected
	if btn_say:
		btn_say.disabled = not _is_connected


func _fail_speech_pending() -> void:
	_is_speech_pending = false
	_pending_seq = 0
	_speech_timeout_timer = 0.0
	if line_dialogue:
		if line_dialogue.text.is_empty():
			line_dialogue.text = _pending_text
		line_dialogue.editable = _is_connected
	if btn_say:
		btn_say.disabled = not _is_connected


func handle_speech_timeout() -> void:
	if not _is_speech_pending:
		return
	if lbl_dialogue_history:
		lbl_dialogue_history.text = "Error: Speech timed out (no reply)"
	_fail_speech_pending()


func reset_speech_pending() -> void:
	_has_active_feedback = false
	_clear_speech_pending()
	if line_dialogue:
		line_dialogue.text = ""
	if lbl_dialogue_history:
		lbl_dialogue_history.text = ""


func set_science_mode(active: bool) -> void:
	is_science_mode = active
	lbl_status.visible = active or not _is_connected


func set_connection_status(is_online: bool) -> void:
	_is_connected = is_online
	if not is_online:
		lbl_status.visible = true
		lbl_status.text = "[!] Disconnected from server (reconnecting...)"
		if _is_speech_pending:
			if lbl_dialogue_history:
				lbl_dialogue_history.text = "Error: Disconnected while waiting for reply"
			_fail_speech_pending()
		if line_dialogue:
			line_dialogue.editable = false
		if btn_say:
			btn_say.disabled = true
	else:
		lbl_status.visible = is_science_mode
		if line_dialogue:
			line_dialogue.editable = not _is_speech_pending
		if btn_say:
			btn_say.disabled = _is_speech_pending


func _on_play_pause_pressed() -> void:
	if is_paused:
		command_requested.emit({"command": "resume"})
	else:
		command_requested.emit({"command": "pause"})


func _on_step_pressed() -> void:
	command_requested.emit({"command": "step"})


func _set_speed(speed: float) -> void:
	command_requested.emit({"command": "set_speed", "speed": speed})


func _on_save_pressed() -> void:
	command_requested.emit({"command": "save_world"})


func _on_load_pressed() -> void:
	reset_speech_pending()
	command_requested.emit({"command": "load_world"})


func _on_reset_pressed() -> void:
	reset_speech_pending()
	command_requested.emit({"command": "reset_world"})


func _toggle_help() -> void:
	if panel_help:
		panel_help.visible = not panel_help.visible
