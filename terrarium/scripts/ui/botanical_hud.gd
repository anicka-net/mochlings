extends Control

const BotanicalTheme = preload("res://scripts/ui/botanical_theme.gd")
const MochlingPortrait = preload("res://scripts/ui/mochling_portrait.gd")

## Everyday Living Terrarium HUD:
## - Top-left: scalable Mochling portrait medallion strip
## - Top-center: airy Biome navigation pill
## - Top-right: Time/Pause (+ speed popover), Field Journal toggle, Menu popover
## - Lower-left: compact contextual Selected Creature Card
## - Bottom-center: stable screen-space Talk pill + Observe/Talk triggers
## - In-world: clamped speech bubble following the speaking Mochling

signal creature_selected(actor_id: String)
signal biome_selected(index: int)
signal toggle_pause_requested()
signal speed_requested(mult: float)
signal toggle_journal_requested(tab_name: String)
signal toggle_observe_requested()
signal toggle_follow_requested()
signal hand_feed_requested(actor_id: String, entity_id: String)
signal rename_requested(actor_id: String, current_name: String)
signal say_requested(text: String)
signal save_requested()
signal load_requested()
signal reset_requested()
signal toggle_mute_requested()
signal toggle_build_requested()
signal help_requested()
signal daughter_recite_requested(prompt: String)
signal daughter_install_requested()
signal visit_pavilion_requested()

const _BIOME_NAMES := ["Nest", "Meadow", "Forest", "Beach"]
const _QUICK_PROMPTS := [
	"Want to play with the blue ball?",
	"Are you hungry?",
	"Come over here!",
]

var night_factor: float = 0.0
var _applied_nf: float = -1.0
var _is_paused: bool = false
var _speed_mult: float = 1.0
var _is_muted: bool = false
var _is_following: bool = true
var _is_journal_open: bool = false
var _is_observe_mode: bool = false
var _is_talk_open: bool = false
var _is_history_open: bool = false
var _is_menu_open: bool = false
var _is_speed_open: bool = false
var _is_speech_pending: bool = false

var _selected_id: String = ""
var _selected_actor: Dictionary = {}
var _actors: Array = []
var _actor_names: Dictionary = {}
var _last_state: Dictionary = {}
var _current_feed_entity_id: String = ""
var _current_feed_pos: Vector2 = Vector2.ZERO
var _current_feed_needs_move: bool = false
var _active_biome_idx: int = 0
var _multi_biome_enabled: bool = true

# Recent conversation history (kept compact, never dominates terrarium)
var _chat_history: Array = []
var _last_seen_mochi_utterance: String = ""
var _active_bubble_text: String = ""
var _active_bubble_actor_id: String = ""
var _active_bubble_timer: float = 0.0

# Root containers
var _chrome_layer: Control = null
var _portrait_scroll: ScrollContainer = null
var _portrait_hbox: HBoxContainer = null
var _pop_badge: Label = null
var _portrait_items: Dictionary = {} # actor_id -> {box, portrait, name_lbl}

var _biome_pill: PanelContainer = null
var _biome_buttons: Array = []

var _top_right_hbox: HBoxContainer = null
var _btn_time: Button = null
var _btn_journal: Button = null
var _btn_menu: Button = null
var _speed_popover: PanelContainer = null
var _speed_buttons: Dictionary = {}
var _menu_popover: PanelContainer = null
var _menu_mute_btn: Button = null

var _creature_card: PanelContainer = null
var _card_portrait: MochlingPortrait = null
var _card_name_lbl: Label = null
var _card_stage_lbl: Label = null
var _bar_energy: ProgressBar = null
var _bar_hunger: ProgressBar = null
var _bar_curiosity: ProgressBar = null
var _btn_card_feed: Button = null
var _btn_card_follow: Button = null
var _btn_card_talk: Button = null
var _btn_card_journal: Button = null
var _btn_card_rename: Button = null

var _bottom_actions_hbox: HBoxContainer = null
var _btn_talk_quick: Button = null
var _btn_observe_quick: Button = null

var _talk_pill: PanelContainer = null
var _talk_target_lbl: Label = null
var _talk_input: LineEdit = null
var _talk_send_btn: Button = null
var _talk_hist_btn: Button = null
var _talk_chips_hbox: HBoxContainer = null
var _history_popover: PanelContainer = null
var _history_vbox: VBoxContainer = null

var _speech_bubble: PanelContainer = null
var _speech_bubble_lbl: Label = null

var _observe_restore_btn: Button = null
var _pavilion_card: PanelContainer = null
var _pav_poem_lbl: Label = null
var _pav_status_lbl: Label = null
var _pav_recite_btn: Button = null
var _pav_install_btn: Button = null
var _pav_chips_hbox: HBoxContainer = null
var _daughter_installed: bool = false
var _granddaughter_installed: bool = false
var _daughter_speaker: String = "花兒"
var _daughter_poem: String = ""
var _daughter_poem_gloss: String = ""
var _daughter_reply_speaker: String = ""
var _daughter_reply_poem: String = ""
var _daughter_reply_gloss: String = ""
var _daughter_mood: String = "moon_calm"
var _daughter_trigger_actor: String = ""


func _ready() -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	_build_ui()
	apply_theme(0.0, true)


func _process(delta: float) -> void:
	if _active_bubble_timer > 0.0:
		_active_bubble_timer = maxf(0.0, _active_bubble_timer - delta)
		if _active_bubble_timer <= 0.0 and _speech_bubble != null:
			_speech_bubble.visible = false
	_layout_bottom_controls()


func _build_ui() -> void:
	_chrome_layer = Control.new()
	_chrome_layer.name = "BotanicalChrome"
	_chrome_layer.set_anchors_preset(Control.PRESET_FULL_RECT)
	_chrome_layer.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_chrome_layer)

	_build_top_left_portraits()
	_build_top_center_biomes()
	_build_top_right_controls()
	_build_selected_creature_card()
	_build_bottom_quick_actions()
	_build_talk_pill()
	_build_speech_bubble()
	_build_observe_restore()
	_build_pavilion_card()


func _build_top_left_portraits() -> void:
	var holder := HBoxContainer.new()
	holder.name = "PortraitStripHolder"
	holder.position = Vector2(14, 12)
	holder.add_theme_constant_override("separation", 6)
	holder.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_chrome_layer.add_child(holder)

	_portrait_scroll = ScrollContainer.new()
	_portrait_scroll.custom_minimum_size = Vector2(160, 74)
	_portrait_scroll.vertical_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_portrait_scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_AUTO
	_portrait_scroll.mouse_filter = Control.MOUSE_FILTER_PASS
	holder.add_child(_portrait_scroll)

	_portrait_hbox = HBoxContainer.new()
	_portrait_hbox.add_theme_constant_override("separation", 10)
	_portrait_scroll.add_child(_portrait_hbox)

	_pop_badge = Label.new()
	_pop_badge.visible = false
	_pop_badge.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	_pop_badge.add_theme_font_size_override("font_size", 11)
	holder.add_child(_pop_badge)


func _build_top_center_biomes() -> void:
	_biome_pill = PanelContainer.new()
	_biome_pill.name = "BiomePill"
	_biome_pill.set_anchors_preset(Control.PRESET_CENTER_TOP)
	_biome_pill.offset_top = 12
	_biome_pill.offset_left = -165
	_biome_pill.offset_right = 165
	_biome_pill.offset_bottom = 44
	_chrome_layer.add_child(_biome_pill)

	var hbox := HBoxContainer.new()
	hbox.alignment = BoxContainer.ALIGNMENT_CENTER
	hbox.add_theme_constant_override("separation", 6)
	_biome_pill.add_child(hbox)

	_biome_buttons.clear()
	for i in range(_BIOME_NAMES.size()):
		var btn := Button.new()
		btn.text = _BIOME_NAMES[i]
		btn.flat = false
		btn.custom_minimum_size = Vector2(68, 24)
		btn.add_theme_font_size_override("font_size", 12)
		var idx := i
		btn.pressed.connect(func() -> void:
			_active_biome_idx = idx
			_refresh_biome_styles()
			biome_selected.emit(idx)
		)
		hbox.add_child(btn)
		_biome_buttons.append(btn)


func _build_top_right_controls() -> void:
	_top_right_hbox = HBoxContainer.new()
	_top_right_hbox.name = "TopRightControls"
	_top_right_hbox.set_anchors_preset(Control.PRESET_TOP_RIGHT)
	_top_right_hbox.offset_left = -164
	_top_right_hbox.offset_right = -14
	_top_right_hbox.offset_top = 12
	_top_right_hbox.offset_bottom = 52
	_top_right_hbox.alignment = BoxContainer.ALIGNMENT_END
	_top_right_hbox.add_theme_constant_override("separation", 8)
	_chrome_layer.add_child(_top_right_hbox)

	_btn_time = Button.new()
	_btn_time.custom_minimum_size = Vector2(40, 40)
	_btn_time.tooltip_text = "Pause / Resume (Space) · Right-click for speed"
	_btn_time.pressed.connect(func() -> void:
		toggle_pause_requested.emit()
	)
	_btn_time.gui_input.connect(func(ev: InputEvent) -> void:
		if ev is InputEventMouseButton and ev.pressed and ev.button_index == MOUSE_BUTTON_RIGHT:
			_set_speed_popover(not _is_speed_open)
	)
	_top_right_hbox.add_child(_btn_time)

	_btn_journal = Button.new()
	_btn_journal.custom_minimum_size = Vector2(40, 40)
	_btn_journal.tooltip_text = "Naturalist's Field Journal (J)"
	_btn_journal.pressed.connect(func() -> void:
		toggle_journal_requested.emit("")
	)
	_top_right_hbox.add_child(_btn_journal)

	_btn_menu = Button.new()
	_btn_menu.custom_minimum_size = Vector2(40, 40)
	_btn_menu.tooltip_text = "Habitat Menu (Save, Load, Settings)"
	_btn_menu.pressed.connect(func() -> void:
		_set_menu_popover(not _is_menu_open)
	)
	_top_right_hbox.add_child(_btn_menu)

	# Speed popover
	_speed_popover = PanelContainer.new()
	_speed_popover.visible = false
	_speed_popover.set_anchors_preset(Control.PRESET_TOP_RIGHT)
	_speed_popover.offset_left = -196
	_speed_popover.offset_right = -54
	_speed_popover.offset_top = 58
	_speed_popover.offset_bottom = 98
	_chrome_layer.add_child(_speed_popover)

	var sp_hbox := HBoxContainer.new()
	sp_hbox.add_theme_constant_override("separation", 4)
	_speed_popover.add_child(sp_hbox)
	for mult in [1.0, 2.0, 4.0]:
		var b := Button.new()
		b.text = "%dx" % int(mult)
		b.custom_minimum_size = Vector2(36, 26)
		var m := float(mult)
		b.pressed.connect(func() -> void:
			speed_requested.emit(m)
			_set_speed_popover(false)
		)
		sp_hbox.add_child(b)
		_speed_buttons[mult] = b

	# Menu popover
	_menu_popover = PanelContainer.new()
	_menu_popover.name = "MenuPopover"
	_menu_popover.visible = false
	_menu_popover.set_anchors_preset(Control.PRESET_TOP_RIGHT)
	_menu_popover.offset_left = -224
	_menu_popover.offset_right = -14
	_menu_popover.offset_top = 58
	_menu_popover.offset_bottom = 338
	_chrome_layer.add_child(_menu_popover)

	var mv := VBoxContainer.new()
	mv.add_theme_constant_override("separation", 5)
	_menu_popover.add_child(mv)

	var mtitle := Label.new()
	mtitle.text = "Habitat Menu"
	mtitle.add_theme_font_size_override("font_size", 13)
	mv.add_child(mtitle)

	_add_menu_btn(mv, "Save World… (Ctrl+S)", func() -> void: save_requested.emit())
	_add_menu_btn(mv, "Load World… (Ctrl+L)", func() -> void: load_requested.emit())
	mv.add_child(HSeparator.new())
	var sp_row := HBoxContainer.new()
	sp_row.add_theme_constant_override("separation", 4)
	var sp_lbl := Label.new()
	sp_lbl.text = "Pace:"
	sp_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	sp_row.add_child(sp_lbl)
	for mult in [1.0, 2.0, 4.0]:
		var sb := Button.new()
		sb.text = "%dx" % int(mult)
		sb.custom_minimum_size = Vector2(36, 24)
		var m := float(mult)
		sb.pressed.connect(func() -> void: speed_requested.emit(m))
		sp_row.add_child(sb)
	mv.add_child(sp_row)

	_menu_mute_btn = _add_menu_btn(mv, "Soundscape: On (M)", func() -> void: toggle_mute_requested.emit())
	_add_menu_btn(mv, "Follow Camera (Z)", func() -> void: toggle_follow_requested.emit())
	_add_menu_btn(mv, "Contraptions / Build (B)", func() -> void: toggle_build_requested.emit())
	_add_menu_btn(mv, "Visit Moon Pavilion (花兒)", func() -> void: visit_pavilion_requested.emit())
	_add_menu_btn(mv, "Open Field Lab (F1)", func() -> void: toggle_journal_requested.emit("lab"))
	mv.add_child(HSeparator.new())
	_add_menu_btn(mv, "Controls & Shortcuts", func() -> void: help_requested.emit())
	_add_menu_btn(mv, "Reset Habitat (Ctrl+R)", func() -> void: reset_requested.emit())


func _add_menu_btn(parent: Node, label_text: String, cb: Callable) -> Button:
	var b := Button.new()
	b.text = label_text
	b.alignment = HORIZONTAL_ALIGNMENT_LEFT
	b.add_theme_font_size_override("font_size", 12)
	b.pressed.connect(func() -> void:
		_set_menu_popover(false)
		cb.call()
	)
	parent.add_child(b)
	return b


func _build_selected_creature_card() -> void:
	_creature_card = PanelContainer.new()
	_creature_card.name = "SelectedCreatureCard"
	_creature_card.visible = false
	_creature_card.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	_creature_card.offset_left = 14
	_creature_card.offset_right = 248
	_creature_card.offset_top = -176
	_creature_card.offset_bottom = -14
	_chrome_layer.add_child(_creature_card)

	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 6)
	_creature_card.add_child(vbox)

	# Header row: portrait + name + rename
	var header := HBoxContainer.new()
	header.add_theme_constant_override("separation", 8)
	vbox.add_child(header)

	_card_portrait = MochlingPortrait.new()
	_card_portrait.custom_minimum_size = Vector2(44, 44)
	_card_portrait.show_vitality_ring = false
	header.add_child(_card_portrait)

	var title_box := VBoxContainer.new()
	title_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	title_box.add_theme_constant_override("separation", 1)
	header.add_child(title_box)

	var name_row := HBoxContainer.new()
	name_row.add_theme_constant_override("separation", 4)
	title_box.add_child(name_row)

	_card_name_lbl = Label.new()
	_card_name_lbl.text = "Mochling"
	_card_name_lbl.add_theme_font_size_override("font_size", 14)
	_card_name_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	name_row.add_child(_card_name_lbl)

	_btn_card_rename = Button.new()
	_btn_card_rename.text = "✎"
	_btn_card_rename.tooltip_text = "Rename Mochling"
	_btn_card_rename.custom_minimum_size = Vector2(24, 22)
	_btn_card_rename.pressed.connect(func() -> void:
		if not _selected_id.is_empty():
			rename_requested.emit(_selected_id, str(_selected_actor.get("name", _selected_id)))
	)
	name_row.add_child(_btn_card_rename)

	_card_stage_lbl = Label.new()
	_card_stage_lbl.text = "Adult · Founder"
	_card_stage_lbl.add_theme_font_size_override("font_size", 11)
	title_box.add_child(_card_stage_lbl)

	# 3 clean minimalist physiological bars
	var bars_box := VBoxContainer.new()
	bars_box.add_theme_constant_override("separation", 4)
	vbox.add_child(bars_box)

	_bar_energy = _make_stat_bar(bars_box, "Energy")
	_bar_hunger = _make_stat_bar(bars_box, "Satiety")
	_bar_curiosity = _make_stat_bar(bars_box, "Curiosity")

	# Compact action row
	var act_row := HBoxContainer.new()
	act_row.add_theme_constant_override("separation", 5)
	vbox.add_child(act_row)

	_btn_card_feed = Button.new()
	_btn_card_feed.text = "Feed"
	_btn_card_feed.tooltip_text = "Move hand near food & Mochling to hand-feed (F6)"
	_btn_card_feed.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_card_feed.add_theme_font_size_override("font_size", 11)
	_btn_card_feed.pressed.connect(func() -> void:
		if not _selected_id.is_empty() and not _current_feed_entity_id.is_empty():
			hand_feed_requested.emit(_selected_id, _current_feed_entity_id)
	)
	act_row.add_child(_btn_card_feed)

	_btn_card_talk = Button.new()
	_btn_card_talk.text = "Talk"
	_btn_card_talk.tooltip_text = "Talk to this Mochling (T)"
	_btn_card_talk.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_card_talk.add_theme_font_size_override("font_size", 11)
	_btn_card_talk.pressed.connect(func() -> void:
		set_talk_open(not _is_talk_open)
	)
	act_row.add_child(_btn_card_talk)

	_btn_card_follow = Button.new()
	_btn_card_follow.text = "Follow"
	_btn_card_follow.tooltip_text = "Toggle follow camera (Z)"
	_btn_card_follow.custom_minimum_size = Vector2(28, 24)
	_btn_card_follow.add_theme_font_size_override("font_size", 11)
	_btn_card_follow.pressed.connect(func() -> void:
		toggle_follow_requested.emit()
	)
	act_row.add_child(_btn_card_follow)

	_btn_card_journal = Button.new()
	_btn_card_journal.text = "Journal"
	_btn_card_journal.tooltip_text = "Open in Naturalist's Field Journal (J)"
	_btn_card_journal.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_card_journal.add_theme_font_size_override("font_size", 11)
	_btn_card_journal.pressed.connect(func() -> void:
		toggle_journal_requested.emit("creature")
	)
	act_row.add_child(_btn_card_journal)


func _make_stat_bar(parent: Node, title: String) -> ProgressBar:
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 6)
	parent.add_child(row)

	var lbl := Label.new()
	lbl.text = title
	lbl.custom_minimum_size = Vector2(56, 14)
	lbl.add_theme_font_size_override("font_size", 11)
	row.add_child(lbl)

	var bar := ProgressBar.new()
	bar.min_value = 0.0
	bar.max_value = 100.0
	bar.value = 80.0
	bar.show_percentage = false
	bar.custom_minimum_size = Vector2(0, 10)
	bar.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	bar.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	row.add_child(bar)
	return bar


func _build_bottom_quick_actions() -> void:
	_bottom_actions_hbox = HBoxContainer.new()
	_bottom_actions_hbox.name = "BottomQuickActions"
	_bottom_actions_hbox.add_theme_constant_override("separation", 6)
	_chrome_layer.add_child(_bottom_actions_hbox)

	_btn_talk_quick = Button.new()
	_btn_talk_quick.custom_minimum_size = Vector2(40, 40)
	_btn_talk_quick.tooltip_text = "Talk to selected Mochling (T)"
	_btn_talk_quick.pressed.connect(func() -> void:
		set_talk_open(not _is_talk_open)
	)
	_bottom_actions_hbox.add_child(_btn_talk_quick)

	_btn_observe_quick = Button.new()
	_btn_observe_quick.custom_minimum_size = Vector2(40, 40)
	_btn_observe_quick.tooltip_text = "Fullscreen Observation Mode (H)"
	_btn_observe_quick.pressed.connect(func() -> void:
		toggle_observe_requested.emit()
	)
	_bottom_actions_hbox.add_child(_btn_observe_quick)


func _build_talk_pill() -> void:
	_talk_pill = PanelContainer.new()
	_talk_pill.name = "TalkPill"
	_talk_pill.visible = false
	_chrome_layer.add_child(_talk_pill)

	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 6)
	_talk_pill.add_child(vbox)

	# Quick prompt chips row
	_talk_chips_hbox = HBoxContainer.new()
	_talk_chips_hbox.add_theme_constant_override("separation", 6)
	vbox.add_child(_talk_chips_hbox)

	_talk_target_lbl = Label.new()
	_talk_target_lbl.text = "To Mochling"
	_talk_target_lbl.add_theme_font_size_override("font_size", 11)
	_talk_chips_hbox.add_child(_talk_target_lbl)

	for prompt in _QUICK_PROMPTS:
		var chip := Button.new()
		chip.text = prompt
		chip.add_theme_font_size_override("font_size", 11)
		var p_txt := str(prompt)
		chip.pressed.connect(func() -> void:
			_submit_talk(p_txt)
		)
		_talk_chips_hbox.add_child(chip)

	# Input row (stable screen-space position)
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 6)
	vbox.add_child(row)

	_talk_input = LineEdit.new()
	_talk_input.placeholder_text = "Say something gentle…"
	_talk_input.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_talk_input.custom_minimum_size = Vector2(280, 30)
	_talk_input.text_submitted.connect(func(txt: String) -> void:
		_submit_talk(txt)
	)
	row.add_child(_talk_input)

	_talk_send_btn = Button.new()
	_talk_send_btn.text = "Send"
	_talk_send_btn.custom_minimum_size = Vector2(54, 30)
	_talk_send_btn.pressed.connect(func() -> void:
		_submit_talk(_talk_input.text)
	)
	row.add_child(_talk_send_btn)

	_talk_hist_btn = Button.new()
	_talk_hist_btn.text = "Log"
	_talk_hist_btn.tooltip_text = "Recent conversation turns"
	_talk_hist_btn.custom_minimum_size = Vector2(40, 30)
	_talk_hist_btn.pressed.connect(func() -> void:
		_is_history_open = not _is_history_open
		_history_popover.visible = _is_history_open
	)
	row.add_child(_talk_hist_btn)

	# Compact conversation history popover
	_history_popover = PanelContainer.new()
	_history_popover.visible = false
	_chrome_layer.add_child(_history_popover)

	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size = Vector2(360, 120)
	_history_popover.add_child(scroll)

	_history_vbox = VBoxContainer.new()
	_history_vbox.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_history_vbox.add_theme_constant_override("separation", 4)
	scroll.add_child(_history_vbox)


func _build_speech_bubble() -> void:
	_speech_bubble = PanelContainer.new()
	_speech_bubble.name = "InWorldSpeechBubble"
	_speech_bubble.visible = false
	_speech_bubble.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_speech_bubble)

	_speech_bubble_lbl = Label.new()
	_speech_bubble_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_speech_bubble_lbl.custom_minimum_size = Vector2(64, 0)
	_speech_bubble_lbl.add_theme_font_size_override("font_size", 13)
	_speech_bubble.add_child(_speech_bubble_lbl)


func _build_observe_restore() -> void:
	_observe_restore_btn = Button.new()
	_observe_restore_btn.name = "ObserveRestoreButton"
	_observe_restore_btn.text = "Exit Observe Mode (O / Esc)"
	_observe_restore_btn.visible = false
	_observe_restore_btn.set_anchors_preset(Control.PRESET_TOP_RIGHT)
	_observe_restore_btn.offset_left = -216
	_observe_restore_btn.offset_right = -14
	_observe_restore_btn.offset_top = 12
	_observe_restore_btn.offset_bottom = 44
	_observe_restore_btn.modulate = Color(1, 1, 1, 0.80)
	_observe_restore_btn.mouse_entered.connect(func() -> void: _observe_restore_btn.modulate = Color(1, 1, 1, 1.0))
	_observe_restore_btn.mouse_exited.connect(func() -> void: _observe_restore_btn.modulate = Color(1, 1, 1, 0.80))
	_observe_restore_btn.pressed.connect(func() -> void:
		toggle_observe_requested.emit()
	)
	add_child(_observe_restore_btn)


func _layout_bottom_controls() -> void:
	var vp := get_viewport_rect().size
	if vp.x <= 10.0 or vp.y <= 10.0:
		return

	# Main is a Node (not a Control), so explicitly size full-rect roots to viewport
	if size != vp:
		size = vp
	if _chrome_layer != null and _chrome_layer.size != vp:
		_chrome_layer.size = vp

	# Top-center Biome Pill
	if _biome_pill != null:
		var bw := 320.0
		_biome_pill.position = Vector2(vp.x * 0.5 - bw * 0.5, 12.0)
		_biome_pill.size = Vector2(bw, 34.0)

	# Top-right Controls + Popovers
	if _top_right_hbox != null:
		_top_right_hbox.position = Vector2(vp.x - 152.0, 12.0)
		_top_right_hbox.size = Vector2(138.0, 40.0)
	if _speed_popover != null:
		_speed_popover.position = Vector2(vp.x - 196.0, 58.0)
		_speed_popover.size = Vector2(142.0, 38.0)
	if _menu_popover != null:
		_menu_popover.position = Vector2(vp.x - 224.0, 58.0)
		_menu_popover.size = Vector2(210.0, 290.0)

	# Lower-left Selected Creature Card
	if _creature_card != null:
		_creature_card.position = Vector2(14.0, vp.y - 178.0)
		_creature_card.size = Vector2(238.0, 164.0)

	# Observe Restore button (top-right)
	if _observe_restore_btn != null:
		_observe_restore_btn.position = Vector2(vp.x - 216.0, 12.0)
		_observe_restore_btn.size = Vector2(202.0, 32.0)
	if _pavilion_card != null and _pavilion_card.visible:
		var pw := 370.0
		var ph := 236.0
		_pavilion_card.position = Vector2(clampf(vp.x * 0.5 - pw * 0.5, 16.0, maxf(16.0, vp.x - pw - 16.0)), 64.0)
		_pavilion_card.size = Vector2(pw, ph)

	# Place Talk & Observe buttons cleanly to the right of the centered bottom shelf
	if _bottom_actions_hbox != null:
		var shelf_half_w := 228.0
		var x_pos := minf(vp.x - 102.0, vp.x * 0.5 + shelf_half_w + 10.0)
		_bottom_actions_hbox.position = Vector2(x_pos, vp.y - 60.0)

	# Keep Talk pill in a stable screen-space position right above the bottom tray
	if _talk_pill != null and _talk_pill.visible:
		var pill_w := clampf(vp.x * 0.44, 380.0, 560.0)
		var pill_h := 80.0
		var px := clampf(vp.x * 0.5 - pill_w * 0.5, 260.0, maxf(16.0, vp.x - pill_w - 16.0))
		if _is_journal_open:
			px = clampf(16.0, 16.0, maxf(16.0, vp.x * 0.45 - pill_w * 0.5))
		_talk_pill.position = Vector2(px, vp.y - 78.0 - pill_h)
		_talk_pill.size = Vector2(pill_w, pill_h)
		if _history_popover != null and _history_popover.visible:
			_history_popover.position = Vector2(px, _talk_pill.position.y - 140.0)
			_history_popover.size = Vector2(pill_w, 132.0)


func _submit_talk(raw: String) -> void:
	var clean := raw.strip_edges()
	if clean.is_empty():
		return
	var target_name := str(_selected_actor.get("name", _selected_id))
	_append_history("You → %s" % target_name, clean)
	_talk_input.text = ""
	_is_speech_pending = true
	say_requested.emit(clean)


func _append_history(speaker: String, text: String) -> void:
	_chat_history.append({"speaker": speaker, "text": text})
	if _chat_history.size() > 14:
		_chat_history.pop_front()
	if _history_vbox == null:
		return
	for c in _history_vbox.get_children():
		c.queue_free()
	var tok := BotanicalTheme.tokens(night_factor)
	for entry in _chat_history:
		var lbl := Label.new()
		lbl.text = "%s: %s" % [str(entry["speaker"]), str(entry["text"])]
		lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		lbl.add_theme_font_size_override("font_size", 11)
		lbl.add_theme_color_override("font_color", tok["text_primary"])
		_history_vbox.add_child(lbl)


func set_talk_open(open: bool) -> void:
	_is_talk_open = open
	if _talk_pill != null:
		_talk_pill.visible = open and not _is_observe_mode
		if open and _talk_input != null:
			_talk_input.grab_focus()
	if not open and _history_popover != null:
		_is_history_open = false
		_history_popover.visible = false
	_layout_bottom_controls()


func is_talk_input_focused() -> bool:
	return _talk_input != null and _talk_input.has_focus()


func set_observe_mode(enabled: bool) -> void:
	_is_observe_mode = enabled
	if _chrome_layer != null:
		_chrome_layer.visible = not enabled
	if _observe_restore_btn != null:
		_observe_restore_btn.visible = enabled
	if enabled:
		_set_menu_popover(false)
		_set_speed_popover(false)


func set_journal_open(open: bool) -> void:
	_is_journal_open = open
	_refresh_top_right_icons()
	_layout_bottom_controls()


func set_sim_state(paused: bool, speed: float, muted: bool, following: bool) -> void:
	_is_paused = paused
	_speed_mult = speed
	_is_muted = muted
	_is_following = following
	if _menu_mute_btn != null:
		_menu_mute_btn.text = "Soundscape: %s (M)" % ("Off" if muted else "On")
	if _btn_card_follow != null:
		_btn_card_follow.text = "Follow ✓" if following else "Follow"
	_refresh_top_right_icons()


func set_multi_biome_enabled(enabled: bool, active_idx: int = 0) -> void:
	_multi_biome_enabled = enabled
	_active_biome_idx = clampi(active_idx, 0, _BIOME_NAMES.size() - 1)
	if _biome_pill != null:
		_biome_pill.visible = enabled
	_refresh_biome_styles()


func update_from_world_state(state: Dictionary, selected_id: String, active_bubble_screen_pos: Vector2, has_bubble_pos: bool) -> void:
	_last_state = state
	_selected_id = selected_id
	var actors_list: Array = []
	if state.get("mochlings") is Array and not (state["mochlings"] as Array).is_empty():
		actors_list = state["mochlings"]
	elif state.get("population") is Dictionary and state["population"].get("actors") is Array:
		actors_list = state["population"]["actors"]
	elif state.get("creatures") is Array:
		actors_list = state["creatures"]
	elif state.get("creature") is Dictionary:
		var single: Dictionary = state["creature"].duplicate(true)
		single["id"] = str(single.get("id", "mochi-1"))
		single["name"] = str(state.get("mochling_name", single.get("name", "Mochling")))
		actors_list = [single]

	_actors = actors_list
	_actor_names = BotanicalTheme.build_actor_name_map(state, _actors)
	_sync_portraits()

	_selected_actor = {}
	for a in _actors:
		if a is Dictionary and str(a.get("id", "")) == _selected_id:
			_selected_actor = a
			break
	if _selected_actor.is_empty() and not _actors.is_empty() and _actors[0] is Dictionary:
		_selected_actor = _actors[0]
		_selected_id = str(_selected_actor.get("id", ""))

	_refresh_creature_card()

	# Update in-world speech bubble from the selected creature's real utterance
	var mochi_msg := ""
	var st = _selected_actor.get("state", {})
	if st is Dictionary:
		var raw_st = st.get("last_utterance", null)
		if raw_st is String:
			mochi_msg = (raw_st as String).strip_edges()
	var dbg = _selected_actor.get("debug", {})
	if mochi_msg.is_empty() and dbg is Dictionary:
		var raw_dbg = dbg.get("last_mochi_utterance", null)
		if raw_dbg is String:
			mochi_msg = (raw_dbg as String).strip_edges()
	if mochi_msg.is_empty() and state.get("mochling") is Dictionary:
		var raw_top = state["mochling"].get("last_utterance", null)
		if raw_top is String:
			mochi_msg = (raw_top as String).strip_edges()
	if mochi_msg == "<null>" or mochi_msg == "null":
		mochi_msg = ""
	if not mochi_msg.is_empty() and mochi_msg != _last_seen_mochi_utterance:
		_last_seen_mochi_utterance = mochi_msg
		_active_bubble_text = mochi_msg
		_active_bubble_actor_id = _selected_id
		_active_bubble_timer = 7.5
		_is_speech_pending = false
		_append_history(str(_selected_actor.get("name", _selected_id)), mochi_msg)

	_update_speech_bubble_position(active_bubble_screen_pos, has_bubble_pos)


func _sync_portraits() -> void:
	if _portrait_hbox == null:
		return
	var seen: Dictionary = {}
	for a in _actors:
		if not (a is Dictionary):
			continue
		var aid := str(a.get("id", ""))
		if aid.is_empty():
			continue
		seen[aid] = true
		if not _portrait_items.has(aid):
			var vbox := VBoxContainer.new()
			vbox.alignment = BoxContainer.ALIGNMENT_CENTER
			vbox.add_theme_constant_override("separation", 2)

			var btn := Button.new()
			btn.flat = true
			btn.custom_minimum_size = Vector2(48, 48)
			btn.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
			var target_id := aid
			btn.pressed.connect(func() -> void:
				creature_selected.emit(target_id)
			)
			var port := MochlingPortrait.new()
			port.set_anchors_preset(Control.PRESET_FULL_RECT)
			port.mouse_filter = Control.MOUSE_FILTER_IGNORE
			btn.add_child(port)
			vbox.add_child(btn)

			var lbl := Label.new()
			lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
			lbl.add_theme_font_size_override("font_size", 11)
			vbox.add_child(lbl)

			_portrait_hbox.add_child(vbox)
			_portrait_items[aid] = {"box": vbox, "portrait": port, "name_lbl": lbl}

		var item: Dictionary = _portrait_items[aid]
		var port_node: MochlingPortrait = item["portrait"]
		var lbl_node: Label = item["name_lbl"]
		port_node.configure_from_actor(a, aid == _selected_id, night_factor)
		lbl_node.text = BotanicalTheme.display_name_for(a, _actor_names)

	# Remove departed actors
	for existing_id in _portrait_items.keys():
		if not seen.has(existing_id):
			var box: Control = _portrait_items[existing_id]["box"]
			box.queue_free()
			_portrait_items.erase(existing_id)

	var count := _portrait_items.size()
	var strip_w := clampf(float(count) * 62.0, 128.0, 320.0)
	_portrait_scroll.custom_minimum_size = Vector2(strip_w, 72.0)
	if _pop_badge != null:
		_pop_badge.visible = count > 4
		_pop_badge.text = "(%d)" % count


func _refresh_creature_card() -> void:
	if _creature_card == null:
		return
	if _selected_actor.is_empty():
		_creature_card.visible = false
		return
	_creature_card.visible = true
	_card_portrait.configure_from_actor(_selected_actor, true, night_factor)
	var cname := BotanicalTheme.display_name_for(_selected_actor, _actor_names)
	_card_name_lbl.text = cname
	if _talk_target_lbl != null:
		_talk_target_lbl.text = "To %s:" % cname

	var st = _selected_actor.get("state", {})
	var st_dict: Dictionary = st if st is Dictionary else {}
	var lin = _selected_actor.get("lineage", {})
	var lin_dict: Dictionary = lin if lin is Dictionary else {}
	var stage := str(lin_dict.get("stage", _selected_actor.get("life_stage", _selected_actor.get("stage", "adult")))).capitalize()
	var gen := int(lin_dict.get("generation", _selected_actor.get("generation", 0)))
	var lineage := "Founder" if gen <= 0 else "Gen %d" % gen
	_card_stage_lbl.text = "%s · %s" % [stage, lineage]

	var body = st_dict.get("body", _selected_actor.get("body", {}))
	var energy := float(body.get("energy", _selected_actor.get("energy", 0.8))) if body is Dictionary else 0.8
	var hunger := float(body.get("hunger", _selected_actor.get("hunger", 0.2))) if body is Dictionary else 0.2
	var curiosity := float(body.get("curiosity", _selected_actor.get("curiosity", 0.5))) if body is Dictionary else 0.5
	_bar_energy.value = clampf(energy * 100.0, 0.0, 100.0)
	_bar_hunger.value = clampf((1.0 - hunger) * 100.0, 0.0, 100.0) # Satiety feels gentler than hunger
	_bar_curiosity.value = clampf(curiosity * 100.0, 0.0, 100.0)

	# Wire Feed button to authoritative backend care affordance, with a
	# nearby-food fallback so dropping a berry next to a Mochling makes Feed
	# clickable without a mouse-position catch-22.
	_current_feed_entity_id = ""
	_current_feed_pos = Vector2.ZERO
	_current_feed_needs_move = false
	var can_feed := false
	var feed_tip := "Place food near this Mochling, then click Feed (or press F6)"
	var care = _last_state.get("care", {})
	if care is Dictionary and care.get("actors") is Array:
		for crow in care["actors"]:
			if crow is Dictionary and str(crow.get("mochling_id", "")) == _selected_id:
				can_feed = bool(crow.get("can_feed", false))
				_current_feed_entity_id = str(crow.get("entity_id", "")).strip_edges()
				var reason := str(crow.get("reason", "")).strip_edges()
				var cue := str(crow.get("cue", "")).strip_edges()
				if can_feed:
					feed_tip = ("Hand-feed %s (F6)" % cue) if not cue.is_empty() else "Hand-feed nearby food (F6)"
				elif not reason.is_empty():
					feed_tip = reason
				break
	if not can_feed and not (energy >= 0.95 and hunger <= 0.05):
		var mpos_d = st_dict.get("position", _selected_actor.get("position", {}))
		if mpos_d is Dictionary and mpos_d.has("x") and mpos_d.has("y"):
			var mpos := Vector2(float(mpos_d["x"]), float(mpos_d["y"]))
			var best_dist: float = 999.0
			var best_eid: String = ""
			var best_fpos: Vector2 = Vector2.ZERO
			var best_cue: String = ""
			var ents = _last_state.get("entities", [])
			if ents is Array:
				for e in ents:
					if not (e is Dictionary):
						continue
					var eshape := str(e.get("shape", ""))
					var ecolor := str(e.get("color", ""))
					var is_food_cue := (
						(eshape == "circle" and ecolor == "red")
						or (eshape == "triangle" and ecolor == "green")
						or (eshape == "square" and ecolor == "yellow")
					)
					if not is_food_cue:
						continue
					var eplant = e.get("plant", null)
					if eplant is Dictionary and not bool(eplant.get("is_ripe", true)):
						continue
					var ep = e.get("position", {})
					if not (ep is Dictionary and ep.has("x") and ep.has("y")):
						continue
					var fpos := Vector2(float(ep["x"]), float(ep["y"]))
					var rad: float = float(e.get("size", 0.5)) * 0.7
					var dist: float = mpos.distance_to(fpos)
					if dist <= 1.05 + rad and dist < best_dist:
						best_dist = dist
						best_eid = str(e.get("id", "")).strip_edges()
						best_fpos = fpos
						best_cue = ("%s %s" % [ecolor, eshape]).strip_edges()
			if not best_eid.is_empty():
				can_feed = true
				_current_feed_entity_id = best_eid
				_current_feed_pos = (mpos + best_fpos) * 0.5
				_current_feed_needs_move = true
				feed_tip = ("Hand-feed nearby %s" % best_cue) if not best_cue.is_empty() else "Hand-feed nearby food"
	if _btn_card_feed != null:
		_btn_card_feed.disabled = not (can_feed and not _current_feed_entity_id.is_empty())
		_btn_card_feed.tooltip_text = BotanicalTheme.humanize_actor_ids(feed_tip, _actor_names)


func _update_speech_bubble_position(screen_pos: Vector2, has_pos: bool) -> void:
	if _speech_bubble == null:
		return
	if _active_bubble_timer <= 0.0 or _active_bubble_text.is_empty() or not has_pos:
		_speech_bubble.visible = false
		return
	_speech_bubble.visible = true
	_speech_bubble_lbl.text = _active_bubble_text
	var vp := get_viewport_rect().size
	var bsize := _speech_bubble.get_combined_minimum_size()
	bsize.x = clampf(bsize.x, 80.0, 260.0)
	var right_limit := vp.x - bsize.x - 16.0
	if _is_journal_open:
		right_limit = minf(right_limit, vp.x * 0.46 - bsize.x - 12.0)
	var bx := clampf(screen_pos.x - bsize.x * 0.5, 16.0, maxf(16.0, right_limit))
	var by := clampf(screen_pos.y - 96.0 - bsize.y, 56.0, maxf(56.0, vp.y - 160.0 - bsize.y))
	_speech_bubble.position = Vector2(bx, by)
	_speech_bubble.size = bsize


func _set_menu_popover(open: bool) -> void:
	_is_menu_open = open
	if _menu_popover != null:
		_menu_popover.visible = open
	if open:
		_set_speed_popover(false)


func _set_speed_popover(open: bool) -> void:
	_is_speed_open = open
	if _speed_popover != null:
		_speed_popover.visible = open
	if open:
		_set_menu_popover(false)


func _refresh_biome_styles() -> void:
	var tok := BotanicalTheme.tokens(night_factor)
	for i in range(_biome_buttons.size()):
		var b: Button = _biome_buttons[i]
		var active := (i == _active_biome_idx)
		b.add_theme_stylebox_override("normal", BotanicalTheme.make_pill_box(night_factor, active, 12, 10, 3))
		b.add_theme_stylebox_override("hover", BotanicalTheme.make_pill_box(night_factor, true, 12, 10, 3))
		b.add_theme_color_override("font_color", tok["text_primary"] if active else tok["text_secondary"])


func _refresh_top_right_icons() -> void:
	var tok := BotanicalTheme.tokens(night_factor)
	var stroke: Color = tok["text_primary"]
	var accent: Color = tok["accent_amber"]
	if _btn_time != null:
		var icon_name := "play" if _is_paused else ("moon" if night_factor > 0.5 else "sun")
		_btn_time.icon = BotanicalTheme.make_svg_icon(icon_name, accent if _is_paused else stroke, 20)
		_btn_time.icon_alignment = HORIZONTAL_ALIGNMENT_CENTER
	if _btn_journal != null:
		_btn_journal.icon = BotanicalTheme.make_svg_icon("journal", accent if _is_journal_open else stroke, 20)
		_btn_journal.icon_alignment = HORIZONTAL_ALIGNMENT_CENTER
		_btn_journal.add_theme_stylebox_override("normal", BotanicalTheme.make_pill_box(night_factor, _is_journal_open, 20, 8, 8))
	if _btn_menu != null:
		_btn_menu.icon = BotanicalTheme.make_svg_icon("menu", accent if _is_menu_open else stroke, 20)
		_btn_menu.icon_alignment = HORIZONTAL_ALIGNMENT_CENTER
	if _btn_talk_quick != null:
		_btn_talk_quick.icon = BotanicalTheme.make_svg_icon("talk", accent if _is_talk_open else stroke, 19)
		_btn_talk_quick.icon_alignment = HORIZONTAL_ALIGNMENT_CENTER
	if _btn_observe_quick != null:
		_btn_observe_quick.icon = BotanicalTheme.make_svg_icon("eye", stroke, 19)
		_btn_observe_quick.icon_alignment = HORIZONTAL_ALIGNMENT_CENTER


func apply_theme(nf: float, force: bool = false) -> void:
	var clamped := clampf(nf, 0.0, 1.0)
	if not force and absf(clamped - _applied_nf) < 0.02:
		return
	night_factor = clamped
	_applied_nf = clamped
	var tok := BotanicalTheme.tokens(night_factor)
	theme = BotanicalTheme.build_theme(night_factor)

	if _biome_pill != null:
		_biome_pill.add_theme_stylebox_override("panel", BotanicalTheme.make_pill_box(night_factor, false, 18, 8, 4))
	if _creature_card != null:
		_creature_card.add_theme_stylebox_override("panel", BotanicalTheme.make_card_box(night_factor, 14, 12, 10))
	if _talk_pill != null:
		_talk_pill.add_theme_stylebox_override("panel", BotanicalTheme.make_card_box(night_factor, 14, 12, 8))
	if _history_popover != null:
		_history_popover.add_theme_stylebox_override("panel", BotanicalTheme.make_panel_box(night_factor, 12, 1, 10, 8))
	if _speech_bubble != null:
		_speech_bubble.add_theme_stylebox_override("panel", BotanicalTheme.make_card_box(night_factor, 14, 12, 7))
	if _menu_popover != null:
		_menu_popover.add_theme_stylebox_override("panel", BotanicalTheme.make_panel_box(night_factor, 12, 1, 12, 10))
	if _pavilion_card != null:
		_pavilion_card.add_theme_stylebox_override("panel", BotanicalTheme.make_panel_box(night_factor, 14, 1, 16, 14))
	if _speed_popover != null:
		_speed_popover.add_theme_stylebox_override("panel", BotanicalTheme.make_pill_box(night_factor, false, 12, 6, 4))

	for b in [_btn_time, _btn_menu, _btn_talk_quick, _btn_observe_quick]:
		if b != null:
			b.add_theme_stylebox_override("normal", BotanicalTheme.make_pill_box(night_factor, false, 20, 8, 8))
			b.add_theme_stylebox_override("hover", BotanicalTheme.make_pill_box(night_factor, true, 20, 8, 8))

	if _bar_energy != null:
		_bar_energy.add_theme_stylebox_override("background", BotanicalTheme.make_bar_bg(night_factor))
		_bar_energy.add_theme_stylebox_override("fill", BotanicalTheme.make_bar_fill(tok["bar_energy"]))
	if _bar_hunger != null:
		_bar_hunger.add_theme_stylebox_override("background", BotanicalTheme.make_bar_bg(night_factor))
		_bar_hunger.add_theme_stylebox_override("fill", BotanicalTheme.make_bar_fill(tok["bar_hunger"]))
	if _bar_curiosity != null:
		_bar_curiosity.add_theme_stylebox_override("background", BotanicalTheme.make_bar_bg(night_factor))
		_bar_curiosity.add_theme_stylebox_override("fill", BotanicalTheme.make_bar_fill(tok["bar_curiosity"]))

	if _card_stage_lbl != null:
		_card_stage_lbl.add_theme_color_override("font_color", tok["text_secondary"])
	if _talk_target_lbl != null:
		_talk_target_lbl.add_theme_color_override("font_color", tok["text_secondary"])
	if _pop_badge != null:
		_pop_badge.add_theme_color_override("font_color", tok["text_secondary"])

	for item in _portrait_items.values():
		var port: MochlingPortrait = item["portrait"]
		port.night_factor = night_factor
		port.queue_redraw()
		var nl: Label = item["name_lbl"]
		nl.add_theme_color_override("font_color", tok["text_primary"])

	if _card_portrait != null:
		_card_portrait.night_factor = night_factor
		_card_portrait.queue_redraw()

	_refresh_biome_styles()
	_refresh_top_right_icons()


func _build_pavilion_card() -> void:
	_pavilion_card = PanelContainer.new()
	_pavilion_card.name = "MoonPavilionCard"
	_pavilion_card.visible = false
	_chrome_layer.add_child(_pavilion_card)

	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 8)
	_pavilion_card.add_child(vbox)

	var hdr := HBoxContainer.new()
	vbox.add_child(hdr)

	var title := Label.new()
	title.text = "Moon Pavilion · 花兒 & 小花兒"
	title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	title.add_theme_font_size_override("font_size", 15)
	hdr.add_child(title)

	var btn_close := Button.new()
	btn_close.text = "×"
	btn_close.custom_minimum_size = Vector2(26, 24)
	btn_close.pressed.connect(func() -> void: _pavilion_card.visible = false)
	hdr.add_child(btn_close)

	_pav_poem_lbl = Label.new()
	_pav_poem_lbl.text = "Click below to listen to Daughter (花兒) and Grand-Daughter (小花兒) by the lantern."
	_pav_poem_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_pav_poem_lbl.add_theme_font_size_override("font_size", 14)
	vbox.add_child(_pav_poem_lbl)

	_pav_chips_hbox = HBoxContainer.new()
	_pav_chips_hbox.add_theme_constant_override("separation", 5)
	vbox.add_child(_pav_chips_hbox)
	for spec in [
		{"label": "Moon (月)", "prompt": "~今夜的月"},
		{"label": "Breeze (風)", "prompt": "~春風又來"},
		{"label": "Blossom (花)", "prompt": "~花兒"},
		{"label": "Lotus (荷)", "prompt": "~荷香"},
	]:
		var b := Button.new()
		b.text = str(spec["label"])
		b.add_theme_font_size_override("font_size", 11)
		var p_str := str(spec["prompt"])
		b.pressed.connect(func() -> void:
			_pav_status_lbl.text = "Listening by the lantern…"
			daughter_recite_requested.emit(p_str)
		)
		_pav_chips_hbox.add_child(b)

	var act_row := HBoxContainer.new()
	act_row.add_theme_constant_override("separation", 8)
	vbox.add_child(act_row)

	_pav_recite_btn = Button.new()
	_pav_recite_btn.text = "Listen to a poetic exchange"
	_pav_recite_btn.pressed.connect(func() -> void:
		_pav_status_lbl.text = "Listening by the lantern…"
		daughter_recite_requested.emit("")
	)
	act_row.add_child(_pav_recite_btn)

	_pav_install_btn = Button.new()
	_pav_install_btn.text = "Invite Daughter (EIM-1 · 花兒 · 2.4 MB)"
	_pav_install_btn.tooltip_text = "Downloads OpenAI's EIM-1 Daughter (花兒) 491K-parameter Chinese poetry weights (2.4 MB) into ~/.local/share/mochlings/daughter/ (with automatic Hugging Face backup mirror; runs 100% locally offline thereafter)."
	_pav_install_btn.pressed.connect(func() -> void:
		_pav_install_btn.disabled = true
		_pav_status_lbl.text = "Inviting Daughter from OpenAI's sampler…"
		daughter_install_requested.emit()
	)
	act_row.add_child(_pav_install_btn)

	_pav_status_lbl = Label.new()
	_pav_status_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_pav_status_lbl.add_theme_font_size_override("font_size", 11)
	vbox.add_child(_pav_status_lbl)


func open_pavilion_card() -> void:
	if _pavilion_card == null:
		return
	_pavilion_card.visible = true
	_refresh_pavilion_card()
	_layout_bottom_controls()


func is_pavilion_card_open() -> bool:
	return _pavilion_card != null and _pavilion_card.visible


func update_daughter_state(d: Dictionary) -> void:
	if d.is_empty():
		return
	_daughter_installed = bool(d.get("installed", false))
	_granddaughter_installed = bool(d.get("granddaughter_installed", false))
	_daughter_mood = str(d.get("mood", "moon_calm"))
	var sp := str(d.get("speaker", "")).strip_edges()
	if not sp.is_empty():
		_daughter_speaker = sp
	var p := str(d.get("poem", "")).strip_edges()
	if not p.is_empty():
		_daughter_poem = p
		_daughter_poem_gloss = str(d.get("poem_gloss", "")).strip_edges()
	_daughter_reply_speaker = str(d.get("reply_speaker", "")).strip_edges()
	_daughter_reply_poem = str(d.get("reply_poem", "")).strip_edges()
	_daughter_reply_gloss = str(d.get("reply_gloss", "")).strip_edges()
	_daughter_trigger_actor = str(d.get("trigger_actor", "")).strip_edges()
	_refresh_pavilion_card()


func _speaker_label(raw: String) -> String:
	if raw == "小花兒":
		return "小花兒 (Grand-Daughter)"
	if raw == "花兒":
		return "花兒 (Daughter)"
	return raw


func _refresh_pavilion_card() -> void:
	if _pavilion_card == null:
		return
	var any_ready := _daughter_installed or _granddaughter_installed
	var mood_label := "Moon Calm · 月靜"
	if _daughter_mood == "warm_joy":
		mood_label = "Warm Joy · 花開"
	elif _daughter_mood == "longing_wind":
		mood_label = "Wistful Wind · 秋風"

	_pav_recite_btn.visible = any_ready
	_pav_chips_hbox.visible = any_ready
	_pav_install_btn.visible = not _daughter_installed
	if not _daughter_installed:
		_pav_install_btn.disabled = false
		_pav_install_btn.text = "Invite Daughter (EIM-1 · 花兒 · 2.4 MB)"

	if any_ready:
		if not _daughter_poem.is_empty():
			var body := "%s:\n%s" % [_speaker_label(_daughter_speaker), _daughter_poem]
			if not _daughter_poem_gloss.is_empty():
				body += "\n  ~ %s" % _daughter_poem_gloss
			if not _daughter_reply_poem.is_empty():
				body += "\n\n%s:\n%s" % [_speaker_label(_daughter_reply_speaker), _daughter_reply_poem]
				if not _daughter_reply_gloss.is_empty():
					body += "\n  ~ %s" % _daughter_reply_gloss
			_pav_poem_lbl.text = body
		else:
			_pav_poem_lbl.text = "Quiet by the lantern. Choose a motif or press Listen."
		var who_txt := "Daughter & Grand-Daughter conversing" if (_daughter_installed and _granddaughter_installed) else "Grand-Daughter reciting by the lantern"
		if not _daughter_trigger_actor.is_empty():
			who_txt = "Chime rang for %s!" % BotanicalTheme.humanize_actor_ids(_daughter_trigger_actor, _actor_names)
		_pav_status_lbl.text = "Mood: %s · %s (approx. literal gloss)" % [mood_label, who_txt]
	else:
		_pav_poem_lbl.text = "小花兒 holds her tiny brass chime, waiting for Daughter (花兒) to visit."
		_pav_status_lbl.text = "Weights are not bundled. Click Invite Daughter to download the 2.4 MB weights to ~/.local/share/mochlings/daughter/."
