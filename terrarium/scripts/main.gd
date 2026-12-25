extends Node

# Main orchestrator connecting Godot frontend nodes with the local TCP server

@onready var network_client = $NetworkClient
@onready var terrarium_view = $TerrariumView
@onready var ui_controller = $UIController
@onready var debug_overlay = $DebugOverlay
@onready var memory_viewer = $MemoryViewer
@onready var learning_plane_panel = $LearningPlanePanel
# Null-safe: stub test harnesses build main.gd without the full scene tree.
@onready var sound_manager = get_node_or_null("SoundManager")

var _care_card: Control = null
var _family_ui: Control = null
var _family_tree_panel: Control = null
var _birth_reveal_card: Control = null
var _birth_reveal_seen_events: Dictionary = {}
var _birth_reveal_baselined: bool = false
var _save_slots_panel: Control = null
var _modal_layer: CanvasLayer = null
var _save_toast_label: Label = null
var _save_toast_timer: float = 0.0
var _collection_control: Control = null
var _hand_feed_control: Control = null
var _creature_selector: Control = null
var _lab_notebook_panel: Control = null
var _control_lab_panel: Control = null
var _device_overlay: Node2D = null
var _device_toolbar: Control = null
const BotanicalThemeScript = preload("res://scripts/ui/botanical_theme.gd")
const BotanicalHudScript = preload("res://scripts/ui/botanical_hud.gd")
const FieldJournalScript = preload("res://scripts/ui/field_journal.gd")
var _botanical_hud: Control = null
var _field_journal: Control = null
var _botanical_ui_enabled: bool = true
var _last_unified_theme_nf: float = -1.0
var _last_unified_vis_sig: int = -1
# WS-D causal construction commands: world-level edits that must never get a
# mochling_id injected and whose ACKs feed the Build toolbar status line.
const DEVICE_COMMANDS := [
	"place_device", "move_device", "remove_device", "connect_devices",
	"disconnect_devices", "test_device", "load_device_preset", "clear_devices",
]
var _inspector_toggle: Button = null
var _inspector_collapsed: bool = false
var _selected_mochling_id: String = ""
var _last_received_world_state: Dictionary = {}
var _last_inspected_id: String = ""
var _next_player_seq: int = 1
var _rename_dialog: ConfirmationDialog
var _name_input: LineEdit
var _rename_actor_id: String = ""
var _rename_error: AcceptDialog
# Cozy foley trackers: per-actor authoritative counters read from world-state
# deltas. Presentation only -- nothing here feeds back into the simulation.
var _audio_world_id: String = "__uninitialized__"
var _audio_timeline_epoch: int = -1
var _audio_actors_baselined: bool = false
var _audio_actor_action_seq: Dictionary = {}
var _audio_actor_memory_count: Dictionary = {}
var _audio_known_actor_ids: Dictionary = {}


func _ready() -> void:
	_setup_creature_selector()
	if not _botanical_ui_enabled:
		_setup_care_card()
		_setup_family_ui()
		_setup_hand_feed_control()
		_setup_inspector_toggle()
	_setup_save_slots_and_birth_reveal()
	_setup_rename_dialog()
	_setup_family_tree_panel()
	_setup_lab_notebook()
	_setup_control_lab()
	_setup_devices()
	_setup_botanical_ui()
	# Network signals
	network_client.connected.connect(_on_network_connected)
	network_client.disconnected.connect(_on_network_disconnected)
	network_client.world_state_updated.connect(_on_world_state_updated)
	network_client.player_ack_received.connect(_on_player_ack_received)

	# UI signals
	ui_controller.command_requested.connect(_send_command)
	ui_controller.toggle_debug_requested.connect(_on_toggle_debug)
	ui_controller.toggle_memory_requested.connect(_on_toggle_memory)
	ui_controller.toggle_learning_requested.connect(_on_toggle_learning)
	# Panels can also be toggled by their own F1/F2 handling; follow their real visibility.
	if debug_overlay and debug_overlay.has_signal("overlay_toggled"):
		debug_overlay.overlay_toggled.connect(func(_active: bool) -> void: _sync_mode_buttons())
	if memory_viewer and memory_viewer.has_signal("viewer_toggled"):
		memory_viewer.viewer_toggled.connect(func(_active: bool) -> void: _sync_mode_buttons())
	if learning_plane_panel and learning_plane_panel.has_signal("plane_toggled"):
		learning_plane_panel.plane_toggled.connect(func(_active: bool) -> void: _sync_mode_buttons())

	if debug_overlay and debug_overlay.has_signal("overlay_toggled"):
		debug_overlay.overlay_toggled.connect(func(active: bool):
			if terrarium_view and terrarium_view.has_method("set_science_mode"):
				terrarium_view.set_science_mode(active)
			ui_controller.set_science_mode(active)
		)

	# Terrarium interaction signals
	terrarium_view.command_requested.connect(_send_command)

	# Lab notebook: typed commands go through the same sequenced path; Inspect
	# Why only opens the assembled ExplanationCard, never authors claims.
	if _lab_notebook_panel:
		_lab_notebook_panel.command_requested.connect(_send_command)
		_lab_notebook_panel.inspect_why_requested.connect(_on_inspect_why_requested)
		if _lab_notebook_panel.has_signal("close_requested"):
			_lab_notebook_panel.close_requested.connect(_on_toggle_notebook)
	if ui_controller and ui_controller.has_signal("toggle_notebook_requested"):
		ui_controller.toggle_notebook_requested.connect(_on_toggle_notebook)

	# Control Lab: typed commands go through the same sequenced _send_command path.
	if _control_lab_panel:
		_control_lab_panel.command_requested.connect(_send_command)
		if _control_lab_panel.has_signal("close_requested"):
			_control_lab_panel.close_requested.connect(_on_toggle_control_lab)
	if ui_controller and ui_controller.has_signal("toggle_control_lab_requested"):
		ui_controller.toggle_control_lab_requested.connect(_on_toggle_control_lab)

	# Cozy foley: mute toggle reaches the SoundManager through main.gd so the
	# button state always mirrors the single authoritative mute flag.
	if ui_controller and ui_controller.has_signal("toggle_mute_requested"):
		ui_controller.toggle_mute_requested.connect(_on_toggle_mute_requested)
	_sync_mute_button()

	# Build (B): the causal construction sandbox is strictly opt-in.
	if ui_controller and ui_controller.has_signal("toggle_build_requested"):
		ui_controller.toggle_build_requested.connect(_on_toggle_build)

	# Keep UIController (TopBar, ConversationBar, TalkChips, BtnTalkToggle, HelpPanel)
	# above every inspector overlay in both draw and hit-test order. UIController itself
	# uses MOUSE_FILTER_IGNORE so it only captures input on its own visible controls,
	# guaranteeing open Science / Memory / Learning / Control Lab panels never block chat.
	if ui_controller:
		if ui_controller is CanvasItem:
			ui_controller.z_index = 4
		move_child(ui_controller, get_child_count() - 1)


func _send_command(cmd: Dictionary) -> void:
	var raw_seq = cmd.get("player_seq", null)
	var seq: int = 0
	if raw_seq is int and not (raw_seq is bool) and raw_seq > 0:
		seq = raw_seq
		if seq >= _next_player_seq:
			_next_player_seq = seq + 1
	else:
		if terrarium_view and "player_seq" in terrarium_view:
			var view_seq := int(terrarium_view.player_seq)
			if view_seq >= _next_player_seq:
				_next_player_seq = view_seq + 1
		seq = _next_player_seq
		_next_player_seq += 1
		cmd["player_seq"] = seq
		_sync_view_seq()

	# Actor-targeted commands may default mochling_id to the selected actor.
	# World-level commands (pause/resume, spawn_object/spawn_entity, move_hand,
	# move_pointer, capture_experiment_snapshot, restore_experiment_snapshot,
	# guide_to_nest without an explicit id, pair_mochlings, ...) must NEVER get
	# a mochling_id injected here, so they are deliberately absent from this list.
	if str(cmd.get("command", "")) in ["say", "touch", "touch_mochling", "release_touch", "step",
			"hand_feed", "set_body_state", "restore_body_baseline", "set_steering", "preview_control_lab"]:
		if not cmd.has("mochling_id") and not _selected_mochling_id.is_empty():
			cmd["mochling_id"] = _selected_mochling_id

	if str(cmd.get("command", "")) == "say":
		if ui_controller and ui_controller.has_method("notify_say_sent"):
			ui_controller.notify_say_sent(seq, str(cmd.get("text", "")))

	# Cozy foley for caretaker hand actions: played when the command is sent,
	# because the hand gesture itself is the tactile event the player hears.
	_play_caretaker_command_foley(str(cmd.get("command", "")), cmd)

	network_client.send_command(cmd)


func _play_caretaker_command_foley(command: String, cmd: Dictionary) -> void:
	if sound_manager == null or command.is_empty():
		return
	match command:
		"end_grab", "spawn_object", "spawn_entity":
			sound_manager.play_drop_object()
		"touch", "touch_mochling":
			# Petting starts the purr; releasing touch is silent by design.
			if bool(cmd.get("is_touching", true)):
				sound_manager.play_pet()


func _setup_creature_selector() -> void:
	if ui_controller:
		var hbox = ui_controller.get_node_or_null("TopBar/HBox")
		if hbox:
			var selector_script = load("res://scripts/creature_selector.gd")
			if selector_script:
				_creature_selector = selector_script.new()
				_creature_selector.name = "CreatureSelector"
				# Place before StatusLabel so it occupies free top toolbar space
				var status_lbl = hbox.get_node_or_null("StatusLabel")
				if status_lbl:
					hbox.add_child(_creature_selector)
					hbox.move_child(_creature_selector, status_lbl.get_index())
				else:
					hbox.add_child(_creature_selector)
				_creature_selector.creature_selected.connect(_on_creature_selected)


func _setup_care_card() -> void:
	var care_card_script = load("res://scripts/care_card.gd")
	if care_card_script:
		_care_card = care_card_script.new()
		add_child(_care_card)
		_care_card.position = Vector2(16, 40)
		_care_card.size = Vector2(280, 160)
		_care_card.visible = true
		_care_card.rename_requested.connect(_open_rename_dialog)


func _setup_rename_dialog() -> void:
	_rename_dialog = ConfirmationDialog.new()
	_rename_dialog.title = "Name your Mochling"
	_rename_dialog.ok_button_text = "Save name"
	add_child(_rename_dialog)
	_name_input = LineEdit.new()
	_name_input.max_length = 24
	_name_input.placeholder_text = "A name, up to 24 letters"
	_name_input.custom_minimum_size = Vector2(340, 36)
	_rename_dialog.add_child(_name_input)
	_name_input.text_submitted.connect(func(_text: String): _submit_rename(); _rename_dialog.hide())
	_rename_dialog.confirmed.connect(_submit_rename)
	_rename_error = AcceptDialog.new()
	_rename_error.title = "Name could not be saved"
	add_child(_rename_error)


func _open_rename_dialog(actor_id: String, current_name: String) -> void:
	_rename_actor_id = actor_id
	_name_input.text = current_name
	_rename_dialog.popup_centered()
	_name_input.grab_focus()
	_name_input.select_all()


func _submit_rename() -> void:
	_send_command({"command": "rename_mochling", "mochling_id": _rename_actor_id,
		"name": _name_input.text.strip_edges()})


func _setup_family_ui() -> void:
	var family_ui_script = load("res://scripts/family_ui.gd")
	if family_ui_script:
		_family_ui = family_ui_script.new()
		add_child(_family_ui)
		_family_ui.position = Vector2(16, 210)
		_family_ui.size = Vector2(280, 220)
		_family_ui.visible = true
		_family_ui.pair_mochlings_requested.connect(_on_pair_mochlings_requested)
		_family_ui.guide_to_nest_requested.connect(_on_guide_to_nest_requested)
		if _family_ui.has_signal("open_family_tree_requested"):
			_family_ui.open_family_tree_requested.connect(_on_toggle_family_tree)
		if _family_ui.has_signal("set_max_creatures_requested"):
			_family_ui.set_max_creatures_requested.connect(func(cap: int) -> void:
				_send_command({"command": "set_max_creatures", "max_creatures": cap})
			)
		_collection_control = load("res://scripts/collection_control.gd").new()
		_family_ui.get_node("VBox").add_child(_collection_control)
		_collection_control.command_requested.connect(_send_command)


func _setup_save_slots_and_birth_reveal() -> void:
	_modal_layer = CanvasLayer.new()
	_modal_layer.name = "ModalOverlayLayer"
	_modal_layer.layer = 60
	add_child(_modal_layer)
	var birth_card_script = load("res://scripts/birth_reveal_card.gd")
	if birth_card_script:
		_birth_reveal_card = birth_card_script.new()
		_modal_layer.add_child(_birth_reveal_card)
		_birth_reveal_card.select_newborn_requested.connect(func(cid: String) -> void:
			if _creature_selector and _creature_selector.has_method("select_creature"):
				_creature_selector.select_creature(cid)
			else:
				_on_creature_selected(cid)
		)
	var save_slots_script = load("res://scripts/save_slots_panel.gd")
	if save_slots_script:
		_save_slots_panel = save_slots_script.new()
		_modal_layer.add_child(_save_slots_panel)
		_save_slots_panel.refresh_requested.connect(func() -> void:
			_send_command({"command": "list_saves"})
		)
		_save_slots_panel.save_slot_requested.connect(func(fp: String, _slot: int) -> void:
			_send_command({"command": "save_world", "filepath": fp})
		)
		_save_slots_panel.load_slot_requested.connect(func(fp: String, _slot: int) -> void:
			if ui_controller and ui_controller.has_method("reset_speech_pending"):
				ui_controller.reset_speech_pending()
			_send_command({"command": "load_world", "filepath": fp})
		)
	if ui_controller and ui_controller.has_signal("save_slots_requested"):
		ui_controller.save_slots_requested.connect(func(mode: String) -> void:
			if _save_slots_panel and _save_slots_panel.has_method("open_for_mode"):
				_save_slots_panel.open_for_mode(mode)
		)
	_save_toast_label = Label.new()
	_save_toast_label.name = "SaveToastLabel"
	_save_toast_label.visible = false
	_save_toast_label.add_theme_font_size_override("font_size", 12)
	_save_toast_label.add_theme_color_override("font_color", Color("#F0E6D2"))
	var toast_style := StyleBoxFlat.new()
	toast_style.bg_color = Color(0.11, 0.16, 0.12, 0.92)
	toast_style.border_color = Color("#6F8A59")
	toast_style.set_border_width_all(1)
	toast_style.set_corner_radius_all(6)
	toast_style.content_margin_left = 12
	toast_style.content_margin_right = 12
	toast_style.content_margin_top = 5
	toast_style.content_margin_bottom = 5
	_save_toast_label.add_theme_stylebox_override("normal", toast_style)
	_modal_layer.add_child(_save_toast_label)


func _setup_family_tree_panel() -> void:
	var panel_script = load("res://scripts/family_tree_panel.gd")
	if panel_script:
		_family_tree_panel = panel_script.new()
		_family_tree_panel.z_index = 2
		add_child(_family_tree_panel)
		_family_tree_panel.select_actor_requested.connect(func(mid: String) -> void:
			if _creature_selector and _creature_selector.has_method("select_creature"):
				_creature_selector.select_creature(mid)
			else:
				_on_creature_selected(mid)
		)
		_family_tree_panel.restore_actor_requested.connect(func(mid: String) -> void:
			_send_command({"command": "restore_mochling", "mochling_id": mid})
		)


func _on_toggle_family_tree() -> void:
	if _family_tree_panel == null:
		return
	if _family_tree_panel.visible:
		_family_tree_panel.visible = false
	else:
		if _family_tree_panel.has_method("open_panel"):
			_family_tree_panel.open_panel("tree")


func _setup_hand_feed_control() -> void:
	var hand_feed_script = load("res://scripts/hand_feed_control.gd")
	if hand_feed_script:
		_hand_feed_control = hand_feed_script.new()
		add_child(_hand_feed_control)
		var y_below: float = 472.0
		if _family_ui:
			y_below = maxf(y_below, _family_ui.position.y + _family_ui.get_combined_minimum_size().y + 8.0)
		_hand_feed_control.position = Vector2(16, y_below)
		_hand_feed_control.size = Vector2(280, 110)
		_hand_feed_control.visible = false
		_hand_feed_control.hand_feed_requested.connect(_on_hand_feed_requested)


var _last_notebook_avoid_sig: String = ""


func _setup_lab_notebook() -> void:
	var notebook_script = load("res://scripts/lab_notebook_panel.gd")
	if notebook_script:
		_lab_notebook_panel = notebook_script.new()
		_lab_notebook_panel.z_index = 2
		add_child(_lab_notebook_panel)
		_lab_notebook_panel.visible = false
		_update_lab_notebook_layout(true)


var _last_clab_avoid_sig: String = ""


func _setup_control_lab() -> void:
	var lab_script = load("res://scripts/control_lab_panel.gd")
	if lab_script:
		_control_lab_panel = lab_script.new()
		_control_lab_panel.z_index = 2
		add_child(_control_lab_panel)
		_control_lab_panel.visible = false
		_update_control_lab_layout(true)


func _on_toggle_control_lab() -> void:
	if _control_lab_panel:
		_control_lab_panel.visible = not _control_lab_panel.visible
		if _control_lab_panel.visible:
			_update_control_lab_layout(true)
		if ui_controller and ui_controller.has_method("set_control_lab_active"):
			ui_controller.set_control_lab_active(_control_lab_panel.visible)


# WS-D: world-space device overlay (renders the authoritative device graph at
# z_index 1, below ShelfOverlay and UIController) plus the opt-in Build (B)
# toolbar. Both start out of the way; the toolbar only appears on request.
func _setup_devices() -> void:
	var overlay_script = load("res://scripts/device_overlay.gd")
	if overlay_script:
		_device_overlay = overlay_script.new()
		_device_overlay.name = "DeviceOverlay"
		_device_overlay.z_index = 1
		terrarium_view.add_child(_device_overlay)
		_device_overlay.command_requested.connect(_send_command)
		_device_overlay.status_message.connect(_on_device_status_message)
	var toolbar_script = load("res://scripts/device_toolbar.gd")
	if toolbar_script:
		_device_toolbar = toolbar_script.new()
		_device_toolbar.name = "DeviceToolbar"
		_device_toolbar.z_index = 3
		add_child(_device_toolbar)
		_device_toolbar.visible = false
		_device_toolbar.command_requested.connect(_send_command)
		_device_toolbar.tool_selected.connect(_on_device_tool_selected)
		_device_toolbar.close_requested.connect(_on_toggle_build)


func _on_toggle_build() -> void:
	var active := not (_device_toolbar != null and _device_toolbar.visible)
	if _device_toolbar:
		if _device_toolbar.has_method("set_active"):
			_device_toolbar.set_active(active)
		else:
			_device_toolbar.visible = active
	if _device_overlay and _device_overlay.has_method("set_build_active"):
		_device_overlay.set_build_active(active)
	if ui_controller and ui_controller.has_method("set_build_active"):
		ui_controller.set_build_active(active)


func _on_device_tool_selected(tool: String) -> void:
	if _device_overlay and _device_overlay.has_method("set_tool"):
		_device_overlay.set_tool(tool)


func _on_device_status_message(message: String) -> void:
	if _device_toolbar and _device_toolbar.has_method("show_hint"):
		_device_toolbar.show_hint(message)


func _collect_control_lab_avoid_rects() -> Array:
	var rects: Array = []
	if terrarium_view:
		if "shelf_origin" in terrarium_view and "shelf_size" in terrarium_view:
			rects.append(Rect2(terrarium_view.shelf_origin, terrarium_view.shelf_size))
		var gp = terrarium_view.get("garden_panel")
		if gp is Control and gp.visible:
			rects.append(gp.get_global_rect())
	for ctrl in [debug_overlay, memory_viewer, learning_plane_panel, _lab_notebook_panel,
			_care_card, _family_ui, _hand_feed_control, _inspector_toggle]:
		if ctrl is Control and ctrl.visible:
			rects.append(ctrl.get_global_rect())
	if ui_controller:
		# The Talk/Ask bar and its chip/fact strip are anchored along the bottom;
		# the Control Lab must never cover the strip they occupy when toggled on.
		for ui_node in [
			ui_controller.get("bar_conversation"),
			ui_controller.get("_talk_chips"),
			ui_controller.get("_talk_fact_banner"),
		]:
			if ui_node is Control:
				rects.append(ui_node.get_global_rect())
		var talk_btn = ui_controller.get("btn_talk_toggle")
		if talk_btn is Control and talk_btn.visible:
			rects.append(talk_btn.get_global_rect())
	return rects


func _update_control_lab_layout(force: bool = false) -> void:
	if _control_lab_panel == null or not _control_lab_panel.has_method("set_avoid_rects"):
		return
	if not force and not _control_lab_panel.visible:
		return
	var rects := _collect_control_lab_avoid_rects()
	var sig := ""
	for r in rects:
		if r is Rect2:
			var rr := r as Rect2
			sig += "%d,%d,%d,%d;" % [int(rr.position.x), int(rr.position.y), int(rr.size.x), int(rr.size.y)]
	if force or sig != _last_clab_avoid_sig:
		_last_clab_avoid_sig = sig
		_control_lab_panel.set_avoid_rects(rects)


func _setup_inspector_toggle() -> void:
	_inspector_toggle = Button.new()
	_inspector_toggle.name = "InspectorToggle"
	_inspector_toggle.text = "<< Inspector"
	_inspector_toggle.tooltip_text = "Collapse or expand the left inspector sidebar."
	# Anchor cleanly at bottom-left beside Talk (T) so it never overlaps the creature HUD card.
	_inspector_toggle.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	_inspector_toggle.offset_left = 92.0
	_inspector_toggle.offset_top = -34.0
	_inspector_toggle.offset_right = 190.0
	_inspector_toggle.offset_bottom = -8.0
	_inspector_toggle.add_theme_font_size_override("font_size", 11)
	_inspector_toggle.add_theme_color_override("font_color", Color("#E8E2D2"))
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color("#2A302B")
	sb.border_color = Color("#4A5648")
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(4)
	_inspector_toggle.add_theme_stylebox_override("normal", sb)
	var sb_hover := sb.duplicate() as StyleBoxFlat
	sb_hover.border_color = Color("#2A9D8F")
	_inspector_toggle.add_theme_stylebox_override("hover", sb_hover)
	_inspector_toggle.pressed.connect(_on_inspector_toggle_pressed)
	add_child(_inspector_toggle)
	_inspector_toggle.z_index = 3


func _on_inspector_toggle_pressed() -> void:
	_inspector_collapsed = not _inspector_collapsed
	_inspector_toggle.text = ">> Inspector" if _inspector_collapsed else "<< Inspector"
	_sync_mode_buttons()


func _on_toggle_notebook() -> void:
	if _lab_notebook_panel:
		_lab_notebook_panel.visible = not _lab_notebook_panel.visible
		if _lab_notebook_panel.visible:
			_update_lab_notebook_layout(true)
		if ui_controller and ui_controller.has_method("set_notebook_active"):
			ui_controller.set_notebook_active(_lab_notebook_panel.visible)


func _collect_notebook_avoid_rects() -> Array:
	var rects: Array = []
	if terrarium_view:
		if "shelf_origin" in terrarium_view and "shelf_size" in terrarium_view:
			rects.append(Rect2(terrarium_view.shelf_origin, terrarium_view.shelf_size))
		var gp = terrarium_view.get("garden_panel")
		if gp is Control and gp.visible:
			rects.append(gp.get_global_rect())
	for ctrl in [debug_overlay, memory_viewer, learning_plane_panel, _control_lab_panel, _care_card, _family_ui, _hand_feed_control, _inspector_toggle]:
		if ctrl is Control and ctrl.visible:
			rects.append(ctrl.get_global_rect())
	if ui_controller:
		for ui_node in [
			ui_controller.get("bar_conversation"),
			ui_controller.get("_talk_chips"),
			ui_controller.get("_talk_fact_banner"),
			ui_controller.get("btn_talk_toggle"),
		]:
			if ui_node is Control and ui_node.visible:
				rects.append(ui_node.get_global_rect())
	return rects


func _update_lab_notebook_layout(force: bool = false) -> void:
	if _lab_notebook_panel == null or not _lab_notebook_panel.has_method("set_avoid_rects"):
		return
	if not force and not _lab_notebook_panel.visible:
		return
	var rects := _collect_notebook_avoid_rects()
	var sig := ""
	for r in rects:
		if r is Rect2:
			var rr := r as Rect2
			sig += "%d,%d,%d,%d;" % [int(rr.position.x), int(rr.position.y), int(rr.size.x), int(rr.size.y)]
	if force or sig != _last_notebook_avoid_sig:
		_last_notebook_avoid_sig = sig
		_lab_notebook_panel.set_avoid_rects(rects)


func _on_inspect_why_requested() -> void:
	if terrarium_view and terrarium_view.has_method("open_explanation_card"):
		terrarium_view.open_explanation_card()


func _on_hand_feed_requested(mochling_id: String, entity_id: String) -> void:
	var cmd: Dictionary = {
		"command": "hand_feed",
		"mochling_id": mochling_id,
		"entity_id": entity_id
	}
	_send_command(cmd)


func _process(_delta: float) -> void:
	# Panels grow to fit real content after container layout.
	var care_bottom: float = 200.0
	if _care_card and _care_card.visible:
		care_bottom = _care_card.position.y + _care_card.size.y

	if _family_ui and _family_ui.visible:
		_family_ui.position.y = care_bottom + 10.0

	if _hand_feed_control and _hand_feed_control.visible:
		var bottom: float = care_bottom
		if _family_ui and _family_ui.visible:
			bottom = _family_ui.position.y + _family_ui.size.y
		_hand_feed_control.position.y = bottom + 10.0

	if _lab_notebook_panel and _lab_notebook_panel.visible:
		_update_lab_notebook_layout(false)

	if _control_lab_panel and _control_lab_panel.visible:
		_update_control_lab_layout(false)

	if _birth_reveal_card and _birth_reveal_card.visible:
		var vp := get_viewport().get_visible_rect().size
		_birth_reveal_card.position = Vector2(maxf(310.0, (vp.x - _birth_reveal_card.size.x) * 0.5), 40.0)

	if _family_tree_panel and _family_tree_panel.visible:
		var vp_ft := get_viewport().get_visible_rect().size
		_family_tree_panel.position = Vector2((vp_ft.x - _family_tree_panel.size.x) * 0.5, (vp_ft.y - _family_tree_panel.size.y) * 0.5)

	if _save_slots_panel and _save_slots_panel.visible:
		var vp_s := get_viewport().get_visible_rect().size
		_save_slots_panel.position = Vector2((vp_s.x - _save_slots_panel.size.x) * 0.5, (vp_s.y - _save_slots_panel.size.y) * 0.45)

	if _save_toast_timer > 0.0:
		_save_toast_timer = maxf(0.0, _save_toast_timer - _delta)
		if _save_toast_label:
			_save_toast_label.visible = _save_toast_timer > 0.0
			var vp_t := get_viewport().get_visible_rect().size
			_save_toast_label.position = Vector2((vp_t.x - _save_toast_label.size.x) * 0.5, 36.0)

	if terrarium_view and ui_controller and terrarium_view.has_method("set_speech_pending_for_actor"):
		terrarium_view.set_speech_pending_for_actor(_selected_mochling_id, bool(ui_controller.get("_is_speech_pending")))

	if _botanical_ui_enabled and terrarium_view:
		var nf: float = terrarium_view.get_night_factor() if terrarium_view.has_method("get_night_factor") else 0.0
		if _botanical_hud:
			_botanical_hud.apply_theme(nf)
			var is_multi: bool = terrarium_view.has_method("_is_biome_dressed_world") and terrarium_view._is_biome_dressed_world()
			var b_idx: int = terrarium_view.get_active_biome_index() if terrarium_view.has_method("get_active_biome_index") else 0
			_botanical_hud.set_multi_biome_enabled(is_multi, b_idx)
			var paused_flag: bool = bool(ui_controller.is_paused) if ui_controller else false
			var spd: float = float(ui_controller.speed_multiplier) if ui_controller else 1.0
			var muted_flag: bool = sound_manager.is_muted() if (sound_manager and sound_manager.has_method("is_muted")) else false
			var following_flag: bool = (str(terrarium_view.camera_mode) == "follow")
			_botanical_hud.set_sim_state(paused_flag, spd, muted_flag, following_flag)
		if _field_journal:
			_field_journal.apply_theme(nf)
		_sync_unified_windows_theme(nf)


func _on_pair_mochlings_requested(parent_a: String, parent_b: String) -> void:
	# Pair mochlings command: exact schema {command: "pair_mochlings", parent_a: ..., parent_b: ...}
	# main adds player_seq via _send_command.
	# DO NOT inject mochling_id or client-supplied traits/body/memory/seed!
	var cmd: Dictionary = {
		"command": "pair_mochlings",
		"parent_a": parent_a,
		"parent_b": parent_b
	}
	_send_command(cmd)


func _on_guide_to_nest_requested() -> void:
	# Honest player caretaker assistance: guide adult founders toward the nest.
	var cmd: Dictionary = {
		"command": "guide_to_nest"
	}
	_send_command(cmd)


func _on_creature_selected(mochling_id: String) -> void:
	_selected_mochling_id = mochling_id
	if terrarium_view and terrarium_view.has_method("set_selected_mochling_id"):
		terrarium_view.set_selected_mochling_id(mochling_id)
	# Immediately refresh inspector panels without waiting for next network snapshot
	if not _last_received_world_state.is_empty():
		_refresh_inspector_projections(_last_received_world_state)


func _on_network_connected() -> void:
	ui_controller.set_connection_status(true)


func _on_network_disconnected() -> void:
	ui_controller.set_connection_status(false)
	terrarium_view.clear_local_interactions()
	if terrarium_view.has_method("reset_presentation_sync"):
		terrarium_view.reset_presentation_sync()
	# The next world push may be a different timeline; rebaseline the foley
	# trackers so reconnecting never replays stale counters as sounds.
	_reset_audio_trackers()


func _on_world_state_updated(state: Dictionary) -> void:
	_last_received_world_state = state.duplicate(true)
	var state_seq := int(state.get("last_applied_player_seq", 0))
	if state_seq >= _next_player_seq:
		_next_player_seq = state_seq + 1

	# Update selector if protocol 1.5 mochlings array is present
	if state.has("mochlings"):
		var raw_list = state.get("mochlings")
		if raw_list is Array:
			if _creature_selector:
				_creature_selector.update_creatures(raw_list, _selected_mochling_id)
				_selected_mochling_id = _creature_selector.get_selected_id()
			elif not raw_list.is_empty():
				var found_match := false
				for item in raw_list:
					if item is Dictionary and str(item.get("id", "")) == _selected_mochling_id:
						found_match = true
						break
				if not found_match:
					_selected_mochling_id = str(raw_list[0].get("id", ""))
			else:
				_selected_mochling_id = ""
	else:
		_selected_mochling_id = ""
		if _creature_selector:
			_creature_selector.update_creatures([])

	if terrarium_view and terrarium_view.has_method("set_selected_mochling_id"):
		terrarium_view.set_selected_mochling_id(_selected_mochling_id)

	terrarium_view.update_world_state(state)
	_sync_view_seq()
	# WS-D: forward the player-visible device graph view to the world overlay
	# and the Build toolbar (world state only; never a neural input).
	var devices_view = state.get("devices", null)
	if _device_overlay and _device_overlay.has_method("update_devices_state"):
		_device_overlay.update_devices_state(devices_view)
	if _device_toolbar and _device_toolbar.has_method("update_devices_state"):
		_device_toolbar.update_devices_state(devices_view)
	_refresh_inspector_projections(state)
	_sync_botanical_ui(state)
	_process_audio_events(state)
	# Panels can also be toggled by F1/F2 inside the panel nodes, so state is re-read each push.
	_sync_mode_buttons()


# --- Cozy foley: authoritative world-state delta triggers ------------------
#
# Every foley cue comes from real backend state deltas, never speculative
# guesses: an action_event_seq increment names the executed verb, a
# memory_bank_count increase names a newly formed engram, and a new actor ID
# names a birth. Per-actor counters reset on world_id / timeline_epoch change,
# so world reset, load, or snapshot restore never fires spurious sounds.


func _process_audio_events(state: Dictionary) -> void:
	if sound_manager == null:
		return
	var world_id := str(state.get("world_id", ""))
	var epoch := int(state.get("timeline_epoch", 0))
	if world_id != _audio_world_id or epoch != _audio_timeline_epoch:
		_audio_world_id = world_id
		_audio_timeline_epoch = epoch
		_reset_audio_trackers()
	var actors := _collect_audio_actor_states(state)
	if actors.is_empty():
		return
	if not _audio_actors_baselined:
		# First frame of a timeline is the baseline: record counters silently.
		for entry in actors:
			var base_id: String = entry["id"]
			var base_state: Dictionary = entry["state"]
			_audio_actor_action_seq[base_id] = int(base_state.get("action_event_seq", 0))
			_audio_actor_memory_count[base_id] = int(base_state.get("memory_bank_count", 0))
			_audio_known_actor_ids[base_id] = true
		_audio_actors_baselined = true
		return
	for entry in actors:
		var actor_id: String = entry["id"]
		var st: Dictionary = entry["state"]
		var seq := int(st.get("action_event_seq", 0))
		var prev_seq: int = int(_audio_actor_action_seq.get(actor_id, seq))
		if seq > prev_seq:
			var executed = st.get("executed_action")
			var verb := str(executed.get("verb", "")) if executed is Dictionary else ""
			var status := str(st.get("action_status", ""))
			if verb == "eat" and status == "success":
				var taste := str(st.get("taste_outcome", ""))
				if taste.is_empty() and executed is Dictionary:
					taste = str(executed.get("taste_outcome", ""))
				if taste == "tart":
					sound_manager.play_tart()
				else:
					sound_manager.play_eat()
			elif verb == "push" and status == "success":
				sound_manager.play_push_toy()
		_audio_actor_action_seq[actor_id] = seq
		var mem := int(st.get("memory_bank_count", 0))
		var prev_mem: int = int(_audio_actor_memory_count.get(actor_id, mem))
		if mem > prev_mem:
			sound_manager.play_engram_new()
		_audio_actor_memory_count[actor_id] = mem
		if not _audio_known_actor_ids.has(actor_id):
			_audio_known_actor_ids[actor_id] = true
			sound_manager.play_birth()


func _collect_audio_actor_states(state: Dictionary) -> Array:
	var out: Array = []
	var raw_list = state.get("mochlings", null)
	if raw_list is Array:
		# Population 1.5 frames: one entry per actor envelope.
		for env in raw_list:
			if env is Dictionary:
				var st = env.get("state")
				if st is Dictionary:
					out.append({"id": str(env.get("id", "")), "state": st})
		return out
	var legacy = state.get("mochling", null)
	if legacy is Dictionary:
		# Legacy 1.4 single-creature frame: the primary actor has no ID here.
		out.append({"id": "_primary", "state": legacy})
	return out


func _reset_audio_trackers() -> void:
	_audio_actors_baselined = false
	_audio_actor_action_seq.clear()
	_audio_actor_memory_count.clear()
	_audio_known_actor_ids.clear()
	_birth_reveal_baselined = false
	_birth_reveal_seen_events.clear()
	if _birth_reveal_card:
		_birth_reveal_card.visible = false


func _on_toggle_mute_requested() -> void:
	if sound_manager:
		sound_manager.toggle_muted()
	_sync_mute_button()


func _sync_mute_button() -> void:
	if ui_controller and ui_controller.has_method("set_mute_state") and sound_manager:
		ui_controller.set_mute_state(sound_manager.is_muted())


func _refresh_inspector_projections(state: Dictionary) -> void:
	var projected_state := _build_projected_state(state, _selected_mochling_id)
	if _last_inspected_id != _selected_mochling_id:
		_last_inspected_id = _selected_mochling_id
		ui_controller.reset_speech_pending()
		ui_controller.lbl_dialogue_history.text = ""
	ui_controller.update_from_state(projected_state)
	if _care_card and _care_card.has_method("update_care_card"):
		_care_card.update_care_card(projected_state)
	if _family_ui and _family_ui.has_method("update_family_ui"):
		_family_ui.update_family_ui(projected_state)
	if _family_tree_panel and _family_tree_panel.has_method("update_from_state"):
		_family_tree_panel.update_from_state(state, _selected_mochling_id)
	_check_birth_reveal(state)
	if _collection_control:
		_collection_control.update_collection(projected_state)
	if _hand_feed_control and _hand_feed_control.has_method("update_care"):
		_hand_feed_control.update_care(projected_state, _selected_mochling_id)
	if debug_overlay:
		debug_overlay.update_telemetry(projected_state)
	if memory_viewer:
		memory_viewer.update_memories(projected_state)
	if learning_plane_panel:
		learning_plane_panel.update_learning_plane(projected_state)
	if _lab_notebook_panel and _lab_notebook_panel.has_method("update_from_state"):
		_lab_notebook_panel.update_from_state(projected_state, _selected_mochling_id)
	if _control_lab_panel and _control_lab_panel.has_method("update_from_state"):
		_control_lab_panel.update_from_state(projected_state, _selected_mochling_id)


func _check_birth_reveal(state: Dictionary) -> void:
	if _birth_reveal_card == null or not _birth_reveal_card.has_method("show_birth"):
		return
	var fam = state.get("family", null)
	if not (fam is Dictionary):
		return
	var events = fam.get("events", [])
	if not (events is Array):
		return
	var is_sync := bool(state.get("presentation_sync", false))
	if is_sync or not _birth_reveal_baselined:
		for ev in events:
			if ev is Dictionary and str(ev.get("kind", "")) == "birth":
				var eid := str(ev.get("id", ""))
				if not eid.is_empty():
					_birth_reveal_seen_events[eid] = true
		_birth_reveal_baselined = true
		return
	var moch_by_id: Dictionary = {}
	var moch_list = state.get("mochlings", [])
	if moch_list is Array:
		for m in moch_list:
			if m is Dictionary:
				moch_by_id[str(m.get("id", ""))] = m
	for ev in events:
		if not (ev is Dictionary) or str(ev.get("kind", "")) != "birth":
			continue
		var eid := str(ev.get("id", ""))
		if eid.is_empty() or _birth_reveal_seen_events.has(eid):
			continue
		_birth_reveal_seen_events[eid] = true
		var child_id := str(ev.get("child_id", ""))
		var pids = ev.get("parent_ids", [])
		if not child_id.is_empty() and moch_by_id.has(child_id):
			var pa: Dictionary = moch_by_id.get(str(pids[0]), {}) if (pids is Array and pids.size() >= 1) else {}
			var pb: Dictionary = moch_by_id.get(str(pids[1]), {}) if (pids is Array and pids.size() >= 2) else {}
			_birth_reveal_card.show_birth(moch_by_id[child_id], pa, pb)


func _build_projected_state(state: Dictionary, target_id: String) -> Dictionary:
	var proj: Dictionary = state.duplicate(true)
	if not state.has("mochlings"):
		# Legacy 1.4 snapshot: preserve existing single primary data verbatim
		return proj

	var raw_list = state.get("mochlings")
	if not (raw_list is Array) or raw_list.is_empty():
		# Empty array: clear all actor inspector data (no primary-data leak!)
		proj["mochling"] = {}
		proj["debug_telemetry"] = {}
		proj["recent_engrams"] = []
		proj["learning_plane"] = {}
		proj["inspected_actor"] = {}
		proj["control_lab"] = {}
		proj["player"]["last_utterance"] = null
		return proj

	# Find envelope matching target_id, fallback to first
	var matched_env: Dictionary = {}
	for item in raw_list:
		if item is Dictionary and str(item.get("id", "")) == target_id:
			matched_env = item
			break
	if matched_env.is_empty() and not raw_list.is_empty():
		matched_env = raw_list[0]

	if matched_env.is_empty():
		proj["mochling"] = {}
		proj["debug_telemetry"] = {}
		proj["recent_engrams"] = []
		proj["learning_plane"] = {}
		proj["inspected_actor"] = {}
		proj["control_lab"] = {}
		proj["player"]["last_utterance"] = null
		return proj

	# Project selected actor envelope fields
	var actor_id: String = str(matched_env.get("id", target_id))
	var actor_name: String = str(matched_env.get("name", actor_id))
	var inspected_dict: Dictionary = {"id": actor_id, "name": actor_name}
	if matched_env.has("lineage"):
		inspected_dict["lineage"] = matched_env.get("lineage")
		proj["inspected_lineage"] = matched_env.get("lineage")
	proj["inspected_actor"] = inspected_dict

	var m_state: Dictionary = matched_env.get("state", {}).duplicate(true)
	proj["mochling"] = m_state

	# Debug telemetry with visible actor identity
	var raw_debug = matched_env.get("debug_telemetry")
	var dbg: Dictionary = raw_debug.duplicate(true) if raw_debug is Dictionary else {}
	proj["debug_telemetry"] = dbg
	proj["player"]["last_utterance"] = dbg.get("last_caretaker_utterance")

	# Recent engrams
	proj["recent_engrams"] = matched_env.get("recent_engrams", []).duplicate(true)

	# Learning plane with actor identity in note / header
	var raw_plane = matched_env.get("learning_plane")
	var lp: Dictionary = raw_plane.duplicate(true) if raw_plane is Dictionary else {}
	proj["learning_plane"] = lp

	# Control Lab view for the selected actor envelope (per-actor projection).
	var raw_cl = matched_env.get("control_lab")
	proj["control_lab"] = raw_cl.duplicate(true) if raw_cl is Dictionary else {}

	return proj


func _on_player_ack_received(ack: Dictionary) -> void:
	var ack_seq: int = maxi(int(ack.get("player_seq", 0)), int(ack.get("last_applied_player_seq", 0)))
	if ack_seq >= _next_player_seq:
		_next_player_seq = ack_seq + 1
	# WS-D: Build toolbar honest ACK feedback for every device command.
	if str(ack.get("command", "")) in DEVICE_COMMANDS \
			and _device_toolbar and _device_toolbar.has_method("receive_player_ack"):
		_device_toolbar.receive_player_ack(ack)
	if str(ack.get("command", "")) in ["archive_mochling", "restore_mochling"] and str(ack.get("status", "")) != "ok":
		if _collection_control:
			_collection_control.show_error(str(ack.get("message", "This collection request is no longer current")))
	if str(ack.get("command", "")) == "rename_mochling" and str(ack.get("status", "")) == "error":
		_rename_error.dialog_text = str(ack.get("message", "Name could not be saved"))
		_rename_error.popup_centered()
	if str(ack.get("command", "")) == "list_saves" and str(ack.get("status", "")) == "ok":
		if _save_slots_panel and _save_slots_panel.has_method("update_slots"):
			var raw_slots = ack.get("slots", [])
			if raw_slots is Array:
				_save_slots_panel.update_slots(raw_slots)
	elif str(ack.get("command", "")) == "save_world":
		if str(ack.get("status", "")) == "ok":
			var sp := str(ack.get("saved_path", "save"))
			_show_save_toast("Saved: %s" % sp.get_file())
			if _save_slots_panel and _save_slots_panel.visible:
				_save_slots_panel.show_feedback("Saved to %s" % sp.get_file(), false)
				_send_command({"command": "list_saves"})
		else:
			var err_s := str(ack.get("message", "Save failed"))
			_show_save_toast("Save error: %s" % err_s)
			if _save_slots_panel and _save_slots_panel.visible:
				_save_slots_panel.show_feedback(err_s, true)
	elif str(ack.get("command", "")) == "load_world":
		if str(ack.get("status", "")) == "ok":
			var lp := str(ack.get("loaded_path", "save"))
			_show_save_toast("Loaded: %s" % lp.get_file())
			if _save_slots_panel:
				_save_slots_panel.visible = false
		else:
			var err_l := str(ack.get("message", "Load failed"))
			_show_save_toast("Load error: %s" % err_l)
			if _save_slots_panel and _save_slots_panel.visible:
				_save_slots_panel.show_feedback(err_l, true)
	if str(ack.get("command", "")) in ["pair_mochlings", "guide_to_nest"]:
		var status = str(ack.get("status", ""))
		if status == "error":
			var default_msg = "Guide rejected" if str(ack.get("command", "")) == "guide_to_nest" else "Pairing rejected"
			var err_msg = str(ack.get("message", default_msg))
			if _family_ui and _family_ui.has_method("show_ack_error"):
				_family_ui.show_ack_error(err_msg)
		elif status == "ok":
			if _family_ui and _family_ui.has_method("show_ack_error"):
				_family_ui.show_ack_error("")
	elif str(ack.get("command", "")) == "hand_feed":
		var status = str(ack.get("status", ""))
		if status == "error":
			var err_msg = str(ack.get("message", "Feeding rejected"))
			if _hand_feed_control and _hand_feed_control.has_method("show_ack_error"):
				_hand_feed_control.show_ack_error(err_msg)
		elif status == "ok":
			if _hand_feed_control and _hand_feed_control.has_method("show_ack_error"):
				_hand_feed_control.show_ack_error("")
			if terrarium_view and terrarium_view.has_method("trigger_hand_feed_feedback_for_actor"):
				var fed_id := str(ack.get("mochling_id", _selected_mochling_id))
				var e_gain := float(ack.get("energy_delta", ack.get("nutrition_gained", 0.0)))
				terrarium_view.trigger_hand_feed_feedback_for_actor(fed_id, e_gain)
	if terrarium_view and terrarium_view.has_method("receive_player_ack"):
		terrarium_view.receive_player_ack(ack)
	if ui_controller and ui_controller.has_method("receive_player_ack"):
		ui_controller.receive_player_ack(ack)
	if _lab_notebook_panel and _lab_notebook_panel.has_method("receive_player_ack"):
		_lab_notebook_panel.receive_player_ack(ack)
	if _control_lab_panel and _control_lab_panel.has_method("on_player_ack"):
		_control_lab_panel.on_player_ack(ack)
	_sync_view_seq()


func _show_save_toast(msg: String) -> void:
	if _save_toast_label == null:
		return
	_save_toast_label.text = msg
	_save_toast_label.visible = true
	_save_toast_timer = 2.6


func _sync_view_seq() -> void:
	if terrarium_view and "player_seq" in terrarium_view:
		var target_seq: int = _next_player_seq - 1
		if int(terrarium_view.player_seq) < target_seq:
			terrarium_view.player_seq = target_seq


func _on_toggle_debug() -> void:
	if debug_overlay:
		debug_overlay.toggle_overlay()
	_sync_mode_buttons()


func _on_toggle_memory() -> void:
	if _botanical_ui_enabled and _field_journal:
		_field_journal.toggle_journal("memories")
		if _botanical_hud:
			_botanical_hud.set_journal_open(_field_journal.is_open)
		return
	if memory_viewer:
		memory_viewer.toggle_viewer()
	_sync_mode_buttons()


func _on_toggle_learning() -> void:
	if learning_plane_panel:
		learning_plane_panel.toggle_plane()
	_sync_mode_buttons()


func _sync_mode_buttons() -> void:
	if ui_controller == null:
		return
	var science: bool = debug_overlay != null and debug_overlay.is_visible_overlay
	var memory: bool = memory_viewer != null and memory_viewer.is_visible_viewer
	var learning: bool = learning_plane_panel != null and learning_plane_panel.is_visible_plane
	ui_controller.set_mode_states(science, memory, learning)
	if _observation_mode:
		return
	var inspector_open := (not _inspector_collapsed) and (not _botanical_ui_enabled)
	if _care_card:
		_care_card.visible = inspector_open and not (science or memory or learning)
	if _family_ui:
		_family_ui.visible = inspector_open and not (science or memory or learning) and _family_ui.has_family_data()
	if _hand_feed_control:
		_hand_feed_control.visible = inspector_open and not (science or memory or learning) and _hand_feed_control.has_care_data()
	if terrarium_view and terrarium_view.get("garden_panel") != null:
		terrarium_view.garden_panel.visible = not (science or memory or learning) and terrarium_view.has_garden()
	_update_lab_notebook_layout(true)
	_update_control_lab_layout(true)


# --- WS-B HUD-free photo mode ------------------------------------------------
#
# P captures a clean screenshot of the terrarium: every visible HUD control is
# temporarily hidden, the just-drawn frame is grabbed, and the exact previous
# visibility of each hidden node is restored immediately afterwards. Text inputs
# (LineEdit/TextEdit focus) keep the key for typing.


var _observation_mode: bool = false
var _observation_hidden_nodes: Array = []


func set_observation_mode(enabled: bool) -> void:
	if _observation_mode == enabled:
		return
	_observation_mode = enabled
	if enabled:
		_observation_hidden_nodes.clear()
		for node in _collect_photo_hud_nodes():
			if node == _botanical_hud:
				continue
			if node is CanvasItem and (node as CanvasItem).visible:
				if node == _save_toast_label:
					_save_toast_timer = 0.0
				_observation_hidden_nodes.append(node)
				(node as CanvasItem).visible = false
	else:
		for node in _observation_hidden_nodes:
			if node != null and is_instance_valid(node) and node is CanvasItem:
				(node as CanvasItem).visible = true
		_observation_hidden_nodes.clear()
	if terrarium_view:
		terrarium_view.observation_mode = enabled
		terrarium_view.queue_redraw()
	if _botanical_hud:
		_botanical_hud.set_observe_mode(enabled)
	if _field_journal and enabled and _field_journal.is_open:
		_field_journal.close_journal()
		var mv_map = terrarium_view.get("_mochling_views_by_id")
		if mv_map is Dictionary:
			for mv in mv_map.values():
				if mv != null and "show_action_icons" in mv:
					mv.show_action_icons = not enabled
					mv.queue_redraw()


func cycle_lighting_override() -> void:
	if not terrarium_view:
		return
	var order := ["auto", "day", "dusk", "night"]
	var cur: String = str(terrarium_view.lighting_override)
	var idx := (order.find(cur) + 1) % order.size()
	var nxt: String = order[idx]
	terrarium_view.lighting_override = nxt
	match nxt:
		"day":
			terrarium_view.day_illumination = 1.0
			terrarium_view.is_night_state = false
			terrarium_view.nest_glow = 0.1
		"dusk":
			terrarium_view.day_illumination = 0.52
			terrarium_view.is_night_state = false
			terrarium_view.nest_glow = 0.55
		"night":
			terrarium_view.day_illumination = 0.14
			terrarium_view.is_night_state = true
			terrarium_view.nest_glow = 0.92
	terrarium_view.queue_redraw()
	if sound_manager and sound_manager.has_method("set_ambient_night_mix"):
		sound_manager.set_ambient_night_mix(1.0 - float(terrarium_view.day_illumination))
	if not _observation_mode:
		_show_save_toast("Lighting: " + nxt.capitalize())


func _unhandled_input(event: InputEvent) -> void:
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	var focus_owner = get_viewport().gui_get_focus_owner() if get_viewport() else null
	if focus_owner is LineEdit or focus_owner is TextEdit:
		return
	if event.keycode == KEY_P:
		capture_terrarium_photo()
		get_viewport().set_input_as_handled()
	elif event.keycode == KEY_O:
		set_observation_mode(not _observation_mode)
		get_viewport().set_input_as_handled()
	elif event.keycode == KEY_J and _field_journal != null:
		_field_journal.toggle_journal("")
		if _botanical_hud:
			_botanical_hud.set_journal_open(_field_journal.is_open)
		get_viewport().set_input_as_handled()
	elif event.keycode == KEY_F2 and _botanical_ui_enabled:
		_on_toggle_memory()
		get_viewport().set_input_as_handled()
	elif event.keycode == KEY_L:
		cycle_lighting_override()
		get_viewport().set_input_as_handled()
	elif event.keycode == KEY_ESCAPE:
		if _observation_mode:
			set_observation_mode(false)
			get_viewport().set_input_as_handled()
		elif _field_journal != null and _field_journal.is_open:
			_field_journal.close_journal()
			if _botanical_hud:
				_botanical_hud.set_journal_open(false)
			get_viewport().set_input_as_handled()
		elif _botanical_hud != null and _botanical_hud._is_talk_open:
			_botanical_hud.set_talk_open(false)
			get_viewport().set_input_as_handled()


# Photo directory: explicit output_dir wins; otherwise the XDG data home, with
# a HOME-based fallback. Relative paths are globalized so the caller always
# receives an absolute directory.
func resolve_photo_dir(output_dir: String = "") -> String:
	var dir := output_dir
	if dir.is_empty():
		var xdg := OS.get_environment("XDG_DATA_HOME")
		if not xdg.is_empty():
			dir = xdg.path_join("mochlings/photos")
		else:
			dir = OS.get_environment("HOME").path_join(".local/share/mochlings/photos")
	if dir.is_relative_path():
		dir = ProjectSettings.globalize_path(dir)
	return dir


# Every HUD control that must disappear from a photo, plus the drawn supplies
# shelf overlay living inside the terrarium view.
func _collect_photo_hud_nodes() -> Array:
	var nodes: Array = [
		ui_controller, _care_card, _family_ui, _hand_feed_control, _inspector_toggle,
		_birth_reveal_card, _save_slots_panel, _family_tree_panel, _save_toast_label,
		debug_overlay, memory_viewer, learning_plane_panel, _lab_notebook_panel,
		_control_lab_panel, _device_toolbar, _botanical_hud, _field_journal,
	]
	if terrarium_view:
		var shelf = terrarium_view.get("_shelf_overlay")
		if shelf != null:
			nodes.append(shelf)
	return nodes


func capture_terrarium_photo(output_dir: String = "") -> String:
	var dir := resolve_photo_dir(output_dir)
	DirAccess.make_dir_recursive_absolute(dir)

	# Hide every visible HUD control, remembering exactly which nodes were on.
	# A pending save toast is consumed so _process cannot re-show it mid-capture.
	var hidden: Array = []
	for node in _collect_photo_hud_nodes():
		if node is CanvasItem and (node as CanvasItem).visible:
			if node == _save_toast_label:
				_save_toast_timer = 0.0
			hidden.append(node)
			(node as CanvasItem).visible = false

	# Headless runs have no rendered frame to wait for or grab; capture is
	# skipped cleanly there (the null image below shows an honest error toast).
	var img: Image = null
	if DisplayServer.get_name() != "headless":
		await RenderingServer.frame_post_draw
		img = get_viewport().get_texture().get_image()

	for node in hidden:
		(node as CanvasItem).visible = true
	if img == null:
		_show_save_toast("Photo error: no frame to capture")
		return ""

	var dt := Time.get_datetime_dict_from_system()
	var filename := "mochling_%04d%02d%02d_%02d%02d%02d.png" % [
		dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second,
	]
	var path := dir.path_join(filename)
	var err := img.save_png(path)
	if err != OK:
		_show_save_toast("Photo error: " + filename)
		return ""
	_show_save_toast("Photo saved: " + filename)
	return path


# --- Botanical UI System (Living Terrarium + Naturalist's Field Journal) -----

func _setup_botanical_ui() -> void:
	if not _botanical_ui_enabled:
		return
	if terrarium_view == null or ui_controller == null:
		_botanical_ui_enabled = false
		return

	if "botanical_ui_active" in terrarium_view:
		terrarium_view.botanical_ui_active = true
	if memory_viewer:
		memory_viewer.visible = false
		memory_viewer.set_process_unhandled_input(false)

	# Hide legacy dark developer chrome visually while keeping nodes alive for tests/hotkeys
	var top_bar = ui_controller.get_node_or_null("TopBar")
	if top_bar is CanvasItem:
		(top_bar as CanvasItem).visible = false
	var legacy_talk = ui_controller.get_node_or_null("BtnTalkToggle")
	if legacy_talk is CanvasItem:
		(legacy_talk as CanvasItem).visible = false
	if _inspector_toggle is CanvasItem:
		_inspector_toggle.visible = false
	if _care_card is CanvasItem:
		_care_card.visible = false
	if _family_ui is CanvasItem:
		_family_ui.visible = false
	if _hand_feed_control is CanvasItem:
		_hand_feed_control.visible = false

	_botanical_hud = BotanicalHudScript.new()
	_botanical_hud.name = "BotanicalHud"
	_botanical_hud.z_index = 4
	add_child(_botanical_hud)

	_field_journal = FieldJournalScript.new()
	_field_journal.name = "FieldJournal"
	_field_journal.z_index = 5
	add_child(_field_journal)

	# Wire BotanicalHud signals
	_botanical_hud.creature_selected.connect(_on_creature_selected)
	_botanical_hud.biome_selected.connect(func(idx: int) -> void:
		if terrarium_view and terrarium_view.has_method("jump_to_biome_index"):
			terrarium_view.jump_to_biome_index(idx)
	)
	_botanical_hud.toggle_pause_requested.connect(func() -> void:
		if ui_controller:
			var next_paused := not bool(ui_controller.is_paused)
			_send_command({"command": "pause" if next_paused else "resume"})
	)
	_botanical_hud.speed_requested.connect(func(mult: float) -> void:
		_send_command({"command": "set_speed", "multiplier": mult})
	)
	_botanical_hud.toggle_journal_requested.connect(func(tab_name: String) -> void:
		if _field_journal:
			_field_journal.toggle_journal(tab_name)
			_botanical_hud.set_journal_open(_field_journal.is_open)
	)
	_botanical_hud.toggle_observe_requested.connect(func() -> void:
		set_observation_mode(not _observation_mode)
	)
	_botanical_hud.toggle_follow_requested.connect(func() -> void:
		if terrarium_view:
			terrarium_view.camera_mode = "overview" if str(terrarium_view.camera_mode) == "follow" else "follow"
			terrarium_view.queue_redraw()
	)
	_botanical_hud.hand_feed_requested.connect(func(aid: String, eid: String) -> void:
		if _botanical_hud and bool(_botanical_hud.get("_current_feed_needs_move")):
			var fpos: Vector2 = _botanical_hud.get("_current_feed_pos")
			_send_command({"command": "move_hand", "x": fpos.x, "y": fpos.y})
		_on_hand_feed_requested(aid, eid)
	)
	_botanical_hud.rename_requested.connect(_open_rename_dialog)
	_botanical_hud.say_requested.connect(func(txt: String) -> void:
		_send_command({"command": "say", "text": txt})
	)
	_botanical_hud.save_requested.connect(func() -> void:
		if _save_slots_panel and _save_slots_panel.has_method("open_for_mode"):
			_save_slots_panel.open_for_mode("save")
	)
	_botanical_hud.load_requested.connect(func() -> void:
		if _save_slots_panel and _save_slots_panel.has_method("open_for_mode"):
			_save_slots_panel.open_for_mode("load")
	)
	_botanical_hud.reset_requested.connect(func() -> void:
		_send_command({"command": "reset"})
	)
	_botanical_hud.toggle_mute_requested.connect(_on_toggle_mute_requested)
	_botanical_hud.toggle_build_requested.connect(_on_toggle_build)
	_botanical_hud.help_requested.connect(func() -> void:
		var hp = ui_controller.get_node_or_null("HelpPanel")
		if hp is CanvasItem:
			(hp as CanvasItem).visible = not (hp as CanvasItem).visible
	)
	_botanical_hud.daughter_recite_requested.connect(func(prompt: String) -> void:
		_send_command({"command": "daughter_recite", "prompt": prompt if not prompt.is_empty() else null})
	)
	_botanical_hud.daughter_install_requested.connect(func() -> void:
		_send_command({"command": "daughter_install"})
	)
	_botanical_hud.visit_pavilion_requested.connect(func() -> void:
		if terrarium_view and terrarium_view.has_method("jump_to_biome_index"):
			terrarium_view.jump_to_biome_index(2) # Forest biome clearing
		if _botanical_hud:
			_botanical_hud.open_pavilion_card()
	)
	if terrarium_view and terrarium_view.has_signal("daughter_pavilion_clicked"):
		terrarium_view.daughter_pavilion_clicked.connect(func() -> void:
			if _botanical_hud:
				_botanical_hud.open_pavilion_card()
		)
	if terrarium_view and terrarium_view.has_signal("conch_resonated"):
		terrarium_view.conch_resonated.connect(func() -> void:
			if sound_manager and sound_manager.has_method("play_conch_resonance"):
				sound_manager.play_conch_resonance()
		)

	# Wire FieldJournal signals
	_field_journal.closed.connect(func() -> void:
		if _botanical_hud:
			_botanical_hud.set_journal_open(false)
	)
	_field_journal.creature_selected.connect(_on_creature_selected)
	_field_journal.rename_requested.connect(_open_rename_dialog)
	_field_journal.guide_to_nest_requested.connect(_on_guide_to_nest_requested)
	_field_journal.pair_requested.connect(_on_pair_mochlings_requested)
	_field_journal.set_max_creatures_requested.connect(func(cap: int) -> void:
		_send_command({"command": "set_max_creatures", "max_creatures": cap})
	)
	_field_journal.open_family_tree_requested.connect(_on_toggle_family_tree)
	_field_journal.open_collection_requested.connect(func() -> void:
		if _collection_control and _collection_control.has_method("_open_collection_dialog"):
			_collection_control._open_collection_dialog()
	)
	_field_journal.archive_selected_requested.connect(func(_aid: String) -> void:
		if _collection_control and _collection_control.has_method("_on_archive_pressed"):
			_collection_control._on_archive_pressed()
	)
	_field_journal.toggle_pause_requested.connect(func() -> void:
		if ui_controller:
			var next_paused := not bool(ui_controller.is_paused)
			_send_command({"command": "pause" if next_paused else "resume"})
	)
	_field_journal.step_requested.connect(func() -> void:
		_send_command({"command": "step"})
	)
	_field_journal.speed_requested.connect(func(mult: float) -> void:
		_send_command({"command": "set_speed", "multiplier": mult})
	)
	_field_journal.open_science_overlay_requested.connect(_on_toggle_debug)
	_field_journal.open_memory_viewer_requested.connect(_on_toggle_memory)
	_field_journal.open_learning_plane_requested.connect(_on_toggle_learning)
	_field_journal.open_lab_notebook_requested.connect(_on_toggle_notebook)
	_field_journal.open_control_lab_requested.connect(_on_toggle_control_lab)
	_field_journal.open_explanation_card_requested.connect(_on_inspect_why_requested)
	_field_journal.restore_body_baseline_requested.connect(func() -> void:
		_send_command({"command": "restore_body_baseline"})
	)


func _sync_botanical_ui(state: Dictionary) -> void:
	if not _botanical_ui_enabled:
		return
	var bubble_pos := Vector2.ZERO
	var has_pos := false
	if terrarium_view and terrarium_view.has_method("get_active_mochling_view") and terrarium_view.has_method("sim_to_screen"):
		var mv = terrarium_view.get_active_mochling_view()
		if mv != null and is_instance_valid(mv) and "presented_sim_pos" in mv:
			bubble_pos = terrarium_view.sim_to_screen(mv.presented_sim_pos)
			has_pos = true
	if _botanical_hud:
		_botanical_hud.update_from_world_state(state, _selected_mochling_id, bubble_pos, has_pos)
		var d_state = state.get("daughter", null)
		if d_state is Dictionary:
			_botanical_hud.update_daughter_state(d_state)
			if terrarium_view and "_daughter_installed" in terrarium_view:
				terrarium_view._daughter_installed = bool(d_state.get("installed", false))
			if terrarium_view and "_daughter_mood" in terrarium_view:
				terrarium_view._daughter_mood = str(d_state.get("mood", "moon_calm"))
			if terrarium_view and terrarium_view.has_method("on_daughter_state"):
				terrarium_view.on_daughter_state(d_state)
			if terrarium_view and "_pavilion_card_open" in terrarium_view:
				terrarium_view._pavilion_card_open = _botanical_hud.is_pavilion_card_open() if _botanical_hud.has_method("is_pavilion_card_open") else false
	if _field_journal:
		var paused_flag := bool(ui_controller.is_paused) if ui_controller else false
		_field_journal.update_from_world_state(state, _selected_mochling_id, paused_flag)


func _sync_unified_windows_theme(nf: float) -> void:
	# Re-apply BotanicalTheme whenever lighting shifts or any secondary modal/panel
	# opens, so no forgotten legacy dark window or dialog ever clashes.
	var windows: Array = [
		[_save_slots_panel, false],
		[_family_tree_panel, false],
		[_birth_reveal_card, false],
		[ui_controller.get_node_or_null("HelpPanel") if ui_controller else null, false],
		[_rename_dialog, false],
		[_rename_error, false],
		[_collection_control, false],
		[terrarium_view.get_explanation_card() if (terrarium_view and terrarium_view.has_method("get_explanation_card")) else null, true],
		[debug_overlay, true],
		[memory_viewer, false],
		[learning_plane_panel, true],
		[_lab_notebook_panel, true],
		[_control_lab_panel, true],
		[_device_toolbar, false],
	]
	if ui_controller and ui_controller.has_method("apply_botanical_theme"):
		ui_controller.apply_botanical_theme(nf)
	if _save_toast_label != null:
		var ttok := BotanicalThemeScript.tokens(nf)
		_save_toast_label.add_theme_color_override("font_color", ttok["text_primary"])
		_save_toast_label.add_theme_stylebox_override("normal", BotanicalThemeScript.make_pill_box(nf, false, 12, 12, 5))
	var vis_sig := 0
	for i in range(windows.size()):
		var w = windows[i][0]
		if w != null and is_instance_valid(w) and "visible" in w and bool(w.visible):
			vis_sig = vis_sig * 31 + (i + 1) * 17 + (w as Node).get_child_count()
			if w is Control and (w as Control).get_child_count() > 0:
				var first_c := (w as Control).get_child(0)
				vis_sig = vis_sig * 13 + first_c.get_child_count()
	if absf(nf - _last_unified_theme_nf) < 0.03 and vis_sig == _last_unified_vis_sig:
		return
	_last_unified_theme_nf = nf
	_last_unified_vis_sig = vis_sig

	for entry in windows:
		var node = entry[0]
		var is_lab: bool = bool(entry[1])
		if node != null and is_instance_valid(node):
			BotanicalThemeScript.apply_to_panel(node, nf, is_lab)

	if _save_toast_label != null and is_instance_valid(_save_toast_label):
		var tok := BotanicalThemeScript.tokens(nf)
		_save_toast_label.add_theme_stylebox_override("normal", BotanicalThemeScript.make_card_box(nf, 10, 12, 6))
		_save_toast_label.add_theme_color_override("font_color", tok["text_primary"])
