extends PanelContainer

# WS-D: the opt-in Build (B) toolbar for the causal construction sandbox.
#
# Hidden by default so ordinary caretaker play stays completely uncluttered;
# opening it reveals a compact dark translucent strip (InspectorStyle) docked
# below the TopBar, clear of the supplies shelf, the biome quick-jump strip and
# every inspector panel. Tool buttons only change the local build tool; every
# world edit goes out as the exact typed command validated by
# mochi/terrarium/protocol.py. The status line is honest: it shows the active
# tool hint and real backend acknowledgements, and never claims success
# before an ACK arrives.

signal command_requested(cmd: Dictionary)
signal tool_selected(tool: String)
signal close_requested()

const InspectorStyle = preload("res://scripts/inspector_panel_style.gd")

const TOOL_PLACE_PLATE := "place_plate"
const TOOL_PLACE_DISPENSER := "place_dispenser"
const TOOL_PLACE_GATE := "place_gate"
const TOOL_WIRE := "wire"
const TOOL_MOVE := "move"
const TOOL_TEST := "test"
const TOOL_REMOVE := "remove"

const DEVICE_COMMANDS := [
	"place_device", "move_device", "remove_device", "connect_devices",
	"disconnect_devices", "test_device", "load_device_preset", "clear_devices",
]

const TOOL_BUTTONS := [
	["Plate", TOOL_PLACE_PLATE],
	["Dispenser", TOOL_PLACE_DISPENSER],
	["Gate", TOOL_PLACE_GATE],
	["Wire", TOOL_WIRE],
	["Move", TOOL_MOVE],
	["Test", TOOL_TEST],
	["Remove", TOOL_REMOVE],
]

const TOOL_HINTS := {
	"": "Pick a tool: place, wire, move, test or remove an interactive object",
	TOOL_PLACE_PLATE: "Click on any terrace or floor to place a Pressure Plate",
	TOOL_PLACE_DISPENSER: "Click on any terrace or floor to place a Berry Dispenser",
	TOOL_PLACE_GATE: "Click on any terrace or floor to place a Bramble Gate",
	TOOL_WIRE: "Click a Plate or Gate, then a Berry Dispenser to wire them (a wired pair unlinks)",
	TOOL_MOVE: "Click an object to pick it up, then click its new spot",
	TOOL_TEST: "Click an object to fire its signal manually (honest caretaker test)",
	TOOL_REMOVE: "Click an object to remove it, or a wire midpoint to unlink it",
}

const OK_TEXT := {
	"place_device": "Device placed",
	"move_device": "Device moved",
	"remove_device": "Device removed",
	"connect_devices": "Wired together",
	"disconnect_devices": "Unwired",
	"test_device": "Signal tested (attributed as caretaker test)",
	"load_device_preset": "Starter contraption loaded",
	"clear_devices": "All devices cleared",
}

# Docked below the TopBar (28 px) and the biome quick-jump strip (y 34..62).
const STRIP_TOP := 68.0
# The toolbar must stay clear of the left inspector column (x <= ~300) and of
# the caretaker supplies shelf on the right edge.
const LEFT_BOUND := 304.0
const RIGHT_MARGIN := 96.0

var _selected_tool: String = ""
var _tool_buttons: Dictionary = {}
var _lbl_summary: Label = null
var _lbl_status: Label = null
var _notice: String = ""
var _notice_is_error := false


func _init() -> void:
	# Ordinary play stays uncluttered: the strip starts hidden.
	visible = false


func _ready() -> void:
	add_theme_stylebox_override("panel", InspectorStyle.make_panel_stylebox(10, 7))
	var vbox := VBoxContainer.new()
	vbox.name = "VBox"
	vbox.add_theme_constant_override("separation", 3)
	add_child(vbox)

	var row := HBoxContainer.new()
	row.name = "HBox"
	row.add_theme_constant_override("separation", 6)
	vbox.add_child(row)
	const ConservatoryArt = preload("res://scripts/conservatory_art.gd")
	const BotanicalTheme = preload("res://scripts/ui/botanical_theme.gd")
	for entry in TOOL_BUTTONS:
		var btn := _make_button(entry[0])
		btn.name = "Btn" + entry[0].replace(" ", "")
		btn.toggle_mode = true
		var dev_tex := ConservatoryArt.get_device_texture(str(entry[1]))
		if dev_tex != null:
			var img := dev_tex.get_image()
			if img != null and not img.is_empty():
				img.resize(20, 20, Image.INTERPOLATE_LANCZOS)
				btn.icon = ImageTexture.create_from_image(img)
		elif str(entry[1]) == TOOL_PLACE_GATE:
			btn.icon = BotanicalTheme.make_svg_icon("arch", Color("#5E7A56"), 18)
		btn.pressed.connect(_on_tool_pressed.bind(entry[1]))
		row.add_child(btn)
		_tool_buttons[entry[1]] = btn
	var sep := VSeparator.new()
	sep.modulate = Color(1, 1, 1, 0.25)
	row.add_child(sep)
	var btn_example := _make_button("Load Example")
	btn_example.name = "BtnLoadExample"
	btn_example.tooltip_text = "Load the ready-to-edit starter contraption (replaces current devices)."
	btn_example.pressed.connect(_on_load_example_pressed)
	row.add_child(btn_example)
	var btn_clear := _make_button("Clear")
	btn_clear.name = "BtnClear"
	btn_clear.tooltip_text = "Remove every device and wiring link."
	btn_clear.pressed.connect(_on_clear_pressed)
	row.add_child(btn_clear)
	var btn_close := _make_button("Close (B)")
	btn_close.name = "BtnClose"
	btn_close.tooltip_text = "Close build mode (B)."
	btn_close.pressed.connect(_on_close_pressed)
	row.add_child(btn_close)

	_lbl_summary = Label.new()
	_lbl_summary.name = "LblSummary"
	_lbl_summary.add_theme_font_size_override("font_size", 10)
	_lbl_summary.add_theme_color_override("font_color", InspectorStyle.TEXT_DIM)
	vbox.add_child(_lbl_summary)

	_lbl_status = Label.new()
	_lbl_status.name = "LblStatus"
	_lbl_status.add_theme_font_size_override("font_size", 11)
	_lbl_status.add_theme_color_override("font_color", InspectorStyle.ACCENT)
	_lbl_status.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	vbox.add_child(_lbl_status)

	set_tool("")
	_layout()
	var viewport := get_viewport()
	if viewport != null:
		viewport.size_changed.connect(_layout)


func _make_button(text: String) -> Button:
	var btn := Button.new()
	btn.text = text
	btn.add_theme_font_size_override("font_size", 11)
	btn.add_theme_color_override("font_color", InspectorStyle.TEXT_MAIN)
	btn.add_theme_color_override("font_hover_color", Color("#F4EFE2"))
	btn.add_theme_color_override("font_pressed_color", InspectorStyle.ACTIVE)
	btn.add_theme_color_override("font_focus_color", InspectorStyle.TEXT_MAIN)
	var box := StyleBoxFlat.new()
	box.bg_color = Color(1, 1, 1, 0.045)
	box.border_color = Color(InspectorStyle.ACCENT.r, InspectorStyle.ACCENT.g, InspectorStyle.ACCENT.b, 0.35)
	box.set_border_width_all(1)
	box.set_corner_radius_all(4)
	box.content_margin_left = 8
	box.content_margin_right = 8
	box.content_margin_top = 2
	box.content_margin_bottom = 2
	btn.add_theme_stylebox_override("normal", box)
	var hover := box.duplicate() as StyleBoxFlat
	hover.bg_color = Color(1, 1, 1, 0.09)
	btn.add_theme_stylebox_override("hover", hover)
	var pressed_style := box.duplicate() as StyleBoxFlat
	pressed_style.bg_color = Color(0.09, 0.25, 0.22, 0.55)
	pressed_style.border_color = InspectorStyle.ACTIVE
	btn.add_theme_stylebox_override("pressed", pressed_style)
	btn.add_theme_stylebox_override("focus", StyleBoxEmpty.new())
	return btn


# Dock top-center, below the TopBar and the biome strip, clamped so the strip
# never reaches the left inspector column or the caretaker supplies shelf.
func _layout() -> void:
	var vp := get_viewport_rect().size
	var min_size := get_combined_minimum_size()
	var right_bound := maxf(LEFT_BOUND + min_size.x, vp.x - RIGHT_MARGIN)
	size = min_size
	position = Vector2(
		clampf((LEFT_BOUND + right_bound) * 0.5 - min_size.x * 0.5,
			LEFT_BOUND, maxf(LEFT_BOUND, right_bound - min_size.x)),
		STRIP_TOP)


# --- Build mode state -------------------------------------------------------------


func set_active(active: bool) -> void:
	visible = active
	if not active:
		set_tool("")


func set_tool(tool: String) -> void:
	_selected_tool = tool
	for tool_id in _tool_buttons:
		var btn: Button = _tool_buttons[tool_id]
		btn.set_pressed_no_signal(tool_id == tool)
	_notice = ""
	_notice_is_error = false
	_refresh_status()


func get_selected_tool() -> String:
	return _selected_tool


func _on_tool_pressed(tool: String) -> void:
	var next := "" if _selected_tool == tool else tool
	set_tool(next)
	tool_selected.emit(next)


func _on_load_example_pressed() -> void:
	command_requested.emit({"command": "load_device_preset", "preset": "starter_contraption"})


func _on_clear_pressed() -> void:
	command_requested.emit({"command": "clear_devices"})


func _on_close_pressed() -> void:
	close_requested.emit()


# --- Honest status line --------------------------------------------------------------


func show_hint(message: String, is_error: bool = false) -> void:
	_notice = message
	_notice_is_error = is_error
	_refresh_status()


func _refresh_status() -> void:
	if _lbl_status == null:
		return
	if not _notice.is_empty():
		_lbl_status.text = _notice
		_lbl_status.add_theme_color_override("font_color",
			InspectorStyle.WARN if _notice_is_error else InspectorStyle.ACTIVE)
	else:
		_lbl_status.text = str(TOOL_HINTS.get(_selected_tool, TOOL_HINTS[""]))
		_lbl_status.add_theme_color_override("font_color", InspectorStyle.TEXT_DIM)


func update_devices_state(devices_view: Variant) -> void:
	var device_count := 0
	var wire_count := 0
	if devices_view is Dictionary:
		var raw_devices = (devices_view as Dictionary).get("devices", [])
		if raw_devices is Array:
			device_count = (raw_devices as Array).size()
		var raw_links = (devices_view as Dictionary).get("links", [])
		if raw_links is Array:
			wire_count = (raw_links as Array).size()
	if _lbl_summary != null:
		_lbl_summary.text = "Build mode · %d device%s · %d wire%s" % [
			device_count, "" if device_count == 1 else "s",
			wire_count, "" if wire_count == 1 else "s"]


func receive_player_ack(ack: Dictionary) -> void:
	var cmd := str(ack.get("command", ""))
	if not cmd in DEVICE_COMMANDS:
		return
	if str(ack.get("status", "")) == "error":
		show_hint(str(ack.get("message", "The build command was rejected")), true)
	else:
		show_hint(str(OK_TEXT.get(cmd, "Done")))
