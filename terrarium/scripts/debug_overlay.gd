extends PanelContainer

# Science and cognitive telemetry inspection overlay
# Retro-tactile CRT & frosted-glass scanner aesthetic with liquid pill meters

signal overlay_toggled(is_active: bool)

var is_visible_overlay: bool = false
var _anim_time: float = 0.0
var _last_state: Dictionary = {}

@onready var lbl_model: Label = $Scroll/VBox/ModelInfoLabel
@onready var lbl_latency: Label = $Scroll/VBox/LatencyLabel
@onready var lbl_probs: RichTextLabel = $Scroll/VBox/ActionProbsText
@onready var lbl_working_state: Label = $Scroll/VBox/WorkingStateLabel
@onready var bar_energy: ProgressBar = $Scroll/VBox/PhysioGrid/EnergyBar
@onready var bar_hunger: ProgressBar = $Scroll/VBox/PhysioGrid/HungerBar
@onready var bar_fatigue: ProgressBar = $Scroll/VBox/PhysioGrid/FatigueBar
@onready var bar_curiosity: ProgressBar = $Scroll/VBox/PhysioGrid/CuriosityBar
@onready var scroll_box: ScrollContainer = $Scroll


# The telemetry is longer than the panel whenever language telemetry is present, so the
# content lives in a vertical ScrollContainer. The panel itself keeps its designed rect and is
# clamped to the viewport, never widened by its content; the scrollbar appears when it overflows.
const PANEL_MAX_WIDTH := 364.0   # offset_right (-16) - offset_left (-380) at the designed layout
const PANEL_MAX_HEIGHT := 404.0  # offset_bottom (440) - offset_top (36)
const VIEWPORT_MARGIN := 8.0
const BOTTOM_TALK_CLEARANCE := 118.0  # reserves room for BtnTalkToggle + ConversationBar + TalkChips
const MIN_PANEL_HEIGHT := 80.0


func _ready() -> void:
	visible = is_visible_overlay
	_setup_crt_frosted_styles()
	if scroll_box:
		# No horizontal scrolling: long lines wrap inside the panel instead of sliding sideways.
		scroll_box.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_style_scrollbar()
	_apply_viewport_layout()
	# Keep the panel inside the window after a resize (smaller notebook screens included).
	if not get_viewport().size_changed.is_connected(_apply_viewport_layout):
		get_viewport().size_changed.connect(_apply_viewport_layout)


# Clamp the panel's rect to the viewport. `viewport_size` may be passed explicitly so the
# regression tests can exercise sizes a headless window cannot produce; the live path always
# uses the real viewport rect, which is also what the stretch transform maps the window onto.
func _apply_viewport_layout(viewport_size: Vector2 = Vector2.ZERO) -> void:
	var vp: Vector2 = viewport_size if viewport_size != Vector2.ZERO else get_viewport_rect().size
	if vp.x <= 0.0 or vp.y <= 0.0:
		return

	var width: float = maxf(40.0, minf(PANEL_MAX_WIDTH, vp.x - 16.0 - VIEWPORT_MARGIN))
	offset_left = -(width + 16.0)   # right-anchored: keep the 16 px right margin, shrink leftwards
	offset_right = -16.0

	var bottom_margin: float = BOTTOM_TALK_CLEARANCE if vp.y >= 260.0 else VIEWPORT_MARGIN
	var top: float = minf(36.0, maxf(VIEWPORT_MARGIN, vp.y - MIN_PANEL_HEIGHT - bottom_margin))
	var available: float = vp.y - top - bottom_margin
	var height: float = maxf(1.0, minf(PANEL_MAX_HEIGHT, available))
	offset_top = top
	offset_bottom = top + height


func _setup_crt_frosted_styles() -> void:
	# 1. Frosted Glass / Retro CRT scanner container style
	var panel_style := StyleBoxFlat.new()
	panel_style.bg_color = Color(0.06, 0.09, 0.11, 0.92) # translucent dark frosted glass
	panel_style.border_color = Color("#2A9D8F")           # retro phosphor cyan border
	panel_style.border_width_left = 2
	panel_style.border_width_top = 2
	panel_style.border_width_right = 2
	panel_style.border_width_bottom = 2
	panel_style.corner_radius_top_left = 12
	panel_style.corner_radius_top_right = 12
	panel_style.corner_radius_bottom_left = 12
	panel_style.corner_radius_bottom_right = 12
	panel_style.shadow_color = Color(0, 0, 0, 0.45)
	panel_style.shadow_size = 12
	panel_style.content_margin_left = 16
	panel_style.content_margin_top = 14
	panel_style.content_margin_right = 16
	panel_style.content_margin_bottom = 14
	add_theme_stylebox_override("panel", panel_style)

	# 2. Organic liquid pill meters
	_style_liquid_meter(bar_energy, Color("#F4A261"))    # Warm honey
	_style_liquid_meter(bar_hunger, Color("#E63946"))    # Soft strawberry
	_style_liquid_meter(bar_fatigue, Color("#7209B7"))   # Lavender twilight
	_style_liquid_meter(bar_curiosity, Color("#2A9D8F")) # Mint green


func _style_liquid_meter(bar: ProgressBar, liquid_color: Color) -> void:
	if not bar:
		return
	bar.custom_minimum_size = Vector2(110, 16)
	bar.show_percentage = false

	# Background pill track with dark inset depth
	var bg := StyleBoxFlat.new()
	bg.bg_color = Color(0.03, 0.05, 0.06, 0.85)
	bg.border_color = Color(0.18, 0.28, 0.26, 0.7)
	bg.border_width_left = 1
	bg.border_width_top = 1
	bg.border_width_right = 1
	bg.border_width_bottom = 1
	bg.corner_radius_top_left = 8
	bg.corner_radius_top_right = 8
	bg.corner_radius_bottom_left = 8
	bg.corner_radius_bottom_right = 8
	bar.add_theme_stylebox_override("background", bg)

	# Liquid fill
	var fill := StyleBoxFlat.new()
	fill.bg_color = liquid_color
	fill.corner_radius_top_left = 8
	fill.corner_radius_top_right = 8
	fill.corner_radius_bottom_left = 8
	fill.corner_radius_bottom_right = 8
	bar.add_theme_stylebox_override("fill", fill)


func _style_scrollbar() -> void:
	if not scroll_box:
		return
	var vbar := scroll_box.get_v_scroll_bar()
	if not vbar:
		return
	vbar.custom_minimum_size.x = 6.0

	var track := StyleBoxFlat.new()
	track.bg_color = Color(0.03, 0.05, 0.06, 0.45)
	track.set_corner_radius_all(3)
	track.content_margin_left = 6
	vbar.add_theme_stylebox_override("scroll", track)
	vbar.add_theme_stylebox_override("scroll_focus", track)

	for state_pair in [
		["grabber", Color(0.165, 0.616, 0.561, 0.78)],
		["grabber_highlight", Color("#2A9D8F")],
		["grabber_pressed", Color(0.22, 0.72, 0.66, 1.0)],
	]:
		var g := StyleBoxFlat.new()
		g.bg_color = state_pair[1]
		g.set_corner_radius_all(3)
		vbar.add_theme_stylebox_override(state_pair[0], g)


func _process(delta: float) -> void:
	if visible:
		_anim_time += delta
		queue_redraw()


func _draw() -> void:
	if not visible:
		return

	var panel_size := size

	# Subtle retro CRT horizontal scanlines
	for y in range(8, int(panel_size.y) - 8, 4):
		draw_line(
			Vector2(6, y),
			Vector2(panel_size.x - 6, y),
			Color(0.16, 0.61, 0.56, 0.05),
			1.0
		)

	# Frosted glass specular sheen curve (top-left gloss arc)
	var sheen_pts := PackedVector2Array([
		Vector2(12, 12),
		Vector2(panel_size.x * 0.45, 12),
		Vector2(panel_size.x * 0.25, 34),
		Vector2(12, 34),
	])
	draw_colored_polygon(sheen_pts, Color(1.0, 1.0, 1.0, 0.04))

	# Phosphor power indicator dot (top-left decorative bezel margin, clear of text and scrollbar)
	var led_pos := Vector2(10, 9)
	var pulse := sin(_anim_time * 3.5) * 0.2 + 0.8
	draw_circle(led_pos, 4.0 * pulse, Color(0.16, 0.61, 0.56, 0.35))
	draw_circle(led_pos, 2.2, Color("#2A9D8F"))


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F1:
			toggle_overlay()


func toggle_overlay() -> void:
	is_visible_overlay = not is_visible_overlay
	visible = is_visible_overlay
	overlay_toggled.emit(is_visible_overlay)
	if visible and not _last_state.is_empty():
		update_telemetry(_last_state)


func update_telemetry(state: Dictionary) -> void:
	_last_state = state
	if not visible:
		return

	var moch: Dictionary = state.get("mochling", {})
	var dbg = state.get("debug_telemetry")
	var actor: Dictionary = state.get("inspected_actor", {})
	var subject := "%s [%s]\n" % [actor.get("name", ""), actor.get("id", "")] if not actor.is_empty() else ""
	$Scroll/VBox/HeaderLabel.text = subject + ("Science scanner" if not state.has("inspected_actor") or not actor.is_empty() else "No creature selected")
	# A new actor may not have made its first decision. Clear the previous
	# actor's readings before filling any fields present in this snapshot.
	for meter in [bar_energy, bar_hunger, bar_fatigue, bar_curiosity]:
		if meter: meter.value = 0
	if lbl_working_state: lbl_working_state.text = ""
	if lbl_model: lbl_model.text = "No decision telemetry yet." if not moch.is_empty() else ""
	if lbl_latency: lbl_latency.text = ""
	if lbl_probs: lbl_probs.text = ""

	# Physiology liquid meters
	if moch.has("body"):
		var b: Dictionary = moch["body"]
		if bar_energy: bar_energy.value = float(b.get("energy", 0.0)) * 100.0
		if bar_hunger: bar_hunger.value = float(b.get("hunger", 0.0)) * 100.0
		if bar_fatigue: bar_fatigue.value = float(b.get("fatigue", 0.0)) * 100.0
		if bar_curiosity: bar_curiosity.value = float(b.get("curiosity", 0.0)) * 100.0

	# Working state
	if moch.has("working_state") and lbl_working_state:
		var ws: Dictionary = moch["working_state"]
		var last_act: String = str(ws.get("last_action", "none")).to_upper()
		var s_shape: String = str(ws.get("last_target_shape", ""))
		var s_color: String = str(ws.get("last_target_color", ""))
		var target_str := (s_color + " " + s_shape).strip_edges()
		if target_str == "": target_str = "none"
		var outcome: String = str(ws.get("last_outcome_status", "none"))
		var insp: String = "yes" if ws.get("recently_inspected", false) else "no"
		var cont: String = "yes" if ws.get("contact_state", false) else "no"
		var age: int = int(ws.get("ticks_since_action", 0))

		# `ticks_since_action` is a NEURAL INPUT: selection.py masks a repeated LOOK
		# with `working.ticks_since_action <= 1`, so its value must never change here.
		# What it counts is narrower than "age" or "time since anything happened":
		# mochi/perception/working_state.py::update_working_state() attributes each
		# decision to the EXECUTED verb on success and to the PROPOSED verb otherwise,
		# then sets `0 if effective_verb != WAIT else previous + 1`. So the number is a
		# run length of consecutive decisions attributed to WAIT. A body-gated decision
		# attributes the proposal (usually APPROACH), which resets it to 0 -- which is
		# why an exhausted creature shows a streak of 0 for the whole episode. Label it
		# for exactly that, and name the active body gate beside it, which is where the
		# elapsed inaction is actually recorded.
		lbl_working_state.text = "Last: %s %s\nOutcome: %s | Inspected: %s\nContact: %s | WAIT streak: %d ticks" % [
			last_act, target_str, outcome, insp, cont, age
		]
		if bool(moch.get("is_exhausted", false)):
			lbl_working_state.text += "\nBody gate: exhausted (%d ticks)" % int(moch.get("exhausted_ticks", 0))
		elif bool(moch.get("is_resting", false)):
			lbl_working_state.text += "\nBody gate: resting (%d ticks)" % int(moch.get("rest_ticks", 0))
		var exec_source: String = str(moch.get("execution_source", ""))
		var exec_act = moch.get("executed_action", null)
		if exec_source == "physiology" or (exec_act is Dictionary and not exec_act.is_empty()):
			var exec_verb: String = "WAIT"
			if exec_act is Dictionary:
				exec_verb = str(exec_act.get("verb", "wait")).to_upper()
			lbl_working_state.text += "\nExecution: %s (source: %s)" % [exec_verb, (exec_source if exec_source != "" else "physiology")]

	# Debug telemetry
	if dbg and dbg is Dictionary:
		if lbl_model:
			var raw_params = dbg.get("trainable_parameters", "852k")
			var params_str := "%d" % int(raw_params) if (raw_params is float or raw_params is int) else str(raw_params)
			lbl_model.text = "Model: %s\nParams: %s (Frozen: 27M, Bridge: 3.25 MB)" % [
				str(dbg.get("model_name", "MochiCausalBrain")),
				params_str
			]
		if lbl_latency:
			var expl_str := "YES" if dbg.get("exploration_fired", false) else "NO"
			lbl_latency.text = "CPU Latency: %.1f ms | Expl: %s (p=%.2f)" % [
				float(dbg.get("decision_latency_ms", 0.0)),
				expl_str,
				float(dbg.get("exploration_probability", 0.0))
			]

		if lbl_probs:
			var raw_p: Dictionary = dbg.get("raw_verb_probs", {})
			var post_p: Dictionary = dbg.get("post_mask_verb_probs", {})
			var mask: Dictionary = dbg.get("valid_verb_mask", {})

			var verbs: Array = post_p.keys()
			if verbs.is_empty():
				verbs = ["look", "approach", "retreat", "eat", "wait"]

			var text := "[b]Verb Probabilities (Raw -> Post-Mask):[/b]\n"
			for verb in verbs:
				var r := float(raw_p.get(verb, 0.0))
				var p := float(post_p.get(verb, 0.0))
				var m: bool = bool(mask.get(verb, true))
				var col := "#90E0EF" if m else "#6C757D"
				text += "[color=%s]%s[/color]: %.2f -> [b]%.2f[/b] %s\n" % [
					col, str(verb).to_upper(), r, p, ("" if m else "(masked)")
				]

			if dbg.has("last_caretaker_utterance") and dbg["last_caretaker_utterance"] != null:
				text += "\n[b]Language Telemetry:[/b]\n"
				text += "Caretaker: \"%s\"\n" % str(dbg["last_caretaker_utterance"])
				if dbg.has("last_mochi_utterance") and dbg["last_mochi_utterance"] != null:
					text += "Mochi: \"%s\"\n" % str(dbg["last_mochi_utterance"])
				text += "Context Tokens: %d\n" % int(dbg.get("context_token_count", 0))
				if dbg.has("paired_prob_deltas") and dbg["paired_prob_deltas"] != null:
					var deltas: Dictionary = dbg["paired_prob_deltas"]
					text += "[b]Paired ΔP (Text vs Ablated):[/b]\n"
					for k in deltas.keys():
						var val: float = float(deltas[k])
						var sign_str := "+" if val >= 0.0 else ""
						text += "%s: %s%.3f\n" % [k, sign_str, val]

			lbl_probs.text = text
