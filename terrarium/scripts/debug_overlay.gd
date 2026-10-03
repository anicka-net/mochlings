extends PanelContainer

# Science and cognitive telemetry inspection overlay

var is_visible_overlay: bool = false

@onready var lbl_model: Label = $VBox/ModelInfoLabel
@onready var lbl_latency: Label = $VBox/LatencyLabel
@onready var lbl_probs: RichTextLabel = $VBox/ActionProbsText
@onready var lbl_working_state: Label = $VBox/WorkingStateLabel
@onready var bar_energy: ProgressBar = $VBox/PhysioGrid/EnergyBar
@onready var bar_hunger: ProgressBar = $VBox/PhysioGrid/HungerBar
@onready var bar_fatigue: ProgressBar = $VBox/PhysioGrid/FatigueBar
@onready var bar_curiosity: ProgressBar = $VBox/PhysioGrid/CuriosityBar


func _ready() -> void:
	visible = is_visible_overlay


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F1:
			toggle_overlay()


func toggle_overlay() -> void:
	is_visible_overlay = not is_visible_overlay
	visible = is_visible_overlay


func update_telemetry(state: Dictionary) -> void:
	if not visible:
		return

	var moch: Dictionary = state.get("mochling", {})
	var dbg = state.get("debug_telemetry")

	# Physiology
	if moch.has("body"):
		var b: Dictionary = moch["body"]
		if bar_energy: bar_energy.value = float(b.get("energy", 0.0)) * 100.0
		if bar_hunger: bar_hunger.value = float(b.get("hunger", 0.0)) * 100.0
		if bar_fatigue: bar_fatigue.value = float(b.get("fatigue", 0.0)) * 100.0
		if bar_curiosity: bar_curiosity.value = float(b.get("curiosity", 0.0)) * 100.0

	# Working state
	if moch.has("working_state") and lbl_working_state:
		var ws: Dictionary = moch["working_state"]
		lbl_working_state.text = "Target: %s | Contact Steps: %s | Last: %s" % [
			str(ws.get("active_target_id", "none")),
			str(ws.get("consecutive_contact_steps", 0)),
			str(ws.get("last_outcome_status", "none"))
		]

	# Debug telemetry
	if dbg and dbg is Dictionary:
		if lbl_model:
			lbl_model.text = "Model: %s\nParams: %s (Frozen: 27M, Bridge: 3.25 MB)" % [
				str(dbg.get("model_name", "MochiCausalBrain")),
				str(dbg.get("trainable_parameters", "852k"))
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

			var text := "[b]Verb Probabilities (Raw -> Post-Mask):[/b]\n"
			for verb in ["look", "approach", "eat", "interact", "sleep", "wait"]:
				var r := float(raw_p.get(verb, 0.0))
				var p := float(post_p.get(verb, 0.0))
				var m: bool = bool(mask.get(verb, true))
				var col := "#90E0EF" if m else "#6C757D"
				text += "[color=%s]%s[/color]: %.2f -> [b]%.2f[/b] %s\n" % [
					col, verb.to_upper(), r, p, ("" if m else "[dim](masked)[/dim]")
				]
			lbl_probs.text = text
