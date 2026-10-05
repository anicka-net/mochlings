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
		var last_act: String = str(ws.get("last_action", "none")).to_upper()
		var s_shape: String = str(ws.get("last_target_shape", ""))
		var s_color: String = str(ws.get("last_target_color", ""))
		var target_str := (s_color + " " + s_shape).strip_edges()
		if target_str == "": target_str = "none"
		var outcome: String = str(ws.get("last_outcome_status", "none"))
		var insp: String = "yes" if ws.get("recently_inspected", false) else "no"
		var cont: String = "yes" if ws.get("contact_state", false) else "no"
		var age: int = int(ws.get("ticks_since_action", 0))

		lbl_working_state.text = "Last: %s %s\nOutcome: %s | Inspected: %s\nContact: %s | Age: %d ticks" % [
			last_act, target_str, outcome, insp, cont, age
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

			# Derive verb list from backend telemetry keys if available, else standard vocabulary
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
					col, str(verb).to_upper(), r, p, ("" if m else "[dim](masked)[/dim]")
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
