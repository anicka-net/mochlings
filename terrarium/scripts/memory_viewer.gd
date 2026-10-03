extends PanelContainer

# Episodic engram memory bank visualizer

var is_visible_viewer: bool = false

@onready var lbl_header: Label = $VBox/HeaderLabel
@onready var container_cards: VBoxContainer = $VBox/Scroll/CardsContainer


func _ready() -> void:
	visible = is_visible_viewer


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F2:
			toggle_viewer()


func toggle_viewer() -> void:
	is_visible_viewer = not is_visible_viewer
	visible = is_visible_viewer


func update_memories(state: Dictionary) -> void:
	if not visible:
		return

	var moch: Dictionary = state.get("mochling", {})
	var mem_count := int(moch.get("memory_bank_count", 0))
	var retrieved_list: Array = moch.get("retrieved_memories", [])
	var retrieved_ids := []
	for r in retrieved_list:
		if r is Dictionary and r.has("id"):
			retrieved_ids.append(r["id"])

	var recent_engrams: Array = state.get("recent_engrams", [])

	if lbl_header:
		lbl_header.text = "Episodic Engram Bank: %d engrams stored (Retrieved: %d)" % [
			mem_count, retrieved_ids.size()
		]

	if not container_cards:
		return

	# Clear previous cards
	for child in container_cards.get_children():
		child.queue_free()

	if recent_engrams.is_empty():
		var empty_lbl := Label.new()
		empty_lbl.text = "No episodic engrams formed yet.\nMochling forms memories after sampling objects."
		empty_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		container_cards.add_child(empty_lbl)
		return

	for eng in recent_engrams:
		var eid: String = str(eng.get("id", ""))
		var cue: String = str(eng.get("cue", "object"))
		var action: String = str(eng.get("action", "")).to_upper()
		var out: Dictionary = eng.get("outcome", {})
		var status: String = str(out.get("status", "")).to_upper()
		var d_hunger := float(out.get("delta_hunger", 0.0))
		var d_energy := float(out.get("delta_energy", 0.0))
		var salience := float(eng.get("salience", 0.0))
		var ret_count := int(eng.get("retrieval_count", 0))

		var is_active := eid in retrieved_ids

		var card := PanelContainer.new()
		var card_box := VBoxContainer.new()
		card.add_child(card_box)

		# Header line: [eng_00000000] red circle -> EAT [ACTIVE RETRIEVAL]
		var title_lbl := Label.new()
		var active_badge := " [ACTIVE RETRIEVAL]" if is_active else ""
		title_lbl.text = "[%s] %s -> %s %s" % [eid.substr(0, 8), cue, action, active_badge]
		if is_active:
			title_lbl.modulate = Color("#FFE066")
		card_box.add_child(title_lbl)

		# Detail line
		var detail_lbl := Label.new()
		var hung_text := "%.2f hunger" % d_hunger if d_hunger != 0.0 else "0.0 hunger"
		detail_lbl.text = "Outcome: %s | ΔH: %s | Salience: %.2f | Retrieved: %dx" % [
			status, hung_text, salience, ret_count
		]
		detail_lbl.modulate = Color("#CED4DA")
		card_box.add_child(detail_lbl)

		container_cards.add_child(card)
