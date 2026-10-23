extends HBoxContainer

signal command_requested(cmd: Dictionary)

var _archive_button: Button
var _collection_button: Button
var _confirm: ConfirmationDialog
var _collection: AcceptDialog
var _error: AcceptDialog
var _rows: VBoxContainer
var _archive_target: String = ""
var _metadata: Dictionary = {}
var _signature: String = ""

func _init() -> void:
	name = "CollectionControl"
	visible = false
	_archive_button = Button.new()
	_archive_button.text = "Archive selected"
	_archive_button.disabled = true
	add_child(_archive_button)
	_collection_button = Button.new()
	_collection_button.text = "Collection (0)"
	add_child(_collection_button)
	_confirm = ConfirmationDialog.new()
	_confirm.title = "Archive Mochling"
	_confirm.ok_button_text = "Archive safely"
	_confirm.dialog_autowrap = true
	_confirm.min_size = Vector2i(420, 160)
	add_child(_confirm)
	_confirm.confirmed.connect(func(): command_requested.emit({"command": "archive_mochling", "mochling_id": _archive_target}))
	_collection = AcceptDialog.new()
	_collection.title = "Mochling collection"
	_collection.ok_button_text = "Close"
	_collection.min_size = Vector2i(430, 300)
	add_child(_collection)
	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size = Vector2(410, 220)
	_collection.add_child(scroll)
	_rows = VBoxContainer.new()
	_rows.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.add_child(_rows)
	_error = AcceptDialog.new()
	_error.title = "Collection action could not complete"
	_error.dialog_autowrap = true
	_error.min_size = Vector2i(420, 140)
	add_child(_error)
	_collection_button.pressed.connect(func(): _collection.popup_centered())

func update_collection(projected: Dictionary) -> void:
	var family = projected.get("family", {})
	var archive = family.get("archive", {}) if family is Dictionary else {}
	_metadata = archive if archive is Dictionary else {}
	visible = not _metadata.is_empty()
	if not visible:
		_confirm.hide()
		_collection.hide()
		return
	var selected = projected.get("inspected_actor", {})
	var selected_id: String = str(selected.get("id", "")) if selected is Dictionary else ""
	_archive_button.disabled = true
	_archive_button.tooltip_text = "Select a Mochling"
	for candidate in _metadata.get("candidates", []):
		if candidate is Dictionary and str(candidate.get("id", "")) == selected_id:
			_archive_button.disabled = not bool(candidate.get("allowed", false))
			_archive_button.tooltip_text = str(candidate.get("reason", ""))
			# The target is captured when the confirmation opens, not when its button is pressed later.
			if not _confirm.visible:
				_archive_target = selected_id
				_confirm.dialog_text = "Archive %s?\n\nTheir body, genome, memories and controller state will be saved and paused. Return them when there is space. No time passes for an archived Mochling. A recovery save is written first. Use Ctrl+S to update your usual habitat save too." % str(candidate.get("name", selected_id))
	var actors = _metadata.get("actors", [])
	_collection_button.text = "Collection (%d)" % actors.size()
	var signature := JSON.stringify([actors, _metadata.get("can_restore", false), _metadata.get("restore_reason", "")])
	if signature != _signature:
		_signature = signature
		_rebuild_rows(actors)

func _ready() -> void:
	_archive_button.pressed.connect(func():
		if not _archive_button.disabled:
			_confirm.popup_centered()
	)

func _rebuild_rows(actors: Array) -> void:
	for child in _rows.get_children():
		_rows.remove_child(child)
		child.queue_free()
	var info := Label.new()
	info.text = "Saved and paused. Return a Mochling when there is room.
Ctrl+S saves this habitat and collection for Ctrl+L next time."
	info.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_rows.add_child(info)
	if not bool(_metadata.get("can_restore", false)):
		var reason := Label.new()
		reason.text = str(_metadata.get("restore_reason", ""))
		reason.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		_rows.add_child(reason)
	if actors.is_empty():
		var empty := Label.new()
		empty.text = "Your collection is empty."
		_rows.add_child(empty)
	for actor in actors:
		if not actor is Dictionary:
			continue
		var row := HBoxContainer.new()
		_rows.add_child(row)
		var label := Label.new()
		label.text = "%s · G%d" % [str(actor.get("name", actor.get("id", ""))), int(actor.get("generation", 0))]
		label.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
		label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		label.tooltip_text = label.text
		row.add_child(label)
		var button := Button.new()
		button.text = "Return"
		button.disabled = not bool(_metadata.get("can_restore", false))
		button.tooltip_text = str(_metadata.get("restore_reason", ""))
		var actor_id: String = str(actor.get("id", ""))
		button.pressed.connect(func(): command_requested.emit({"command": "restore_mochling", "mochling_id": actor_id}))
		row.add_child(button)

func show_error(message: String) -> void:
	_error.dialog_text = message
	_error.popup_centered()
