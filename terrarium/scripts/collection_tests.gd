extends SceneTree
var commands: Array = []

func _init() -> void:
	_run.call_deferred()

func _run() -> void:
	var widget = load("res://scripts/collection_control.gd").new()
	root.add_child(widget)
	await process_frame
	widget.command_requested.connect(func(cmd): commands.append(cmd))
	var state := {"inspected_actor": {"id": "mochi-2"}, "family": {"archive": {
		"actors": [{"id": "mochi-3", "name": "Noru", "generation": 1}],
		"candidates": [{"id": "mochi-1", "name": "Anchor", "allowed": false, "reason": "Founder stays"},
			{"id": "mochi-2", "name": "Maeni", "allowed": true, "reason": ""}],
		"can_restore": true, "restore_reason": ""}}}
	widget.update_collection(state)
	assert(not widget._archive_button.disabled)
	widget._archive_button.pressed.emit()
	assert(widget._confirm.visible and commands.is_empty())
	state.inspected_actor.id = "mochi-1"
	widget.update_collection(state)
	assert(widget._archive_button.disabled)
	widget._confirm.confirmed.emit()
	assert(commands == [{"command": "archive_mochling", "mochling_id": "mochi-2"}])
	widget._confirm.hide()
	widget._rows.get_child(widget._rows.get_child_count() - 1).get_child(1).pressed.emit()
	assert(commands[-1] == {"command": "restore_mochling", "mochling_id": "mochi-3"})
	state.family.archive.can_restore = false
	state.family.archive.restore_reason = "Habitat full"
	widget.update_collection(state)
	assert(widget._rows.get_child(widget._rows.get_child_count() - 1).get_child(1).disabled)
	widget.show_error("Disk full")
	assert(widget._error.visible and widget._error.dialog_text == "Disk full")
	widget.update_collection({})
	assert(not widget.visible and not widget._collection.visible)
	print("[ALL PASS] COLLECTION VALIDATOR")
	quit(0)
