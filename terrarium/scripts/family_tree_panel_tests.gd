extends SceneTree

# Headless validator for the Family Tree & Morph Codex panel.
# Run with: godot --headless --path terrarium -s res://scripts/family_tree_panel_tests.gd
#
# Covers:
# - Multi-generation tree rendering (G0 founders + G1 child + G2 grandchild
#   + archived ancestor), parent lines and archived tags
# - Tab switching between "tree" and "codex" (API + toggle buttons)
# - Morph Codex counts (patterns, ears, tails, coats) matching observed actors
# - Select / Restore buttons emitting the right signals with the right IDs
# - Session-scoped discovery persistence and world_id reset
# - Integrated wiring: FamilyUI "Tree & Codex" button opens the panel in main

const PanelScript = preload("res://scripts/family_tree_panel.gd")

var _passes: int = 0
var _failures: int = 0


func _assert(cond: bool, msg: String) -> void:
	if cond:
		_passes += 1
		print("  [PASS] ", msg)
	else:
		_failures += 1
		printerr("  [FAIL] ", msg)


func _init() -> void:
	print("====================================================================")
	print(" FAMILY TREE & MORPH CODEX VALIDATOR")
	print("====================================================================")
	call_deferred("_run_all")


func _actor(id: String, actor_name: String, gen: int, parents: Array,
		base_color: String, pattern: String, ear: String, tail: String) -> Dictionary:
	return {
		"id": id,
		"name": actor_name,
		"state": {"appearance": {
			"base_color": base_color,
			"pattern_type": pattern,
			"ear_shape": ear,
			"tail_shape": tail,
		}},
		"lineage": {"generation": gen, "parent_ids": parents},
	}


func _clover() -> Dictionary:
	return _actor("mochi-1", "Clover", 0, [], "#FFDFD3", "dappled", "tuft", "puff")


func _pippin() -> Dictionary:
	return _actor("mochi-2", "Pippin", 0, [], "#A5D8F3", "striped", "round", "slim")


func _maple() -> Dictionary:
	return _actor("mochi-3", "Maple", 1, ["mochi-1", "mochi-2"], "#9CDCB4", "saddle", "floppy", "curled")


func _pip() -> Dictionary:
	return _actor("mochi-4", "Pip", 2, ["mochi-3"], "#F4A6C1", "starry", "tuft", "slim")


func _elder_entry() -> Dictionary:
	return {
		"id": "mochi-9",
		"name": "Elder",
		"generation": 0,
		"parent_ids": [],
		"appearance": {
			"base_color": "#FFDFD3",
			"pattern_type": "dappled",
			"ear_shape": "tuft",
			"tail_shape": "puff",
		},
	}


func _full_world() -> Dictionary:
	return {
		"world_id": "w-tree",
		"player": {"last_utterance": null},
		"entities": [],
		"mochlings": [_clover(), _pippin(), _maple(), _pip()],
		"family": {"archive": {"entries": [_elder_entry()]}},
	}


func _run_all() -> void:
	var panel: Control = PanelScript.new()
	root.add_child(panel)
	await process_frame

	_test_panel_basics(panel)
	_test_partial_discovery(panel)
	await _test_multi_generation_tree(panel)
	_test_tab_switching(panel)
	_test_codex_counts(panel)
	await _test_select_and_restore_signals(panel)
	await _test_discovery_persistence_and_world_reset(panel)
	_test_empty_state(panel)

	panel.queue_free()
	await process_frame

	await _test_integrated_main_wiring()

	print("====================================================================")
	print(" FAMILY TREE SUMMARY: %d passed, %d failed" % [_passes, _failures])
	print("====================================================================")
	quit(1 if _failures > 0 else 0)


func _test_panel_basics(panel: Control) -> void:
	print("--- Test 1: panel basics ---")
	_assert(panel.name == "FamilyTreePanel", "panel node is named FamilyTreePanel")
	_assert(not panel.visible, "panel starts hidden")
	_assert(panel.custom_minimum_size.x >= 540.0 and panel.custom_minimum_size.y >= 360.0,
		"panel has a ~560x380 minimum size, got %s" % str(panel.custom_minimum_size))
	var style: StyleBoxFlat = panel.get_theme_stylebox("panel")
	_assert(style.bg_color == Color(0.11, 0.145, 0.12, 0.96), "mossy-stone background color")
	_assert(style.border_color == Color("#5B6D54"), "mossy border color")
	_assert(style.get_corner_radius(CORNER_TOP_LEFT) == 10, "corner radius 10")
	_assert(panel.get_active_tab() == "tree", "default active tab is tree")
	panel.open_panel()
	_assert(panel.visible, "open_panel makes the panel visible")
	_assert(panel.get_active_tab() == "tree", "open_panel() defaults to the tree tab")
	_assert(panel.get_tree_node_count() == 0, "no tree nodes before any world state")
	var title: Label = panel.get_node("RootVBox/HeaderRow/LblTitle")
	_assert(title.text == "Family Tree & Morph Codex", "header title text")
	var close_btn: Button = panel.get_node("RootVBox/HeaderRow/BtnClose")
	_assert(close_btn.text == "Close", "close button present")
	close_btn.pressed.emit()
	_assert(not panel.visible, "close button hides the panel")


func _test_partial_discovery(panel: Control) -> void:
	print("--- Test 2: partial discovery from a single founder ---")
	var partial := {"world_id": "w-tree", "mochlings": [_clover()], "family": {}}
	panel.update_from_state(partial, "mochi-1")
	var summary: Dictionary = panel.get_codex_summary()
	_assert(int(summary["patterns"]["count"]) == 1 and int(summary["patterns"]["total"]) == 4,
		"one pattern discovered of 4, got %s" % str(summary["patterns"]))
	_assert(int(summary["ears"]["count"]) == 1 and int(summary["ears"]["total"]) == 3,
		"one ear shape discovered of 3, got %s" % str(summary["ears"]))
	_assert(int(summary["tails"]["count"]) == 1 and int(summary["tails"]["total"]) == 3,
		"one tail shape discovered of 3, got %s" % str(summary["tails"]))
	_assert(int(summary["coats"]["count"]) == 1, "one coat swatch observed")
	var codex_text := _codex_visible_text(panel)
	_assert("???" in codex_text, "undiscovered morphs render as ???")
	_assert("Coat Patterns  1 / 4" in codex_text, "pattern count line shows 1 / 4")


func _test_multi_generation_tree(panel: Control) -> void:
	print("--- Test 3: multi-generation tree rendering ---")
	panel.update_from_state(_full_world(), "mochi-3")
	await process_frame

	_assert(panel.get_tree_node_count() == 5, "five tree nodes (4 live + 1 archived), got %d" % panel.get_tree_node_count())
	var rows := panel.get_node("RootVBox/TreeTab/TreeScroll/TreeRows")
	_assert(rows.get_child_count() == 3, "three generation rows (G0, G1, G2), got %d" % rows.get_child_count())
	_assert(panel.get_node_or_null("RootVBox/TreeTab/TreeScroll/TreeRows/GenRowG0") != null, "G0 row exists")
	_assert(panel.get_node_or_null("RootVBox/TreeTab/TreeScroll/TreeRows/GenRowG1") != null, "G1 row exists")
	_assert(panel.get_node_or_null("RootVBox/TreeTab/TreeScroll/TreeRows/GenRowG2") != null, "G2 row exists")

	# G0 holds Clover + Pippin live and the archived Elder
	var g0_cards: HBoxContainer = panel.get_node("RootVBox/TreeTab/TreeScroll/TreeRows/GenRowG0/CardsG0")
	_assert(g0_cards.get_child_count() == 3, "G0 row holds 3 cards, got %d" % g0_cards.get_child_count())

	var clover_card: PanelContainer = panel.get_node("RootVBox/TreeTab/TreeScroll/TreeRows/GenRowG0/CardsG0/Card_mochi-1")
	_assert(_card_text(clover_card).contains("Clover"), "founder card shows the name")
	_assert(_card_text(clover_card).contains("Founder"), "founder card shows Founder lineage")
	_assert(_card_text(clover_card).contains("dappled · tuft · puff"), "founder card shows the compact trait line")

	var maple_card: PanelContainer = panel.get_node("RootVBox/TreeTab/TreeScroll/TreeRows/GenRowG1/CardsG1/Card_mochi-3")
	_assert(_card_text(maple_card).contains("from: Clover & Pippin"), "child card shows parent names")

	var elder_card: PanelContainer = panel.get_node("RootVBox/TreeTab/TreeScroll/TreeRows/GenRowG0/CardsG0/Card_mochi-9")
	_assert(_card_text(elder_card).contains("Elder (archived)"), "archived ancestor tagged (archived)")
	var elder_btn := _card_action_button(elder_card)
	_assert(elder_btn.text == "Restore", "archived ancestor offers a Restore button")

	# Selection highlight: mochi-3 is selected, its card border is warm gold.
	var sel_style: StyleBoxFlat = maple_card.get_theme_stylebox("panel")
	_assert(sel_style.border_color == Color("#DFAC5A"), "selected card border is warm gold")
	var other_style: StyleBoxFlat = clover_card.get_theme_stylebox("panel")
	_assert(other_style.border_color == Color("#5B6D54"), "unselected card border stays mossy")

	# Coat swatch present on every card
	for card in [clover_card, maple_card, elder_card]:
		var swatch: ColorRect = _card_swatch(card)
		_assert(swatch != null and swatch.custom_minimum_size == Vector2(14, 14),
			"card carries a 14x14 coat swatch")


func _test_tab_switching(panel: Control) -> void:
	print("--- Test 4: tab switching ---")
	panel.open_panel("codex")
	_assert(panel.get_active_tab() == "codex", "open_panel('codex') switches to the codex tab")
	_assert(panel.get_node("RootVBox/CodexTab").visible, "codex tab visible after switch")
	_assert(not panel.get_node("RootVBox/TreeTab").visible, "tree tab hidden after switch")

	# Toggle buttons also drive switching.
	var tree_btn: Button = panel.get_node("RootVBox/HeaderRow/BtnTabTree")
	tree_btn.set_pressed_no_signal(true)
	tree_btn.toggled.emit(true)
	_assert(panel.get_active_tab() == "tree", "Family Tree toggle returns to the tree tab")
	_assert(panel.get_node("RootVBox/TreeTab").visible, "tree tab visible again")

	var codex_btn: Button = panel.get_node("RootVBox/HeaderRow/BtnTabCodex")
	codex_btn.set_pressed_no_signal(true)
	codex_btn.toggled.emit(true)
	_assert(panel.get_active_tab() == "codex", "Morph Codex toggle switches to the codex tab")
	panel.open_panel("tree")
	_assert(panel.get_active_tab() == "tree", "open_panel('tree') returns to tree")


func _test_codex_counts(panel: Control) -> void:
	print("--- Test 5: morph codex counts match observed actors ---")
	panel.open_panel("codex")
	var summary: Dictionary = panel.get_codex_summary()
	_assert(int(summary["patterns"]["count"]) == 4 and int(summary["patterns"]["total"]) == 4,
		"all 4 coat patterns discovered, got %s" % str(summary["patterns"]))
	_assert(summary["patterns"]["discovered"].size() == 4
		and "dappled" in summary["patterns"]["discovered"]
		and "striped" in summary["patterns"]["discovered"]
		and "saddle" in summary["patterns"]["discovered"]
		and "starry" in summary["patterns"]["discovered"],
		"discovered pattern list is complete, got %s" % str(summary["patterns"]["discovered"]))
	_assert(int(summary["ears"]["count"]) == 3 and int(summary["ears"]["total"]) == 3,
		"all 3 ear shapes discovered, got %s" % str(summary["ears"]))
	_assert(int(summary["tails"]["count"]) == 3 and int(summary["tails"]["total"]) == 3,
		"all 3 tail shapes discovered, got %s" % str(summary["tails"]))
	# Unique coats: Clover #FFDFD3, Pippin #A5D8F3, Maple #9CDCB4, Pip #F4A6C1,
	# Elder duplicates Clover's coat -> 4 unique swatches.
	_assert(int(summary["coats"]["count"]) == 4,
		"4 unique observed coat swatches, got %s" % str(summary["coats"]))
	var codex_text := _codex_visible_text(panel)
	_assert(not ("???" in codex_text), "no undiscovered placeholders remain in a complete codex")
	_assert("Observed Coat Swatches  4" in codex_text, "coat swatch section header shows 4")
	_assert("#A5D8F3" in codex_text, "coat hex labels render for observed colors")
	var swatch_sizes := _codex_swatch_sizes(panel)
	_assert(swatch_sizes.size() == 4 and swatch_sizes.all(func(s: Vector2): return s == Vector2(18, 18)),
		"coat swatches are 18x18, got %s" % str(swatch_sizes))


func _test_select_and_restore_signals(panel: Control) -> void:
	print("--- Test 6: select / restore buttons emit the right signals ---")
	panel.open_panel("tree")
	var captured_select: Array = []
	var captured_restore: Array = []
	var on_select := func(mid: String): captured_select.append(mid)
	var on_restore := func(mid: String): captured_restore.append(mid)
	panel.select_actor_requested.connect(on_select)
	panel.restore_actor_requested.connect(on_restore)

	var clover_btn := _card_action_button(panel.get_node("RootVBox/TreeTab/TreeScroll/TreeRows/GenRowG0/CardsG0/Card_mochi-1"))
	clover_btn.pressed.emit()
	await process_frame
	_assert(captured_select == ["mochi-1"], "Select emits select_actor_requested('mochi-1'), got %s" % str(captured_select))

	var elder_btn := _card_action_button(panel.get_node("RootVBox/TreeTab/TreeScroll/TreeRows/GenRowG0/CardsG0/Card_mochi-9"))
	elder_btn.pressed.emit()
	await process_frame
	_assert(captured_restore == ["mochi-9"], "Restore emits restore_actor_requested('mochi-9'), got %s" % str(captured_restore))

	panel.select_actor_requested.disconnect(on_select)
	panel.restore_actor_requested.disconnect(on_restore)


func _test_discovery_persistence_and_world_reset(panel: Control) -> void:
	print("--- Test 7: session-scoped discovery and world_id reset ---")
	# A later snapshot with fewer Mochlings must NOT shrink discovery.
	var reduced := {"world_id": "w-tree", "mochlings": [_clover()], "family": {}}
	panel.update_from_state(reduced, "mochi-1")
	var summary: Dictionary = panel.get_codex_summary()
	_assert(int(summary["patterns"]["count"]) == 4,
		"discovery persists when actors leave the snapshot, got %s" % str(summary["patterns"]))
	_assert(panel.get_tree_node_count() == 1, "tree shrinks to the live actor, got %d" % panel.get_tree_node_count())

	# Explicit clear_codex() resets discovery too.
	panel.clear_codex()
	panel.update_from_state(reduced, "mochi-1")
	_assert(int(panel.get_codex_summary()["patterns"]["count"]) == 1, "clear_codex() resets discovery")

	# A different world_id resets the session-scoped codex.
	var other_world := {"world_id": "w-other", "mochlings": [_pippin()], "family": {}}
	panel.update_from_state(other_world, "mochi-2")
	var reset_summary: Dictionary = panel.get_codex_summary()
	_assert(int(reset_summary["patterns"]["count"]) == 1,
		"world_id change resets codex discovery, got %s" % str(reset_summary["patterns"]))
	_assert(reset_summary["patterns"]["discovered"].has("striped"),
		"new world tracks its own observed morphs")


func _test_empty_state(panel: Control) -> void:
	print("--- Test 8: empty world state ---")
	panel.update_from_state({"world_id": "w-empty", "mochlings": [], "family": {}})
	_assert(panel.get_tree_node_count() == 0, "empty world renders no tree nodes")
	var rows := panel.get_node("RootVBox/TreeTab/TreeScroll/TreeRows")
	_assert(rows.get_child_count() == 1, "empty tree shows a single placeholder row")
	_assert(_codex_visible_text(panel).contains("None observed yet."), "empty codex shows a friendly empty state")


func _test_integrated_main_wiring() -> void:
	print("--- Test 9: integrated wiring in main.tscn ---")
	var main_scene = load("res://scenes/main.tscn")
	if not main_scene:
		_assert(false, "Could not load res://scenes/main.tscn")
		return
	var main_node = main_scene.instantiate()
	root.add_child(main_node)
	await process_frame

	var panel = main_node.get_node_or_null("FamilyTreePanel")
	_assert(panel != null, "main instantiates the FamilyTreePanel")
	if panel == null:
		return
	_assert(not panel.visible, "panel starts hidden in main")

	var fam_ui = main_node.get_node_or_null("FamilyUI")
	_assert(fam_ui != null and fam_ui.has_signal("open_family_tree_requested"),
		"FamilyUI exposes the open_family_tree_requested signal")
	var tree_btn = fam_ui.get_node_or_null("VBox/PairHeaderRow/BtnFamilyTree")
	_assert(tree_btn != null and tree_btn.text == "Tree & Codex",
		"FamilyUI has the compact Tree & Codex button")
	if tree_btn:
		tree_btn.pressed.emit()
		await process_frame
		_assert(panel.visible, "Tree & Codex button opens the panel")

	# World snapshots keep the panel fed with authoritative state.
	var world := _full_world()
	main_node._on_world_state_updated(world)
	await process_frame
	_assert(panel.get_tree_node_count() == 5,
		"panel reflects the world snapshot, got %d" % panel.get_tree_node_count())

	# Select routing: the panel's signal selects the creature in main.
	if _creature_selector_exists(main_node):
		panel.select_actor_requested.emit("mochi-3")
		await process_frame
		_assert(str(main_node.get("_selected_mochling_id")) == "mochi-3",
			"select_actor_requested routes through the creature selector")

	# Close again via the same toggle signal path.
	if tree_btn:
		tree_btn.pressed.emit()
		await process_frame
		_assert(not panel.visible, "Tree & Codex button toggles the panel closed")

	main_node.queue_free()
	await process_frame


func _creature_selector_exists(main_node: Node) -> bool:
	var selector = main_node.get("_creature_selector")
	return selector != null and selector.has_method("select_creature")


# --- helpers -------------------------------------------------------------------

func _card_text(card: PanelContainer) -> String:
	var parts: Array = []
	for node in _walk(card):
		if node is Label:
			parts.append(node.text)
	return " | ".join(parts)


func _walk(node: Node) -> Array:
	var out: Array = [node]
	for child in node.get_children():
		out.append_array(_walk(child))
	return out


func _card_action_button(card: PanelContainer) -> Button:
	var hbox: HBoxContainer = card.get_child(0)
	return hbox.get_child(hbox.get_child_count() - 1) as Button


func _card_swatch(card: PanelContainer) -> ColorRect:
	var hbox: HBoxContainer = card.get_child(0)
	for child in hbox.get_children():
		if child is ColorRect:
			return child
	return null


func _codex_visible_text(panel: Control) -> String:
	var parts: Array = []
	for node in _walk(panel.get_node("RootVBox/CodexTab")):
		if node is Label:
			parts.append(node.text)
	return " | ".join(parts)


func _codex_swatch_sizes(panel: Control) -> Array:
	var sizes: Array = []
	for node in _walk(panel.get_node("RootVBox/CodexTab/CodexScroll/CodexRows/CodexCoatSwatches")):
		if node is ColorRect:
			sizes.append(node.custom_minimum_size)
	return sizes
