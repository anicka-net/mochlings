extends SceneTree

# Headless validator for nonlethal energy exhaustion presentation (cozy-v2).
# Run with: godot --headless --path terrarium -s res://scripts/exhaustion_presentation_tests.gd
# Covers: the care card state line distinguishing hungry/tired/sleeping/exhausted/
# recovering, the authoritative warning line, the cozy-v2 care-pace label, and the
# hand-feed hint when an exhausted Mochling is actually feedable. Presentation
# only: every string shown here comes from the backend view, never inferred.

func _fail(msg: String) -> void:
	print("[FAIL] " + msg)
	# First quit wins: a failed validator must never fall through to quit(0).
	quit(1)

func _init() -> void:
	print("====================================================================")
	print(" EXHAUSTION PRESENTATION VALIDATOR")
	print("====================================================================")

	# (a) EXHAUSTED: body stopped, distinct from resting/sleeping, with warning.
	print("[RUN] (a) EXHAUSTED STATE LINE + WARNING...")
	var card_a = load("res://scripts/care_card.gd").new()
	root.add_child(card_a)
	await process_frame
	card_a.update_care_card(_payload({
		"body": {"energy": 0.0, "hunger": 0.62, "fatigue": 0.31, "curiosity": 0.4},
		"is_sleeping": false, "is_resting": false,
		"is_exhausted": true, "exhausted_ticks": 42, "motor_mode": "stopped",
	}, "Energy exhausted: the body cannot act and recovers slowly on its own"))
	var motor_a: String = card_a.get_motor_text()
	if motor_a.find("exhausted") == -1:
		_fail("(a) state line must say exhausted, got: " + motor_a)
		return
	if motor_a.find("resting (body reflex)") != -1 or motor_a.find("sleeping") != -1:
		_fail("(a) exhaustion must not be presented as fatigue rest or sleep, got: " + motor_a)
		return
	if motor_a.find("42") == -1:
		_fail("(a) exhausted tick counter must be visible, got: " + motor_a)
		return
	if not card_a.is_exhausted_state():
		_fail("(a) is_exhausted_state() must report the body gate")
		return
	if not card_a.is_warning_visible():
		_fail("(a) warning line must be visible while exhausted")
		return
	if card_a.get_warning_text().find("recovers") == -1:
		_fail("(a) warning must explain passive recovery, got: " + card_a.get_warning_text())
		return
	print("  [PASS] (a) exhausted state, tick counter and recovery warning.")
	card_a.queue_free()
	await process_frame

	# (b) RECOVERING: released but still below the exit threshold.
	print("[RUN] (b) RECOVERING STATE LINE...")
	var card_b = load("res://scripts/care_card.gd").new()
	root.add_child(card_b)
	await process_frame
	card_b.update_care_card(_payload({
		"body": {"energy": 0.243, "hunger": 0.6, "fatigue": 0.3, "curiosity": 0.4},
		"is_sleeping": false, "is_resting": false,
		"is_exhausted": false, "exhausted_ticks": 0, "motor_mode": "walking",
		"recovered_from_exhaustion": true,
	}, ""))
	var motor_b: String = card_b.get_motor_text()
	if motor_b.find("recovering") == -1:
		_fail("(b) released low-energy body must read as recovering, got: " + motor_b)
		return
	if card_b.is_exhausted_state():
		_fail("(b) a released body must not report the exhaustion gate")
		return
	if card_b.is_warning_visible():
		_fail("(b) no warning text should be invented when the backend sends none")
		return
	print("  [PASS] (b) recovering state, no invented warning.")
	# A merely low-energy body that was never exhausted must NOT read as recovery.
	card_b.update_care_card(_payload({
		"body": {"energy": 0.10, "hunger": 0.6, "fatigue": 0.3, "curiosity": 0.4},
		"is_sleeping": false, "is_resting": false,
		"is_exhausted": false, "exhausted_ticks": 0, "motor_mode": "walking",
		"recovered_from_exhaustion": false,
	}, ""))
	var motor_b2: String = card_b.get_motor_text()
	if motor_b2.find("recovering") != -1:
		_fail("(b2) low energy alone must not claim recovery, got: " + motor_b2)
		return
	if motor_b2.find("walking") == -1:
		_fail("(b2) an ordinary low-energy body keeps its motor label, got: " + motor_b2)
		return
	print("  [PASS] (b2) low energy without a release transition stays an ordinary label.")
	card_b.queue_free()
	await process_frame

	# (c) FATIGUE REST AND SLEEP STAY DISTINCT FROM EXHAUSTION.
	print("[RUN] (c) REST/SLEEP vs EXHAUSTION...")
	var card_c = load("res://scripts/care_card.gd").new()
	root.add_child(card_c)
	await process_frame
	card_c.update_care_card(_payload({
		"body": {"energy": 0.7, "hunger": 0.3, "fatigue": 0.95, "curiosity": 0.5},
		"is_sleeping": false, "is_resting": true, "rest_ticks": 7,
		"is_exhausted": false, "exhausted_ticks": 0, "motor_mode": "stopped",
	}, ""))
	var motor_c: String = card_c.get_motor_text()
	if motor_c.find("resting (body reflex)") == -1:
		_fail("(c) fatigue rest must keep its own label, got: " + motor_c)
		return
	if motor_c.find("exhausted") != -1:
		_fail("(c) fatigue rest must never be labelled exhausted, got: " + motor_c)
		return
	card_c.update_care_card(_payload({
		"body": {"energy": 0.7, "hunger": 0.3, "fatigue": 0.2, "curiosity": 0.5},
		"is_sleeping": true, "is_resting": true, "rest_ticks": 26,
		"is_exhausted": false, "exhausted_ticks": 0, "motor_mode": "stopped",
	}, ""))
	var motor_c2: String = card_c.get_motor_text()
	if motor_c2.find("sleeping") == -1:
		_fail("(c) genuine sleep must keep its own label, got: " + motor_c2)
		return
	print("  [PASS] (c) resting and sleeping remain distinct from exhaustion.")
	card_c.queue_free()
	await process_frame

	# (d) HUNGRY + TIRED remain visible as numbers, not merged into exhaustion.
	print("[RUN] (d) HUNGRY/TIRED NUMBERS...")
	var card_d = load("res://scripts/care_card.gd").new()
	root.add_child(card_d)
	await process_frame
	card_d.update_care_card(_payload({
		"body": {"energy": 0.55, "hunger": 0.81, "fatigue": 0.77, "curiosity": 0.2},
		"is_sleeping": false, "is_resting": false,
		"is_exhausted": false, "exhausted_ticks": 0, "motor_mode": "idle",
	}, ""))
	if card_d.get_hunger_text().find("81") == -1:
		_fail("(d) hunger must stay readable, got: " + card_d.get_hunger_text())
		return
	if card_d.get_fatigue_text().find("77") == -1:
		_fail("(d) fatigue must stay readable, got: " + card_d.get_fatigue_text())
		return
	if card_d.get_motor_text().find("idle") == -1:
		_fail("(d) an ordinary body keeps its motor label, got: " + card_d.get_motor_text())
		return
	print("  [PASS] (d) hungry/tired are numbers; ordinary motor state unchanged.")
	card_d.queue_free()
	await process_frame

	# (e) COZY-V2 CARE PACE LABEL.
	print("[RUN] (e) COZY-V2 CARE PACE...")
	var card_e = load("res://scripts/care_card.gd").new()
	root.add_child(card_e)
	await process_frame
	card_e.update_care_card(_payload({
		"body": {"energy": 0.5, "hunger": 0.4, "fatigue": 0.2, "curiosity": 0.5},
		"is_exhausted": false, "exhausted_ticks": 0,
	}, "", "cozy-v2"))
	var lbl_e: Label = card_e.get_node("VBox/LblProfile")
	var prof_e: String = lbl_e.text
	if prof_e.find("nonlethal exhaustion") == -1:
		_fail("(e) cozy-v2 must be named as the profile with nonlethal exhaustion, got: " + prof_e)
		return
	print("  [PASS] (e) cozy-v2 care pace is labelled: " + prof_e)
	card_e.queue_free()
	await process_frame

	# (f) HAND FEED: an exhausted but feedable Mochling shows the rescue hint.
	print("[RUN] (f) HAND-FEED RESCUE HINT...")
	var feed_f = load("res://scripts/hand_feed_control.gd").new()
	root.add_child(feed_f)
	await process_frame
	feed_f.update_care(_care_payload(true, "red berry",
		"Exhausted \u2014 hand-feed to help this Mochling recover"), "mochi-1")
	if feed_f.is_feed_button_disabled():
		_fail("(f) a feedable exhausted Mochling must enable the hand-feed button")
		return
	var reason_f: String = feed_f.get_reason_text()
	if reason_f.find("hand-feed to help") == -1:
		_fail("(f) the rescue hint must be shown, got: " + reason_f)
		return
	if reason_f.find("red berry") == -1:
		_fail("(f) the offered food cue must stay visible, got: " + reason_f)
		return
	print("  [PASS] (f) hand-feed shows the rescue hint with the food cue.")
	feed_f.queue_free()
	await process_frame

	# (g) HAND FEED: an exhausted Mochling out of reach explains why.
	print("[RUN] (g) OUT-OF-REACH EXPLANATION...")
	var feed_g = load("res://scripts/hand_feed_control.gd").new()
	root.add_child(feed_g)
	await process_frame
	feed_g.update_care(_care_payload(false, "", "",
		"Exhausted \u2014 move the hand within 1.5m to hand-feed"), "mochi-1")
	if not feed_g.is_feed_button_disabled():
		_fail("(g) hand-feed must stay disabled when the hand is out of reach")
		return
	if feed_g.get_reason_text().find("move the hand") == -1:
		_fail("(g) the out-of-reach reason must be shown, got: " + feed_g.get_reason_text())
		return
	print("  [PASS] (g) disabled affordance explains the physical requirement.")
	feed_g.queue_free()
	await process_frame

	print("[ALL PASS] exhaustion presentation validator")
	quit(0)

func _payload(state: Dictionary, warning: String, profile: String = "cozy-v1") -> Dictionary:
	var body: Dictionary = state.get("body", {})
	var rows := [{
		"mochling_id": "mochi-1",
		"can_feed": false, "reason": "", "cue": "", "entity_id": null,
		"rest": {"active": bool(state.get("is_resting", false)),
			"ticks": int(state.get("rest_ticks", 0)), "minimum_ticks": 25},
		"exhaustion": {"active": bool(state.get("is_exhausted", false)),
			"ticks": int(state.get("exhausted_ticks", 0)),
			"gross_recovery_energy_per_decision": 0.003, "exit_energy": 0.25,
			"warning_energy": 0.15, "source": "physiology"},
		"warning": warning,
	}]
	return {
		"mochling": {
			"position": {"x": 15.0, "y": 10.0},
			"heading": 0.0,
			"action": {"verb": "approach", "target_id": "red_berry"},
			"action_status": "physiological_exhaustion",
			"body": body,
			"working_state": {"last_action": "approach", "last_outcome_status": "physiological_exhaustion"},
			"appearance": {"coat_base": "#A5D8F3", "coat_accent": "#6A85D6"},
			"memory_bank_count": 4,
			"motor_mode": str(state.get("motor_mode", "stopped")),
			"is_sleeping": bool(state.get("is_sleeping", false)),
			"is_resting": bool(state.get("is_resting", false)),
			"rest_ticks": int(state.get("rest_ticks", 0)),
			"is_exhausted": bool(state.get("is_exhausted", false)),
			"exhausted_ticks": int(state.get("exhausted_ticks", 0)),
			"recovered_from_exhaustion": bool(state.get("recovered_from_exhaustion", false)),
			"execution_source": "physiology" if state.get("is_exhausted", false) else "controller",
			"executed_action": {"verb": "wait"} if state.get("is_exhausted", false) else null,
		},
		"care": {"profile": {"name": profile, "expense_scale": 0.25},
			"actors": rows, "events": []},
		"tick": 130,
	}

func _care_payload(can_feed: bool, cue: String, hint: String = "",
		reason: String = "") -> Dictionary:
	var row := {
		"mochling_id": "mochi-1",
		"can_feed": can_feed,
		"entity_id": "red_berry" if can_feed else null,
		"cue": cue, "reason": reason, "hint": hint,
		"exhaustion": {"active": true, "ticks": 42},
	}
	return {"care": {"actors": [row], "events": []}}
