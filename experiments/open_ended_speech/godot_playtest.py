#!/usr/bin/env python3
"""End-to-end real Godot + live TerrariumServer playtest harness.

Starts a real `TerrariumServer` wrapping a live `PopulationSession` (2 creatures,
seed=42, care profile `cozy-v3`, checkpoint `mvp-0.11`, optional speech adapter)
on an ephemeral port in offline mode, copies `terrarium/` into a temp directory
(the repo `terrarium/` is never touched), injects a small GDScript playtest
harness into the TEMP copy only, and runs real Godot under `/usr/bin/Xvfb`.

The harness loads the real `res://scenes/main.tscn`, connects to the live TCP
server via `MOCHI_PORT`, waits for world state with 2 actors, submits freely
worded caretaker messages through the actual Godot UI say input
(`UIController/ConversationBar/HBox/DialogueInput` via the BtnSay submit path),
switches the selected actor through the real `CreatureSelector`, captures the
UI-rendered response history + speech bubble + server acks, saves a viewport
screenshot (`save_png`), and quits with exit code 0 only when everything was
clean (no `ERROR:` / `SCRIPT ERROR:` in the output).

Artifacts per arm in `--out-dir` (default
`artifacts/open_ended_speech/godot_playtest`):
  - godot_playtest_<arm>.json  full turns, latencies, UI vs server responses,
                               actor IDs, ack log, error scan, godot output
  - godot_playtest_<arm>.md    human-readable transcript + pass checks
  - godot_playtest_<arm>.png   viewport screenshot from live Godot under Xvfb
  - godot_playtest_<arm>_xvfb_root.png  optional X root capture (/usr/bin/import)

Example:
    python experiments/open_ended_speech/godot_playtest.py --arm-name smoke --max-turns 2
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "open_ended_speech" / "godot_playtest"

XVFB_BIN = "/usr/bin/Xvfb"
IMPORT_BIN = "/usr/bin/import"

# Freely worded multi-scenario playtest script (say turns are addressed to an
# actor index: 0 = first founder, 1 = second founder).
SCENARIO: list[dict] = [
    {"type": "say", "actor": 0, "text": "Hey little creature, how is your day going?"},
    {"type": "say", "actor": 0, "text": "Do you want something to eat right now?"},
    {"type": "say", "actor": 0, "text": "Look around — what is closest to you right now?"},
    {"type": "say", "actor": 0, "text": "Is it close enough to reach?"},
    {"type": "spawn_food", "actor": 0, "dx": 1.2},
    {"type": "say", "actor": 0, "text": "I dropped a treat right next to you — do you see it?"},
    {"type": "advance", "seconds": 3.0},
    {"type": "say", "actor": 0, "text": "Did you get to eat anything yet?"},
    {"type": "say", "actor": 0, "text": "Are you worn out?"},
    {"type": "say", "actor": 0, "text": "Why?"},
    {"type": "say", "actor": 0, "text": "Who painted the Mona Lisa?"},
    {"type": "say", "actor": 0, "text": "How many planets are in the solar system?"},
    {"type": "switch_actor", "actor": 1},
    {"type": "say", "actor": 1, "text": "Hey you — how does your own body feel right now?"},
    {"type": "say", "actor": 1, "text": "What is closest to you from where you stand?"},
    {"type": "say", "actor": 1, "text": "Can you see the other creature from where you are?"},
]

# GDScript harness injected into the TEMP copy of terrarium/ only. It mirrors the
# established in-engine validator pattern (`extends SceneTree`, instantiate the
# real main scene, drive it, `quit(code)`).
HARNESS_GD = r'''extends SceneTree

# Injected playtest harness (TEMP project copy only; the repo is never modified).
# Loads the real res://scenes/main.tscn, connects to the live TerrariumServer
# via MOCHI_HOST/MOCHI_PORT, drives the actual UI say input and creature
# selector, captures replies/bubbles/acks, saves a viewport screenshot, and
# quits 0 only when the run was clean.

var main_node
var net
var ui
var terr
var selector = null

var steps: Array = []
var arm: String = "live"
var max_turns: int = 0
var ack_timeout_s: float = 60.0

var turns: Array = []
var failures: Array = []
var ack_log: Array = []
var latest_state: Dictionary = {}
var _ack_waiters: Array = []
var _t0: int = 0


func _env_str(name: String, fallback: String = "") -> String:
	var v := OS.get_environment(name)
	return fallback if v == "" else v


func _init() -> void:
	var parsed = JSON.parse_string(OS.get_environment("MOCHI_PLAYTEST_SCRIPT"))
	if parsed is Array:
		steps = parsed
	arm = _env_str("MOCHI_PLAYTEST_ARM", "live")
	max_turns = int(_env_str("MOCHI_PLAYTEST_MAX_TURNS", "0"))
	ack_timeout_s = float(_env_str("MOCHI_PLAYTEST_ACK_TIMEOUT_S", "60"))
	if ack_timeout_s <= 0.0:
		ack_timeout_s = 60.0
	var main_scene: PackedScene = load("res://scenes/main.tscn")
	main_node = main_scene.instantiate()
	root.add_child(main_node)
	net = main_node.get_node("NetworkClient")
	ui = main_node.get_node("UIController")
	terr = main_node.get_node("TerrariumView")
	net.world_state_updated.connect(_on_world_state)
	net.player_ack_received.connect(_on_player_ack)
	call_deferred("_run")


func _on_world_state(state: Dictionary) -> void:
	latest_state = state


func _on_player_ack(ack: Dictionary) -> void:
	ack_log.append(ack)
	var seq := int(ack.get("player_seq", -1))
	if seq < 0:
		seq = int(ack.get("last_applied_player_seq", -1))
	for w in _ack_waiters:
		if int(w["seq"]) == seq:
			w["ack"] = ack
			w["done"] = true


func _actor_ids() -> Array:
	var ids: Array = []
	var list = latest_state.get("mochlings", [])
	if list is Array:
		for env in list:
			if env is Dictionary:
				ids.append(str(env.get("id", "")))
	return ids


func _actor_state(actor_id: String) -> Dictionary:
	var list = latest_state.get("mochlings", [])
	if list is Array:
		for env in list:
			if env is Dictionary and str(env.get("id", "")) == actor_id:
				return env.get("state", {})
	return {}


func _sleep(seconds: float) -> void:
	if seconds <= 0.0:
		await process_frame
		return
	await create_timer(seconds).timeout


func _wait_for_actors(n: int, timeout_s: float) -> bool:
	var start := Time.get_ticks_msec()
	while _actor_ids().size() < n:
		if (Time.get_ticks_msec() - start) / 1000.0 > timeout_s:
			return false
		await process_frame
	return true


func _wait_ack(seq: int, timeout_s: float) -> Dictionary:
	var waiter := {"seq": seq, "ack": {}, "done": false}
	_ack_waiters.append(waiter)
	var start := Time.get_ticks_msec()
	while not bool(waiter["done"]):
		if (Time.get_ticks_msec() - start) / 1000.0 > timeout_s:
			break
		await process_frame
	_ack_waiters.erase(waiter)
	return waiter["ack"]


func _bubble_snapshot(actor_id: String) -> Dictionary:
	var snap := {"actor_id": actor_id, "last_utterance": "", "speech_bubble_visible": false,
		"last_utterance_seq": 0, "source": "state"}
	var st = _actor_state(actor_id)
	if st is Dictionary and not st.is_empty():
		snap["last_utterance"] = str(st.get("last_utterance", ""))
		snap["last_utterance_seq"] = int(st.get("last_utterance_seq", 0))
	if terr != null and "_mochling_views_by_id" in terr:
		var rigs: Dictionary = terr._mochling_views_by_id
		if rigs.has(actor_id):
			var rig = rigs[actor_id]
			snap["source"] = "view"
			snap["last_utterance"] = str(rig.get("last_utterance"))
			snap["speech_bubble_visible"] = bool(rig.get("speech_bubble_visible"))
			snap["last_utterance_seq"] = int(rig.get("last_utterance_seq"))
	return snap


func _do_say(step: Dictionary, idx: int) -> void:
	var text := str(step.get("text", ""))
	var actor_idx := int(step.get("actor", 0))
	var ids := _actor_ids()
	var actor_id := ""
	if actor_idx >= 0 and actor_idx < ids.size():
		actor_id = str(ids[actor_idx])
	if actor_id != "" and selector != null and selector.get_selected_id() != actor_id:
		selector.select_creature(actor_id)
		await _sleep(0.25)
	var rec := {"turn": idx, "type": "say", "text": text, "actor_index": actor_idx,
		"actor_id": actor_id,
		"selected_id": selector.get_selected_id() if selector != null else ""}
	if ui == null or ui.get("line_dialogue") == null:
		rec["error"] = "UI say input (ConversationBar/HBox/DialogueInput) not found"
		failures.append(str(rec["error"]))
		turns.append(rec)
		print("MOCHI_PLAYTEST_TURN " + JSON.stringify(rec))
		return
	# Submit through the real UI say input: set the LineEdit, then run the exact
	# BtnSay handler path (_on_say_pressed -> _on_say_submitted -> command_requested).
	ui.line_dialogue.text = text
	var sent_ms := Time.get_ticks_msec()
	ui._on_say_pressed()
	var seq := int(main_node._next_player_seq) - 1
	rec["player_seq"] = seq
	var ack = await _wait_ack(seq, ack_timeout_s)
	rec["latency_ms"] = Time.get_ticks_msec() - sent_ms
	if ack.is_empty():
		rec["ack_status"] = "timeout"
		rec["server_response"] = ""
		rec["server_ack"] = {}
		failures.append("turn %d: no say ack within %.0fs (seq %d, text=%s)" % [idx, ack_timeout_s, seq, text])
	else:
		rec["ack_status"] = str(ack.get("status", ""))
		rec["server_response"] = str(ack.get("mochi_response", ""))
		rec["server_ack"] = ack
		rec["ack_mochling_id"] = str(ack.get("mochling_id", ""))
		if rec["ack_status"] != "ok":
			failures.append("turn %d: say ack status=%s message=%s" % [idx, rec["ack_status"], str(ack.get("message", ""))])
	await _sleep(0.4)
	rec["ui_history_text"] = str(ui.lbl_dialogue_history.text) if ui.get("lbl_dialogue_history") != null else ""
	rec["bubble"] = _bubble_snapshot(actor_id)
	rec["world_tick"] = int(latest_state.get("tick", -1))
	turns.append(rec)
	print("MOCHI_PLAYTEST_TURN " + JSON.stringify(rec))


func _do_spawn_food(step: Dictionary) -> void:
	var actor_idx := int(step.get("actor", 0))
	var ids := _actor_ids()
	var actor_id := ""
	if actor_idx >= 0 and actor_idx < ids.size():
		actor_id = str(ids[actor_idx])
	var st = _actor_state(actor_id)
	var pos: Dictionary = st.get("position", {}) if st is Dictionary else {}
	var cmd := {"command": "spawn_object", "kind": str(step.get("kind", "food")),
		"shape": str(step.get("shape", "circle")), "color": str(step.get("color", "red")),
		"x": float(pos.get("x", 8.0)) + float(step.get("dx", 1.2)),
		"y": float(pos.get("y", 4.0))}
	main_node._send_command(cmd)
	var seq := int(main_node._next_player_seq) - 1
	var ack = await _wait_ack(seq, 15.0)
	var rec := {"type": "spawn_food", "actor_id": actor_id, "command": cmd,
		"player_seq": seq, "server_ack": ack}
	if ack.is_empty() or str(ack.get("status", "")) != "ok":
		failures.append("spawn_food failed: %s" % (str(ack.get("message", "timeout")) if not ack.is_empty() else "timeout"))
	await _sleep(0.4)
	var ents = latest_state.get("entities", [])
	rec["world_tick"] = int(latest_state.get("tick", -1))
	rec["entity_count"] = ents.size() if ents is Array else -1
	turns.append(rec)
	print("MOCHI_PLAYTEST_TURN " + JSON.stringify(rec))


func _do_switch_actor(step: Dictionary) -> void:
	var actor_idx := int(step.get("actor", 1))
	var ids := _actor_ids()
	var actor_id := ""
	if actor_idx >= 0 and actor_idx < ids.size():
		actor_id = str(ids[actor_idx])
	var rec := {"type": "switch_actor", "actor_index": actor_idx, "actor_id": actor_id,
		"selected_before": selector.get_selected_id() if selector != null else ""}
	if selector != null and actor_id != "":
		selector.select_creature(actor_id)
	await _sleep(0.3)
	rec["selected_after"] = selector.get_selected_id() if selector != null else ""
	rec["main_selected_id"] = str(main_node._selected_mochling_id)
	if str(rec["selected_after"]) != actor_id:
		failures.append("switch_actor: selected_after=%s expected=%s" % [str(rec["selected_after"]), actor_id])
	turns.append(rec)
	print("MOCHI_PLAYTEST_TURN " + JSON.stringify(rec))


func _do_advance(step: Dictionary) -> void:
	var seconds := float(step.get("seconds", 2.0))
	var tick_before := int(latest_state.get("tick", -1))
	await _sleep(seconds)
	var rec := {"type": "advance", "seconds": seconds,
		"tick_before": tick_before, "tick_after": int(latest_state.get("tick", -1))}
	turns.append(rec)
	print("MOCHI_PLAYTEST_TURN " + JSON.stringify(rec))


func _save_viewport_png() -> bool:
	await process_frame
	await process_frame
	await process_frame
	var img = root.get_texture().get_image()
	if img == null or img.is_empty():
		return false
	DirAccess.make_dir_recursive_absolute("res://playtest_out")
	return img.save_png("res://playtest_out/viewport.png") == OK


func _run() -> void:
	_t0 = Time.get_ticks_msec()
	print("MOCHI_PLAYTEST_START arm=%s steps=%d" % [arm, steps.size()])
	if not await _wait_for_actors(2, 90.0):
		failures.append("world state with 2 actors not received within 90s")
		await _finish(2)
		return
	print("MOCHI_PLAYTEST_ACTORS " + JSON.stringify(_actor_ids()))
	if ui.get("bar_conversation") != null and not ui.bar_conversation.visible:
		ui._toggle_talk()
	selector = main_node.get_node_or_null("UIController/TopBar/HBox/CreatureSelector")
	if selector == null:
		failures.append("CreatureSelector node not found under UIController/TopBar/HBox")
	var say_count := 0
	for step in steps:
		if not (step is Dictionary):
			continue
		var kind := str(step.get("type", ""))
		if kind == "say":
			if max_turns > 0 and say_count >= max_turns:
				break
			say_count += 1
			await _do_say(step, say_count)
		elif kind == "spawn_food":
			await _do_spawn_food(step)
		elif kind == "switch_actor":
			_do_switch_actor(step)
		elif kind == "advance":
			await _do_advance(step)
		elif kind == "wait":
			await _sleep(float(step.get("seconds", 1.0)))
	print("MOCHI_PLAYTEST_SCREENSHOT_READY")
	await _sleep(1.5)  # let the python side capture the X root window via `import`
	var png_ok := await _save_viewport_png()
	var code := 0
	if not failures.is_empty():
		code = 3
	elif not png_ok:
		code = 4
	await _finish(code)


func _finish(code: int) -> void:
	var result := {"arm": arm, "success": failures.is_empty(), "exit_code": code,
		"actor_ids": _actor_ids(), "initial_tick": int(latest_state.get("tick", -1)),
		"turns": turns, "failures": failures, "ack_log": ack_log,
		"elapsed_ms": Time.get_ticks_msec() - _t0}
	var line := "MOCHI_PLAYTEST_RESULT " + JSON.stringify(result)
	print(line)
	DirAccess.make_dir_recursive_absolute("res://playtest_out")
	var f := FileAccess.open("res://playtest_out/result.json", FileAccess.WRITE)
	if f != null:
		f.store_string(line + "\n")
		f.close()
	quit(code)
'''

RESULT_PREFIX = "MOCHI_PLAYTEST_RESULT "
SCREENSHOT_PREFIX = "MOCHI_PLAYTEST_SCREENSHOT_READY"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real Godot + live TerrariumServer end-to-end playtest harness.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR),
                        help="Artifact directory for json/md/png outputs")
    parser.add_argument("--arm-name", type=str, default="live",
                        help="Arm label used in artifact file names")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--creatures", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--care-profile", type=str, default="cozy-v3")
    parser.add_argument("--checkpoint-id", type=str, default="mvp-0.11")
    parser.add_argument("--speech-adapter", type=str, default="none",
                        help="'none', 'auto' (repo-local candidates), or path to a .pt file")
    parser.add_argument("--motor-adapter", type=str, default="none")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--tick-rate", type=float, default=20.0)
    parser.add_argument("--max-turns", type=int, default=0,
                        help="Cap on say turns (0 = run the whole scenario); useful for smoke tests")
    parser.add_argument("--timeout", type=float, default=300.0,
                        help="Overall wall-clock timeout for the Godot run in seconds")
    parser.add_argument("--ack-timeout", type=float, default=60.0,
                        help="Per-turn wait for the server say ack, in seconds")
    parser.add_argument("--godot-bin", type=str, default="godot")
    parser.add_argument("--no-xvfb", action="store_true",
                        help="Do not start Xvfb; run Godot --headless instead")
    parser.add_argument("--display-start", type=int, default=99,
                        help="First X display number to try for Xvfb")
    parser.add_argument("--keep-temp", action="store_true",
                        help="Keep the temporary terrarium copy for debugging")
    return parser.parse_args(argv)


def resolve_adapter_path(raw_value: str, repo_root: Path, candidates: tuple[str, ...]) -> Path | None:
    """Mirror mochi.terrarium.cli's adapter resolution (offline, no download)."""
    if not raw_value or raw_value.lower() == "none":
        return None
    if raw_value.lower() == "auto":
        for rel in candidates:
            candidate = repo_root / rel
            if candidate.exists():
                return candidate
        return None
    path = Path(raw_value)
    if not path.exists():
        raise FileNotFoundError(f"Adapter not found at {path}")
    return path


def build_steps(max_turns: int) -> list[dict]:
    if max_turns <= 0:
        return [dict(step) for step in SCENARIO]
    steps: list[dict] = []
    say_count = 0
    for step in SCENARIO:
        if step["type"] == "say":
            if say_count >= max_turns:
                break
            say_count += 1
        steps.append(dict(step))
    return steps


def find_free_display(start: int) -> int | None:
    for n in range(start, start + 64):
        if not Path(f"/tmp/.X{n}-lock").exists() and not Path(f"/tmp/.X11-unix/X{n}").exists():
            return n
    return None


def wait_for_xvfb(display: int, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    sock = Path(f"/tmp/.X11-unix/X{display}")
    while time.time() < deadline:
        if sock.exists():
            return True
        time.sleep(0.1)
    return False


def render_markdown(meta: dict, result: dict, checks: dict, out: dict) -> str:
    lines = []
    lines.append(f"# Godot playtest transcript — arm `{meta['arm_name']}`")
    lines.append("")
    lines.append("## Setup")
    for key in ("arm_name", "seed", "creatures", "checkpoint_id", "care_profile",
                "speech_adapter", "port", "habitat_profile", "godot_headless", "display"):
        if key in meta:
            lines.append(f"- {key}: `{meta[key]}`")
    lines.append(f"- actor ids: `{', '.join(result.get('actor_ids', []))}`")
    lines.append(f"- godot exit code: `{out.get('returncode')}` (elapsed {out.get('elapsed_s', 0):.1f}s)")
    lines.append("")
    lines.append("## Pass checks")
    for name, ok in checks.items():
        lines.append(f"- [{'x' if ok else ' '}] {name}")
    lines.append("")
    lines.append("## Transcript")
    for turn in result.get("turns", []):
        ttype = turn.get("type", "?")
        if ttype == "say":
            lines.append("")
            lines.append(f"### Turn {turn.get('turn')} — say → `{turn.get('actor_id')}` "
                         f"(seq {turn.get('player_seq')}, {turn.get('latency_ms', 0)} ms, tick {turn.get('world_tick')})")
            lines.append(f"- Caretaker: {turn.get('text')}")
            lines.append(f"- Mochi (server ack, status={turn.get('ack_status')}): {turn.get('server_response')!r}")
            lines.append(f"- UI history label: {turn.get('ui_history_text')!r}")
            bubble = turn.get("bubble", {})
            lines.append(f"- Speech bubble ({bubble.get('source')}): visible={bubble.get('speech_bubble_visible')} "
                         f"text={bubble.get('last_utterance')!r}")
        elif ttype == "spawn_food":
            ack = turn.get("server_ack", {})
            lines.append("")
            lines.append(f"### Event — spawn_food near `{turn.get('actor_id')}` "
                         f"(status={ack.get('status')}, entity={ack.get('entity_id')}, "
                         f"entities now {turn.get('entity_count')})")
            lines.append(f"- command: `{json.dumps(turn.get('command', {}))}`")
        elif ttype == "switch_actor":
            lines.append("")
            lines.append(f"### Event — switch_actor → `{turn.get('actor_id')}` "
                         f"(selected {turn.get('selected_before')} → {turn.get('selected_after')})")
        elif ttype == "advance":
            lines.append("")
            lines.append(f"### Event — advance {turn.get('seconds')}s "
                         f"(tick {turn.get('tick_before')} → {turn.get('tick_after')})")
    if result.get("failures"):
        lines.append("")
        lines.append("## Failures")
        for failure in result["failures"]:
            lines.append(f"- {failure}")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(REPO_ROOT))

    from mochi.checkpoints import resolve_checkpoint
    from mochi.terrarium.habitat import TerrariumHabitat
    from mochi.terrarium.population_session import PopulationSession
    from mochi.terrarium.server import TerrariumServer

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    arm = args.arm_name

    checkpoint_path = resolve_checkpoint(
        checkpoint_id=args.checkpoint_id, repo_root=REPO_ROOT, allow_download=False)
    if not checkpoint_path.exists():
        print(f"[!] Checkpoint {args.checkpoint_id} not resolvable offline: {checkpoint_path}")
        return 1
    speech_adapter = resolve_adapter_path(args.speech_adapter, REPO_ROOT, (
        "mochi/adapters/speech_grounded_v2.pt",
        "artifacts/language-l1-20261107/adapter-grounded.pt",
        "checkpoints/grounding/grounded_speech_adapter.pt",
    ))
    motor_adapter = resolve_adapter_path(args.motor_adapter, REPO_ROOT, (
        "mochi/adapters/motor_foraging_v1.pt",
        "checkpoints/grounding/motor_foraging_v1.pt",
    ))
    habitat_profile = TerrariumHabitat.PROFILE_LAYERED_HABITAT

    print("[*] Starting live PopulationSession + TerrariumServer (CPU, offline)...")
    t0 = time.time()
    session = PopulationSession(
        checkpoint_path=checkpoint_path,
        seed=args.seed,
        count=args.creatures,
        habitat_profile=habitat_profile,
        day_length=240.0,
        care_profile=args.care_profile,
        garden_mode="off",
        speech_adapter_path=speech_adapter,
        motor_adapter_path=motor_adapter,
    )
    server = TerrariumServer(session=session, host=args.host, port=0,
                             base_tick_rate=args.tick_rate)
    server.start()
    port = server.port
    print(f"[*] TerrariumServer listening on {args.host}:{port} "
          f"(seed={args.seed}, creatures={args.creatures}, care={args.care_profile}, "
          f"checkpoint={args.checkpoint_id}, speech_adapter={speech_adapter or 'none'}, "
          f"init {time.time() - t0:.1f}s)")

    tmp = Path(tempfile.mkdtemp(prefix="mochi_godot_playtest_"))
    godot_proc = None
    xvfb_proc = None
    display = None
    headless = False
    try:
        # Repo terrarium/ stays untouched: work on a temp copy only.
        tmp_project = tmp / "terrarium"
        shutil.copytree(REPO_ROOT / "terrarium", tmp_project,
                        ignore=shutil.ignore_patterns(".godot", "saves"))
        (tmp_project / "scripts" / "playtest_harness.gd").write_text(HARNESS_GD, encoding="utf-8")

        steps = build_steps(args.max_turns)
        say_total = sum(1 for s in steps if s["type"] == "say")
        print(f"[*] Playtest script: {len(steps)} steps ({say_total} say turns), arm={arm}")

        # Real Xvfb display (fall back to --headless only if Xvfb cannot start).
        if not args.no_xvfb and Path(XVFB_BIN).exists():
            display = find_free_display(args.display_start)
            if display is not None:
                xvfb_proc = subprocess.Popen(
                    [XVFB_BIN, f":{display}", "-screen", "0", "1360x900x24", "-nolisten", "tcp"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if not wait_for_xvfb(display, 10.0):
                    print("[!] Xvfb did not come up; terminating and falling back to --headless")
                    xvfb_proc.terminate()
                    try:
                        xvfb_proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        xvfb_proc.kill()
                    xvfb_proc = None
                    display = None
        if xvfb_proc is None:
            headless = True
            print("[!] Running Godot with --headless (Xvfb unavailable); "
                  "viewport screenshot may be empty in this fallback")
        else:
            print(f"[*] Xvfb running on display :{display}")

        godot_bin = shutil.which(args.godot_bin) or args.godot_bin
        godot_env = os.environ.copy()
        godot_env.update({
            "MOCHI_HOST": args.host,
            "MOCHI_PORT": str(port),
            "MOCHI_PLAYTEST_SCRIPT": json.dumps(steps),
            "MOCHI_PLAYTEST_ARM": arm,
            "MOCHI_PLAYTEST_MAX_TURNS": "0",
            "MOCHI_PLAYTEST_ACK_TIMEOUT_S": str(args.ack_timeout),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "XDG_DATA_HOME": str(tmp / "xdg" / "data"),
            "XDG_CONFIG_HOME": str(tmp / "xdg" / "config"),
            "XDG_CACHE_HOME": str(tmp / "xdg" / "cache"),
        })
        if display is not None:
            godot_env["DISPLAY"] = f":{display}"
        cmd = [godot_bin, "--path", str(tmp_project), "-s", "res://scripts/playtest_harness.gd"]
        if headless:
            cmd.insert(1, "--headless")
        print(f"[*] Launching Godot: {' '.join(cmd)}")

        output_lines: list[str] = []
        result_holder: dict = {}
        screenshot_ready = threading.Event()
        godot_proc = subprocess.Popen(cmd, env=godot_env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, bufsize=1)

        def _reader() -> None:
            assert godot_proc.stdout is not None
            for line in godot_proc.stdout:
                output_lines.append(line)
                if line.startswith(SCREENSHOT_PREFIX):
                    screenshot_ready.set()
                elif line.startswith(RESULT_PREFIX):
                    try:
                        result_holder["result"] = json.loads(line[len(RESULT_PREFIX):])
                    except json.JSONDecodeError:
                        pass

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        # Optional X root screenshot while the live Godot window is still up.
        root_png = out_dir / f"godot_playtest_{arm}_xvfb_root.png"
        captured_root = False
        import_bin = IMPORT_BIN if Path(IMPORT_BIN).exists() else shutil.which("import")
        deadline = time.time() + args.timeout
        while godot_proc.poll() is None and time.time() < deadline:
            if screenshot_ready.is_set() and not captured_root and not headless \
                    and display is not None and import_bin:
                try:
                    subprocess.run([import_bin, "-window", "root", "-display", f":{display}",
                                    str(root_png)], timeout=30, capture_output=True)
                    captured_root = root_png.exists()
                except (OSError, subprocess.SubprocessError) as err:
                    print(f"[!] Xvfb root screenshot failed: {err}")
                screenshot_ready.clear()
            time.sleep(0.2)
        timed_out = godot_proc.poll() is None
        if timed_out:
            print(f"[!] Godot did not exit within {args.timeout:.0f}s; killing")
            godot_proc.kill()
        returncode = godot_proc.wait(timeout=30)
        reader_thread.join(timeout=5)
        output = "".join(output_lines)

        result = result_holder.get("result")
        if result is None:
            result_file = tmp_project / "playtest_out" / "result.json"
            if result_file.exists():
                for line in result_file.read_text(encoding="utf-8").splitlines():
                    if line.startswith(RESULT_PREFIX):
                        result = json.loads(line[len(RESULT_PREFIX):])
        if result is None:
            result = {"arm": arm, "success": False, "exit_code": -1, "actor_ids": [],
                      "turns": [], "failures": ["no MOCHI_PLAYTEST_RESULT frame received"],
                      "ack_log": [], "elapsed_ms": 0}

        # Viewport screenshot saved by the harness inside the temp project.
        png_path = out_dir / f"godot_playtest_{arm}.png"
        viewport_png = tmp_project / "playtest_out" / "viewport.png"
        png_saved = False
        if viewport_png.exists() and viewport_png.stat().st_size > 0:
            shutil.copyfile(viewport_png, png_path)
            png_saved = png_path.exists() and png_path.stat().st_size > 0

        turns = result.get("turns", [])
        say_turns = [t for t in turns if t.get("type") == "say"]
        switch_turns = [t for t in turns if t.get("type") == "switch_actor"]
        error_scan_ok = ("ERROR:" not in output) and ("SCRIPT ERROR:" not in output)
        checks = {
            "godot_exit_code_zero": returncode == 0 and not timed_out,
            "no_ERROR_or_SCRIPT_ERROR_in_output": error_scan_ok,
            "harness_success_flag": bool(result.get("success")),
            "no_harness_failures": len(result.get("failures", [])) == 0,
            "two_actors_seen": len(result.get("actor_ids", [])) == args.creatures,
            "all_say_turns_completed": len(say_turns) == say_total and say_total > 0,
            "actor_switch_ok": (not switch_turns) or all(
                t.get("selected_after") == t.get("actor_id") for t in switch_turns),
            "viewport_png_saved": png_saved,
        }
        all_ok = all(checks.values())

        meta = {
            "arm_name": arm, "seed": args.seed, "creatures": args.creatures,
            "checkpoint_id": args.checkpoint_id, "checkpoint_path": str(checkpoint_path),
            "care_profile": args.care_profile,
            "speech_adapter": str(speech_adapter) if speech_adapter else "none",
            "motor_adapter": str(motor_adapter) if motor_adapter else "none",
            "port": port, "habitat_profile": habitat_profile,
            "godot_headless": headless, "display": f":{display}" if display is not None else None,
            "godot_cmd": cmd, "scenario_steps": len(steps), "say_turns": say_total,
        }
        artifact = {
            "meta": meta,
            "checks": checks,
            "all_checks_passed": all_ok,
            "result": result,
            "godot": {
                "returncode": returncode, "timed_out": timed_out,
                "xvfb_root_png": str(root_png) if captured_root else None,
                "output": output,
            },
        }
        json_path = out_dir / f"godot_playtest_{arm}.json"
        json_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
        md_path = out_dir / f"godot_playtest_{arm}.md"
        md_path.write_text(render_markdown(meta, result, checks, {
            "returncode": returncode, "elapsed_s": time.time() - t0,
        }) + "\n", encoding="utf-8")

        print(f"[*] Artifacts: {json_path.name}, {md_path.name}, "
              f"{png_path.name}{' (+ xvfb root)' if captured_root else ''} in {out_dir}")
        for name, ok in checks.items():
            print(f"    [{'PASS' if ok else 'FAIL'}] {name}")
        if output.strip():
            tail = "\n".join(output.strip().splitlines()[-12:])
            print("[*] Godot output tail:\n" + tail)
        print("[+] PLAYTEST " + ("PASSED" if all_ok else "FAILED"))
        return 0 if all_ok else 1
    finally:
        if godot_proc is not None and godot_proc.poll() is None:
            godot_proc.terminate()
            try:
                godot_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                godot_proc.kill()
        try:
            server.stop()
        except Exception as err:  # never let shutdown mask the playtest result
            print(f"[!] server.stop() error: {err}")
        if xvfb_proc is not None:
            xvfb_proc.terminate()
            try:
                xvfb_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                xvfb_proc.kill()
        if not args.keep_temp:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"[*] Temp project kept at {tmp}")


if __name__ == "__main__":
    sys.exit(main())
