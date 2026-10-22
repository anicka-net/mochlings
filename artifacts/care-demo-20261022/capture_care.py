"""Real TCP/Godot hand-feeding capture, from the genuine newborn save."""
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile

from mochi.terrarium.population_session import PopulationSession
from mochi.terrarium.server import TerrariumServer

ROOT = Path(__file__).resolve().parents[2]
OUT = Path('/tmp/mochi-care-20261022/capture')
OUT.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(prefix='mochi-care-capture-'))
project = work / 'terrarium'
shutil.copytree(ROOT / 'terrarium', project, ignore=shutil.ignore_patterns('.godot', 'saves'))
session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat', family_demo=True)
session.dispatch_command(dict(command='load_world', filepath=str(
    ROOT / 'artifacts/family-demo-20261022/newborn-family.json')))
server = TerrariumServer(session, port=0)
server.start()
p = project / 'scripts/network_client.gd'
p.write_text(p.read_text().replace('8765', str(server.port)))
script = '''extends SceneTree
var main: Node
var latest: Dictionary = {}
func _init(): call_deferred("capture_care")
func capture_care():
    main = load("res://scenes/main.tscn").instantiate()
    root.add_child(main)
    main.get_node("NetworkClient").world_state_updated.connect(func(s): latest = s)
    main.get_node("NetworkClient").player_ack_received.connect(func(a): print("ACK:", a))
    main.get_node("TerrariumView").command_requested.connect(func(c): print("POINTER:", c))
    for i in range(180):
        await process_frame
        if latest.get("mochlings", []).size() == 3: break
    assert(latest.get("mochlings", []).size() == 3)
    main._creature_selector.select_creature("mochi-3")
    main.get_node("TerrariumView").camera_mode = "follow"
    for i in range(60): await process_frame
    var child = latest["mochlings"][2]["state"]
    assert(child["action_event_seq"] == 0 and child["memory_bank_count"] == 0)
    await capture("initial-layout")
    print("rects:", main._family_ui.get_global_rect(), main._hand_feed_control.get_global_rect())
    var pos = child["position"]
    # Actual mouse input moves the caretaker; the keyboard keeps it there.
    var motion = InputEventMouseMotion.new()
    motion.position = main.get_node("TerrariumView").sim_to_screen(Vector2(pos["x"] + 1.0, pos["y"]))
    motion.global_position = motion.position
    motion.relative = Vector2(1, 0)
    Input.parse_input_event(motion)
    Input.flush_buffered_events()
    for i in range(180):
        await process_frame
        if not main._hand_feed_control.is_feed_button_disabled(): break
    print("hand input:", motion.position, " seen:", main.get_node("TerrariumView")._pointer_seen, " player:", latest.get("player"), " care:", latest.get("care"))
    if main._hand_feed_control.is_feed_button_disabled():
        quit(1)
        return
    await capture("before-hand-feed")
    var key = InputEventKey.new()
    key.keycode = KEY_F6
    key.pressed = true
    Input.parse_input_event(key)
    for i in range(180):
        await process_frame
        if latest.get("care", {}).get("events", []).size() > 0: break
    assert(latest.get("care", {}).get("events", []).size() == 1)
    assert(latest["care"]["events"][0]["source"] == "caretaker")
    assert(latest["mochlings"][2]["state"]["action_event_seq"] == 0)
    assert(latest["mochlings"][2]["state"]["memory_bank_count"] == 0)
    assert(latest["mochlings"][2]["state"]["body"]["energy"] > child["body"]["energy"])
    for i in range(30): await process_frame
    assert(main._hand_feed_control.position.y >= main._family_ui.position.y + main._family_ui.size.y)
    assert(main._hand_feed_control.position.y + main._hand_feed_control.size.y <= 720)
    await capture("after-hand-feed")
    var f = FileAccess.open(OS.get_environment("MOCHI_CAPTURE_OUT") + "/world-state.json", FileAccess.WRITE)
    f.store_string(JSON.stringify(latest, "  "))
    f.close()
    print("[ALL PASS] actual mouse/F6 input, food consumed, caretaker receipt, no neural meal/history, panels fit")
    quit(0)
func capture(label: String):
    await process_frame
    var image = root.get_texture().get_image()
    assert(image.save_png(OS.get_environment("MOCHI_CAPTURE_OUT") + "/" + label + ".png") == OK)
'''
(project / 'scripts/capture_care.gd').write_text(script)
env = dict(os.environ, MOCHI_CAPTURE_OUT=str(OUT), XDG_DATA_HOME=str(work / 'data'),
           XDG_CONFIG_HOME=str(work / 'config'), XDG_CACHE_HOME=str(work / 'cache'))
display = None
try:
    with (OUT / 'xvfb.log').open('w') as log:
        display = subprocess.Popen(['Xvfb', '-displayfd', '1', '-screen', '0', '1280x800x24'],
                                   stdout=subprocess.PIPE, stderr=log)
        assert select.select([display.stdout], [], [], 10)[0]
        env['DISPLAY'] = ':' + display.stdout.readline().decode().strip()
    result = subprocess.run(['godot', '--path', str(project), '--fixed-fps', '60', '--disable-vsync',
                             '-s', 'res://scripts/capture_care.gd'],
                            env=env, capture_output=True, text=True, timeout=45)
    (OUT / 'godot.log').write_text(result.stdout + result.stderr)
    print(result.stdout + result.stderr)
    assert result.returncode == 0 and 'SCRIPT ERROR' not in result.stderr and '[ALL PASS]' in result.stdout
finally:
    server.stop()
    if display:
        display.terminate()
        display.wait(timeout=5)
