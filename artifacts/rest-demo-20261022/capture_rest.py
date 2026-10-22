"""Real TCP/Godot rest capture from the scripted-care save, never a fixture image."""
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
OUT = Path('/tmp/mochi-rest-20261022/capture')
OUT.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(prefix='mochi-care-capture-'))
project = work / 'terrarium'
shutil.copytree(ROOT / 'terrarium', project, ignore=shutil.ignore_patterns('.godot', 'saves'))
session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat', family_demo=True)
session.dispatch_command(dict(command='load_world', filepath=str(
    ROOT / 'artifacts/rest-demo-20261022/sleeping-family.json')))
server = TerrariumServer(session, port=0)
server.start()
p = project / 'scripts/network_client.gd'
p.write_text(p.read_text().replace('8765', str(server.port)))
script = '''extends SceneTree
var main: Node
var latest: Dictionary = {}
func _init(): call_deferred("capture_rest")
func capture_rest():
    main = load("res://scenes/main.tscn").instantiate()
    root.add_child(main)
    main.get_node("NetworkClient").world_state_updated.connect(func(s): latest = s)
    for i in range(600):
        await process_frame
        if latest.get("mochlings", []).size() == 3: break
    assert(latest.get("mochlings", []).size() == 3)
    main._creature_selector.select_creature("mochi-3")
    main.get_node("TerrariumView").camera_mode = "follow"
    for i in range(60): await process_frame
    var child = latest["mochlings"][2]
    assert(child["state"]["is_resting"] and child["state"]["is_sleeping"])
    assert(child["state"]["execution_source"] == "physiology")
    assert(child["state"]["action"]["verb"] == "approach")
    assert(child["state"]["executed_action"]["verb"] == "wait")
    assert(child["learning_plane"]["consolidation_events"].size() > 0)
    assert(main._care_card.size.x <= 281.0)
    assert(main._family_ui.position.y >= main._care_card.position.y + main._care_card.size.y)
    assert(main._hand_feed_control.position.y >= main._family_ui.position.y + main._family_ui.size.y)
    assert(main._hand_feed_control.position.y + main._hand_feed_control.size.y <= 720.0)
    print("actual sidebar rects:", main._care_card.get_global_rect(), main._family_ui.get_global_rect(), main._hand_feed_control.get_global_rect())
    await capture("rest-family")
    main._on_toggle_debug()
    for i in range(15): await process_frame
    assert(main.get_node("DebugOverlay").lbl_working_state.text.contains("Execution: WAIT (source: physiology)"))
    await capture("rest-science")
    main._on_toggle_debug()
    main._on_toggle_learning()
    for i in range(15): await process_frame
    assert(main.get_node("LearningPlanePanel").decision_text(child["learning_plane"]["decision_history"].size() - 1).contains("executed: WAIT (physiology)"))
    await capture("rest-learning")
    main.get_node("LearningPlanePanel")._scroll_box.scroll_vertical = 100000
    for i in range(15): await process_frame
    await capture("rest-consolidation")
    var f = FileAccess.open(OS.get_environment("MOCHI_CAPTURE_OUT") + "/world-state.json", FileAccess.WRITE)
    f.store_string(JSON.stringify(latest, "  "))
    f.close()
    print("[ALL PASS] actual saved family over TCP: sleeping child, neural APPROACH, physiological WAIT, real consolidation and bounded layout")
    quit(0)
func capture(label: String):
    await process_frame
    var image = root.get_texture().get_image()
    assert(image.save_png(OS.get_environment("MOCHI_CAPTURE_OUT") + "/" + label + ".png") == OK)
'''
(project / 'scripts/capture_rest.gd').write_text(script)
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
                             '-s', 'res://scripts/capture_rest.gd'],
                            env=env, capture_output=True, text=True, timeout=90)
    (OUT / 'godot.log').write_text(result.stdout + result.stderr)
    print(result.stdout + result.stderr)
    assert result.returncode == 0 and 'SCRIPT ERROR' not in result.stderr and '[ALL PASS]' in result.stdout
finally:
    server.stop()
    if display:
        display.terminate()
        display.wait(timeout=5)
