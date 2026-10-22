from pathlib import Path
import json,os,select,shutil,subprocess,tempfile
from mochi.terrarium.population_session import PopulationSession
from mochi.terrarium.server import TerrariumServer
root=Path.cwd()  # run from the repository root
out=Path('/tmp/mochi-family-20261022/real-capture');out.mkdir(exist_ok=True)
work=Path(tempfile.mkdtemp(prefix='mochi-family-capture-'));project=work/'terrarium'
shutil.copytree(root/'terrarium',project,ignore=shutil.ignore_patterns('.godot','saves'))
session=PopulationSession(seed=42,count=2,habitat_profile='layered_habitat',family_demo=True)
session.set_paused(True)
server=TerrariumServer(session,port=0);server.start()
p=project/'scripts/network_client.gd';p.write_text(p.read_text().replace('8765',str(server.port)))
script='''extends SceneTree
var main: Node
var latest: Dictionary = {}
func _init():
    call_deferred("run_capture")
func run_capture():
    main = load("res://scenes/main.tscn").instantiate()
    root.add_child(main)
    main.get_node("NetworkClient").world_state_updated.connect(func(s): latest = s)
    for i in range(600):
        await process_frame
        if latest.get("mochlings", []).size() == 2: break
    assert(latest.get("mochlings", []).size() == 2)
    main.get_node("TerrariumView").camera_mode = "overview"
    for i in range(2): await step_once()
    assert(latest["family"]["pairs"][0]["ready"])
    for i in range(20): await process_frame
    await capture("founders-ready")
    main._family_ui.get_node("VBox/BtnPair").pressed.emit()
    for i in range(600):
        await process_frame
        if latest["family"]["pending_birth"] != null: break
    assert(latest["family"]["pending_birth"] != null)
    await save_world("pending-family")
    for i in range(20): await step_once()
    assert(latest["mochlings"].size() == 3)
    var child = latest["mochlings"][2]
    assert(child["lineage"]["age_seconds"] == 0)
    assert(child["state"]["memory_bank_count"] == 0)
    assert(child["state"]["action_event_seq"] == 0)
    main._creature_selector.select_creature(str(child["id"]))
    for i in range(30): await process_frame
    await capture("family-newborn")
    await save_world("newborn-family")
    var f = FileAccess.open(OS.get_environment("MOCHI_CAPTURE_OUT") + "/birth-world-state.json", FileAccess.WRITE)
    f.store_string(JSON.stringify(latest, "  "))
    f.close()
    for i in range(3): await step_once()
    for i in range(15): await process_frame
    await capture("family-child-decisions")
    main.get_node("TerrariumView").camera_mode = "follow"
    for i in range(30): await process_frame
    await capture("family-child-follow")
    main._on_toggle_debug()
    for i in range(10): await process_frame
    await capture("family-child-science")
    print("[ALL PASS] actual TCP family birth through Godot pairing button, newborn empty, child own decisions ", latest["mochlings"][2]["state"]["action_event_seq"])
    quit(0)
func step_once():
    var target = int(latest.get("tick", 0)) + 1
    main._send_command({"command":"step"})
    for j in range(600):
        await process_frame
        if int(latest.get("tick", 0)) >= target: break
    assert(int(latest.get("tick", 0)) == target)
func save_world(label: String):
    var path = OS.get_environment("MOCHI_CAPTURE_OUT") + "/" + label + ".json"
    main._send_command({"command":"save_world", "filepath":path})
    for j in range(300):
        await process_frame
        if FileAccess.file_exists(path): break
    assert(FileAccess.file_exists(path))
func capture(label: String):
    await process_frame
    var img = root.get_texture().get_image()
    assert(img != null)
    assert(img.save_png(OS.get_environment("MOCHI_CAPTURE_OUT") + "/" + label + ".png") == OK)
'''
(project/'scripts/capture_family.gd').write_text(script)
env=dict(os.environ,MOCHI_CAPTURE_OUT=str(out),XDG_DATA_HOME=str(work/'data'),XDG_CONFIG_HOME=str(work/'config'),XDG_CACHE_HOME=str(work/'cache'))
display=None
try:
 with (out/'xvfb.log').open('w') as log:
  display=subprocess.Popen(['Xvfb','-displayfd','1','-screen','0','1280x800x24'],stdout=subprocess.PIPE,stderr=log)
  assert select.select([display.stdout],[],[],10)[0]
  env['DISPLAY']=':'+display.stdout.readline().decode().strip()
 result=subprocess.run(['godot','--path',str(project),'--fixed-fps','60','--disable-vsync','-s','res://scripts/capture_family.gd'],env=env,capture_output=True,text=True,timeout=90)
 (out/'godot.log').write_text(result.stdout+result.stderr)
 print(result.stdout+result.stderr)
 assert result.returncode==0 and 'SCRIPT ERROR' not in result.stderr and '[ALL PASS]' in result.stdout
 (out/'receipt.json').write_text(json.dumps({'seed':42,'scenario':'explicit family_demo=True; authored spatial conditions only; actual CPU controllers and player pair command','profile':session.habitat.profile,'tick':session.habitat.tick,'selected_actor':'mochi-3','births':session.runtime.family.birth_counter,'source':'actual loopback TCP and Godot Pair Mochlings button; no fixture or body/model overrides','project_copy':str(project)},indent=2))
finally:
 server.stop()
 if display is not None:display.terminate();display.wait(timeout=5)
