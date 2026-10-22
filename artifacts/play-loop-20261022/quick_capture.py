from pathlib import Path
import json,os,select,shutil,subprocess,tempfile
from mochi.terrarium.population_session import PopulationSession
from mochi.terrarium.server import TerrariumServer
root=Path('/home/anicka/playground/mochlings')
out=Path('/tmp/mochi-play-loop-20261022/final-capture');out.mkdir(exist_ok=True)
work=Path(tempfile.mkdtemp(prefix='mochi-population-capture-'))
project=work/'terrarium'
shutil.copytree(root/'terrarium',project,ignore=shutil.ignore_patterns('.godot','saves'))
session=PopulationSession(seed=42,count=2,habitat_profile='layered_habitat')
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
    for i in range(300):
        await process_frame
        if latest.get("mochlings", []).size() == 2: break
    assert(latest.get("mochlings", []).size() == 2)
    for i in range(14):
        var target = int(latest.get("tick", 0)) + 1
        main.get_node("NetworkClient").send_command({"command":"step"})
        for j in range(300):
            await process_frame
            if int(latest.get("tick", 0)) >= target: break
        assert(int(latest.get("tick", 0)) == target)
    main._creature_selector.select_creature("mochi-2")
    main.get_node("TerrariumView").camera_mode = "overview"
    for i in range(30): await process_frame
    await capture("two-founders")
    main.get_node("DebugOverlay").toggle_overlay()
    for i in range(5): await process_frame
    await capture("second-actor-science")
    main.get_node("DebugOverlay").toggle_overlay()
    main.get_node("LearningPlanePanel").toggle_plane()
    for i in range(5): await process_frame
    await capture("second-actor-learning")
    var f = FileAccess.open(OS.get_environment("MOCHI_CAPTURE_OUT") + "/world-state.json", FileAccess.WRITE)
    f.store_string(JSON.stringify(latest, "  "))
    f.close()
    print("[ALL PASS] real TCP two-actor capture, selected mochi-2, tick ", latest["tick"])
    quit(0)
func capture(label: String):
    await process_frame
    var img = root.get_texture().get_image()
    assert(img != null)
    assert(img.save_png(OS.get_environment("MOCHI_CAPTURE_OUT") + "/" + label + ".png") == OK)
'''
(project/'scripts/quick_capture.gd').write_text(script)
env=dict(os.environ,MOCHI_CAPTURE_OUT=str(out),XDG_DATA_HOME=str(work/'data'),XDG_CONFIG_HOME=str(work/'config'),XDG_CACHE_HOME=str(work/'cache'))
display=None
try:
    with (out/'xvfb.log').open('w') as log:
        display=subprocess.Popen(['Xvfb','-displayfd','1','-screen','0','1280x800x24'],stdout=subprocess.PIPE,stderr=log)
        assert select.select([display.stdout],[],[],10)[0]
        env['DISPLAY']=':'+display.stdout.readline().decode().strip()
    result=subprocess.run(['godot','--path',str(project),'--fixed-fps','60','--disable-vsync','-s','res://scripts/quick_capture.gd'],env=env,capture_output=True,text=True,timeout=60)
    (out/'godot.log').write_text(result.stdout+result.stderr)
    print(result.stdout+result.stderr)
    assert result.returncode==0 and 'SCRIPT ERROR' not in result.stderr
    (out/'receipt.json').write_text(json.dumps({'seed':42,'founders':2,'tick':session.habitat.tick,'selected_actor':'mochi-2','profile':session.habitat.profile,'source':'actual CPU controllers through loopback TCP; no fixture replay','project_copy':str(project)},indent=2))
finally:
    server.stop()
    if display is not None:display.terminate();display.wait(timeout=5)
