"""Isolated Godot validator; never kill unrelated listeners or X servers."""
import argparse
import os
from pathlib import Path
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from huggingface_hub.constants import HF_HUB_CACHE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='Validate an explicit local bridge in the real Godot client')
    args = parser.parse_args()
    checkpoint_args = ['--checkpoint', str(args.checkpoint.resolve())] if args.checkpoint else []
    root=Path(__file__).resolve().parent.parent
    output=Path(tempfile.mkdtemp(prefix='mochi-final-playtest-'))
    shutil.copytree(root/'terrarium',output/'terrarium',ignore=shutil.ignore_patterns('.godot','saves'))
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    for name in ('network_client.gd','playtest_validator.gd'):
        path=output/'terrarium/scripts'/name
        path.write_text(path.read_text().replace('8765',str(port)))
    env=dict(os.environ,HF_HUB_CACHE=HF_HUB_CACHE,PYTHONPATH=str(root),
             XDG_DATA_HOME=str(output/'data'),XDG_CACHE_HOME=str(output/'cache'),XDG_CONFIG_HOME=str(output/'config'))
    server=None;display=None
    print(f'Artifacts: {output}',flush=True)
    try:
        with (output/'xvfb.log').open('w') as log:
            display=subprocess.Popen(['Xvfb','-displayfd','1','-screen','0','1280x800x24'],stdout=subprocess.PIPE,stderr=log)
            if not select.select([display.stdout],[],[],5)[0]:
                raise RuntimeError('Xvfb did not provide an isolated display')
            env['DISPLAY']=':'+display.stdout.readline().decode().strip()
            with (output/'server.log').open('w') as serverlog:
                server=subprocess.Popen([sys.executable,'-m','mochi.terrarium.cli','--headless','--offline','--port',str(port), *checkpoint_args],
                                        cwd=output,env=env,stdout=serverlog,stderr=subprocess.STDOUT)
                for _ in range(80):
                    if server.poll() is not None:raise RuntimeError('Server exited; inspect server.log')
                    with socket.socket() as probe:
                        probe.settimeout(.1)
                        if probe.connect_ex(('127.0.0.1',port))==0:break
                    time.sleep(.25)
                else:raise RuntimeError('Server readiness timed out')
                time.sleep(.3)  # Let the readiness probe relinquish ownership.
                framing=subprocess.run(['godot','--headless','--path',str(output/'terrarium'),'-s','res://scripts/network_framing_validator.gd'],
                                       cwd=output,env=env,capture_output=True,text=True,timeout=15)
                print(framing.stdout+framing.stderr,flush=True)
                if framing.returncode: return framing.returncode
                try:
                    result=subprocess.run(['godot','--path',str(output/'terrarium'),'-s','res://scripts/playtest_validator.gd'],
                                          cwd=output,env=env,capture_output=True,text=True,timeout=120)
                    (output/'validator.log').write_text(result.stdout+result.stderr)
                    print(result.stdout+result.stderr,flush=True)
                    return result.returncode
                except subprocess.TimeoutExpired as exc:
                    out = str(exc.stdout or "") + str(exc.stderr or "")
                    (output/'validator.log').write_text(out)
                    print("TIMEOUT output:\n" + out, flush=True)
                    raise
    finally:
        for process in (server,display):
            if process is not None and process.poll() is None:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()


if __name__=='__main__':raise SystemExit(main())
