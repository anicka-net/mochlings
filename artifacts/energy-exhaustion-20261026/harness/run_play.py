#!/usr/bin/env python3
"""Run the real Godot client against a real family backend under Xvfb.

Copies terrarium/, patches the port, allocates a display, launches the
authoritative CPU backend with --family-demo, then runs an audit play scene
that behaves like a caretaker and captures actual PNG frames.
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import select

from huggingface_hub.constants import HF_HUB_CACHE

ROOT = Path(__file__).resolve().parents[3]
HARNESS = Path(__file__).resolve().parent
OUT = Path(os.environ.get('MOCHI_AUDIT_OUT', '/tmp/mochi-audit'))
# Default to THIS harness's probe. The audit harness this file was forked from
# ships a different default scene that is not copied here.
SCENE = 'res://scripts/audit_exhaustion.gd'


def main():
    scene = sys.argv[1] if len(sys.argv) > 1 else SCENE
    shots = OUT / 'shots'
    shots.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='mochi-audit-play-'))
    shutil.copytree(ROOT / 'terrarium', work / 'terrarium',
                    ignore=shutil.ignore_patterns('.godot', 'saves'))
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    net = work / 'terrarium/scripts/network_client.gd'
    net.write_text(net.read_text().replace('8765', str(port)))
    for probe in HARNESS.glob('audit_*.gd'):
        target = work / 'terrarium/scripts' / probe.name
        target.write_text(probe.read_text().replace('8765', str(port)))

    # Keep the real Hugging Face cache: the frozen ancestor must resolve offline.
    env = dict(os.environ, PYTHONPATH=str(ROOT), HF_HUB_CACHE=HF_HUB_CACHE,
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               XDG_DATA_HOME=str(work / 'data'), XDG_CONFIG_HOME=str(work / 'config'))
    display = None
    server = None
    try:
        with (work / 'xvfb.log').open('w') as log:
            display = subprocess.Popen(['Xvfb', '-displayfd', '1', '-screen', '0', '1280x800x24'],
                                       stdout=subprocess.PIPE, stderr=log)
            if not select.select([display.stdout], [], [], 5)[0]:
                raise RuntimeError('Xvfb did not provide a display')
            env['DISPLAY'] = ':' + display.stdout.readline().decode().strip()
        with (work / 'server.log').open('w') as serverlog:
            # The backend resolves saves relative to its own working directory, so
            # it must not run in the real checkout: a probe that presses Ctrl+S
            # would overwrite the caretaker's own habitat save. The checkpoint is
            # resolved from the package root (mochi/terrarium/cli.py passes
            # repo_root itself), so running from a temp workspace is safe.
            server = subprocess.Popen(
                [sys.executable, '-m', 'mochi.terrarium.cli', '--headless', '--offline',
                 '--creatures', '2', '--family-demo', '--seed', '42', '--port', str(port)],
                cwd=str(work), env=env, stdout=serverlog, stderr=subprocess.STDOUT)
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError('backend exited; see ' + str(work / 'server.log'))
                with socket.socket() as probe:
                    probe.settimeout(.1)
                    if probe.connect_ex(('127.0.0.1', port)) == 0:
                        break
                time.sleep(.25)
            else:
                raise RuntimeError('backend readiness timeout')
        time.sleep(.3)
        env['MOCHI_HARNESS_OUT'] = str(shots)
        env['MOCHI_HARNESS_BACKEND_CWD'] = str(work)
        with (OUT / 'godot.log').open('w') as gdlog:
            result = subprocess.run(['godot', '--path', str(work / 'terrarium'), '-s', scene],
                                    cwd=str(ROOT), env=env, stdout=gdlog,
                                    stderr=subprocess.STDOUT, timeout=400)
        print(open(OUT / 'godot.log').read()[-15000:])
        return result.returncode
    finally:
        for proc in (server, display):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == '__main__':
    raise SystemExit(main())
