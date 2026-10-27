#!/usr/bin/env python3
"""Client integration smoke test: real Godot client against the real backend.

This is **not** a human playtest. It drives the actual `main.tscn` scene against the
authoritative CPU backend and checks the six integration points the stabilization pass
requires: offline launch with the frozen checkpoint and `cozy-v2`, pairing through the
family panel's Pair button, newborn appearance and selection, pause/resume, hand-feeding,
save/load/reset, and opt-in telemetry continuing through a world reset and a load.

What it cannot verify: rendering quality, frame rate, whether the controls feel right, and
whether a human finds the creature engaging. Those need a person at a keyboard.

The telemetry continuity check reads the backend's JSONL file produced by
`--log-session`, so it exercises the same code path the playtest guide tells a human to
use.
"""
from __future__ import annotations

import json
import os
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HARNESS = Path(__file__).resolve().parent
OUT = Path(os.environ.get("MOCHI_SMOKE_OUT", "/tmp/mochi-smoke"))
SCENE = "res://scripts/smoke_client.gd"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def check_telemetry(log_file: Path) -> dict:
    """Validate the JSONL telemetry: continuity through reset and load."""
    lines = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
    epochs = [line["timeline_epoch"] for line in lines]
    ticks = [(line["timeline_epoch"], line["world_tick"]) for line in lines]
    duplicated = len(ticks) - len(set(ticks))
    epoch_bumps = sorted({epoch for epoch in epochs})
    per_epoch = {epoch: sum(1 for value in epochs if value == epoch) for epoch in epoch_bumps}
    actors_ok = all(line["actors"] for line in lines)
    keys = ("actor", "tick", "proposed_verb", "executed_verb", "status",
            "nutrition_gained", "energy_before", "energy_after", "exhausted", "resting")
    fields_ok = all(all(key in row for key in keys)
                    for line in lines for row in line["actors"])
    # Every epoch after the first is a reset or a load; each must hold decisions.
    late_epochs_with_decisions = {epoch: count for epoch, count in per_epoch.items()
                                 if epoch > epoch_bumps[0] and count > 0}
    return {
        "log_file": str(log_file),
        "lines": len(lines),
        "epochs": epoch_bumps,
        "lines_per_epoch": per_epoch,
        "duplicate_epoch_tick_keys": duplicated,
        "timeline_epoch_present": all("timeline_epoch" in line for line in lines),
        "actors_present_in_every_line": actors_ok,
        "telemetry_fields_present": fields_ok,
        "epochs_after_the_first_with_decisions": late_epochs_with_decisions,
        "passed": bool(lines) and duplicated == 0 and len(epoch_bumps) >= 3
        and actors_ok and fields_ok and all(count > 0 for count in per_epoch.values()),
    }


def main() -> int:
    shots = OUT / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="mochi-smoke-"))
    shutil.copytree(ROOT / "terrarium", work / "terrarium",
                    ignore=shutil.ignore_patterns(".godot", "saves"))
    port = _free_port()
    net = work / "terrarium/scripts/network_client.gd"
    net.write_text(net.read_text().replace("8765", str(port)))
    target = work / "terrarium/scripts" / Path(SCENE).name
    target.write_text((HARNESS / Path(SCENE).name).read_text().replace("8765", str(port)))
    # The backend writes telemetry to `logs/sessions` relative to its own cwd, which is
    # the temp workspace here - the same default path the playtest guide documents.
    logs = work / "logs" / "sessions"

    env = dict(os.environ, PYTHONPATH=str(ROOT), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",
               XDG_DATA_HOME=str(work / "data"), XDG_CONFIG_HOME=str(work / "config"))
    display = None
    server = None
    try:
        with (work / "xvfb.log").open("w") as xlog:
            display = subprocess.Popen(
                ["Xvfb", "-displayfd", "1", "-screen", "0", "1280x800x24"],
                stdout=subprocess.PIPE, stderr=xlog)
            if not select.select([display.stdout], [], [], 5)[0]:
                raise RuntimeError("Xvfb did not provide a display")
            env["DISPLAY"] = ":" + display.stdout.readline().decode().strip()
        with (work / "server.log").open("w") as serverlog:
            server = subprocess.Popen(
                [sys.executable, "-m", "mochi.terrarium.cli", "--headless", "--offline",
                 "--creatures", "2", "--family-demo", "--seed", "42",
                 "--port", str(port), "--log-session"],
                cwd=str(work), env=env, stdout=serverlog, stderr=subprocess.STDOUT)
            for _ in range(160):
                if server.poll() is not None:
                    raise RuntimeError("backend exited; see " + str(work / "server.log"))
                with socket.socket() as probe:
                    probe.settimeout(0.1)
                    if probe.connect_ex(("127.0.0.1", port)) == 0:
                        break
                time.sleep(0.25)
            else:
                raise RuntimeError("backend readiness timeout")
        time.sleep(0.4)
        env["MOCHI_HARNESS_OUT"] = str(shots)
        env["MOCHI_HARNESS_BACKEND_CWD"] = str(work)
        with (OUT / "godot.log").open("w") as gdlog:
            result = subprocess.run(["godot", "--path", str(work / "terrarium"),
                                     "-s", SCENE],
                                    cwd=str(ROOT), env=env, stdout=gdlog,
                                    stderr=subprocess.STDOUT, timeout=600)
        print((OUT / "godot.log").read_text()[-15000:])
        files = sorted(logs.glob("*.jsonl")) if logs.exists() else []
        report = {"godot_exit": result.returncode, "log_files": [str(f) for f in files]}
        if not files:
            report["telemetry"] = {"passed": False, "reason": "no telemetry file written"}
        else:
            report["telemetry"] = check_telemetry(files[0])
        report["passed"] = bool(result.returncode == 0
                                and report["telemetry"].get("passed"))
        (OUT / "smoke-report.json").write_text(json.dumps(report, indent=1))
        print("--- smoke report ---")
        print(json.dumps(report, indent=1))
        return 0 if report["passed"] else 1
    finally:
        for proc in (server, display):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
