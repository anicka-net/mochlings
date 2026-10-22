#!/usr/bin/env python3
"""Deterministic screenshot harness for visual review in Project Mochi.

Follows the isolation pattern from scripts/run_playtest_validation.py:
- Temporary workspace copy of terrarium/
- Ephemeral port allocated and patched into network_client.gd and visual_harness.gd
- Isolated Xvfb virtual display
- Authoritative headless Python backend
- Real GL context under Xvfb for Godot
- Manifest generation and PNG validation
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import time

try:
    from huggingface_hub.constants import HF_HUB_CACHE
except ImportError:
    HF_HUB_CACHE = os.environ.get("HF_HUB_CACHE", "")

PNG_SIG = b"\x89PNG\r\n\x1a\n"
REQUIRED_EXPLICIT_FRAMES = {
    "overview_full",
    "idle_follow",
    "walk_0",
    "walk_1",
    "walk_2",
    "walk_3",
    "interaction_point",
    "science_overlay",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic screenshot harness for visual review."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="artifacts/visual",
        help="Output directory for frames, logs, and manifest (default: artifacts/visual)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic world seed (default: 42)",
    )
    parser.add_argument(
        "--creatures", type=int, choices=(1, 2, 3), default=1,
        help="Independent founders to render; three does not demonstrate birth",
    )
    return parser.parse_args()


def get_git_head(repo_root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    git_head = get_git_head(root)
    output = Path(tempfile.mkdtemp(prefix="mochi-visual-harness-"))

    # Copy terrarium directory cleanly
    shutil.copytree(
        root / "terrarium",
        output / "terrarium",
        ignore=shutil.ignore_patterns(".godot", "saves"),
    )

    # Allocate ephemeral port
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    # Patch port into client scripts
    for name in ("network_client.gd", "visual_harness.gd"):
        path = output / "terrarium/scripts" / name
        if path.exists():
            path.write_text(path.read_text().replace("8765", str(port)))

    env = dict(
        os.environ,
        HF_HUB_CACHE=HF_HUB_CACHE,
        PYTHONPATH=str(root),
        XDG_DATA_HOME=str(output / "data"),
        XDG_CACHE_HOME=str(output / "cache"),
        XDG_CONFIG_HOME=str(output / "config"),
        MOCHI_HARNESS_OUT=str(out_dir),
        MOCHI_HARNESS_SEED=str(args.seed),
        MOCHI_HARNESS_CREATURES=str(args.creatures),
    )

    for d in (output / "data", output / "cache", output / "config"):
        d.mkdir(parents=True, exist_ok=True)

    server = None
    display = None
    server_log_file = None
    godot_log_path = out_dir / "harness_godot.log"
    server_log_path = out_dir / "harness_server.log"

    print(f"Visual Harness Workspace: {output}")
    print(f"Output Artifacts:        {out_dir}")
    print(f"Port:                    {port}")
    print(f"Seed:                    {args.seed}")

    try:
        # Launch isolated Xvfb display
        xvfb_log_path = output / "xvfb.log"
        with xvfb_log_path.open("w") as xvfb_log:
            display = subprocess.Popen(
                ["Xvfb", "-displayfd", "1", "-screen", "0", "1280x800x24"],
                stdout=subprocess.PIPE,
                stderr=xvfb_log,
            )
            if not select.select([display.stdout], [], [], 10)[0]:
                raise RuntimeError("Xvfb did not provide an isolated display")
            display_num = display.stdout.readline().decode().strip()
            env["DISPLAY"] = ":" + display_num
            print(f"Isolated Display:        :{display_num}")

        # Launch backend server
        server_log_file = server_log_path.open("w")
        server_cmd = [
            sys.executable,
            "-m",
            "mochi.terrarium.cli",
            "--headless",
            "--offline",
            "--port",
            str(port),
            "--seed",
            str(args.seed),
            "--creatures",
            str(args.creatures),
        ]
        server = subprocess.Popen(
            server_cmd,
            cwd=output,
            env=env,
            stdout=server_log_file,
            stderr=subprocess.STDOUT,
        )

        # Wait for backend readiness
        for _ in range(80):
            if server.poll() is not None:
                raise RuntimeError(
                    f"Server exited unexpectedly (code {server.returncode}); inspect {server_log_path}"
                )
            with socket.socket() as probe:
                probe.settimeout(0.1)
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.25)
        else:
            raise RuntimeError("Backend server readiness timed out")

        time.sleep(0.3)  # Let readiness probe release socket

        # Run Godot visual harness (non-headless under Xvfb)
        godot_cmd = [
            "godot",
            "--path",
            str(output / "terrarium"),
            "--fixed-fps",
            "60",
            "--disable-vsync",
            "-s",
            "res://scripts/visual_harness.gd",
        ]
        print(f"Running Godot: {' '.join(godot_cmd)}")

        try:
            godot_res = subprocess.run(
                godot_cmd,
                cwd=output,
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            godot_out = godot_res.stdout + godot_res.stderr
            godot_log_path.write_text(godot_out)
            print(godot_out, flush=True)

            if godot_res.returncode != 0:
                print(
                    f"[!] ERROR: Godot harness returned non-zero exit code {godot_res.returncode}",
                    file=sys.stderr,
                )
                return godot_res.returncode
        except subprocess.TimeoutExpired as exc:
            godot_out = (exc.stdout or "") + (exc.stderr or "")
            godot_log_path.write_text(godot_out)
            print(f"[!] ERROR: Godot harness timed out (180 s):\n{godot_out}", file=sys.stderr)
            return 1

        # Read frames.json written by Godot
        frames_path = out_dir / "frames.json"
        if not frames_path.exists():
            print(f"[!] ERROR: frames.json missing in {out_dir}", file=sys.stderr)
            return 1

        try:
            frames_data = json.loads(frames_path.read_text(encoding="utf-8"))
        except Exception as err:
            print(f"[!] ERROR: Failed to parse frames.json: {err}", file=sys.stderr)
            return 1

        if isinstance(frames_data, dict) and "frames" in frames_data:
            frames = frames_data["frames"]
        elif isinstance(frames_data, list):
            frames = frames_data
        else:
            print(f"[!] ERROR: Unexpected frames.json schema: {type(frames_data)}", file=sys.stderr)
            return 1

        # Verify frames and PNG signatures
        frame_names = {f.get("name") for f in frames}
        missing_explicit = REQUIRED_EXPLICIT_FRAMES - frame_names
        if missing_explicit:
            print(f"[!] ERROR: Missing required frames: {sorted(missing_explicit)}", file=sys.stderr)
            return 1

        zone_frames = [n for n in frame_names if n and n.startswith("zone_")]
        if len(zone_frames) < 5:
            print(
                f"[!] ERROR: Expected at least 5 zone_* frames, found {len(zone_frames)}: {zone_frames}",
                file=sys.stderr,
            )
            return 1

        missing_or_corrupt_files = []
        for f in frames:
            file_name = f.get("file")
            if not file_name:
                missing_or_corrupt_files.append(f"Frame {f.get('name')} missing 'file' attribute")
                continue
            file_path = out_dir / file_name
            if not file_path.is_file():
                missing_or_corrupt_files.append(f"Frame file not found: {file_path}")
                continue
            if file_path.stat().st_size == 0:
                missing_or_corrupt_files.append(f"Frame file is empty: {file_path}")
                continue
            with file_path.open("rb") as fp:
                sig = fp.read(8)
                if sig != PNG_SIG:
                    missing_or_corrupt_files.append(
                        f"Frame file has invalid PNG signature ({sig!r}): {file_path}"
                    )

        if missing_or_corrupt_files:
            for err in missing_or_corrupt_files:
                print(f"[!] ERROR: {err}", file=sys.stderr)
            return 1

        # Write merged manifest.json
        manifest = {
            "seed": args.seed,
            "founder_count": args.creatures,
            "git_head": git_head,
            "frames": frames,
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        print(f"\n====================================================================")
        print(f" Manifest successfully written to: {manifest_path}")
        print(f" Total frames validated: {len(frames)} (seed: {args.seed}, git: {git_head})")
        print(f"====================================================================")
        for f in frames:
            name = f.get("name", "")
            fname = f.get("file", "")
            mode = f.get("camera_mode", "")
            scroll = f.get("scroll", [])
            scale = f.get("meter_to_pixels", 0.0)
            note = f.get("note", "")
            print(f"  • {name:20s} -> {fname:25s} [mode={mode}, scroll={scroll}, scale={scale}] ({note})")

        return 0

    finally:
        if server_log_file is not None and not server_log_file.closed:
            server_log_file.close()

        for proc in (server, display):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        shutil.rmtree(output, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
