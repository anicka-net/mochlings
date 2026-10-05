"""Command-line interface to launch the Playable Terrarium vertical slice."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.server import TerrariumServer
from mochi.terrarium.session import TerrariumSession


def parse_args(args=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project Mochi — Playable Terrarium Vertical Slice",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    default_ckpt = (
        "checkpoints/grounding/childes_mvp010_bridge.pt"
        if Path("checkpoints/grounding/childes_mvp010_bridge.pt").exists()
        else "checkpoints/grounding/childes_mvp07b_bridge.pt"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=default_ckpt,
        help="Path to trained bridge checkpoint",
    )
    parser.add_argument(
        "--ancestor",
        type=str,
        default="qyxu1994/instanton-childes-heavy",
        help="Ancestor model repository or local path",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for world and creature generation",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind the TCP server",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port to bind the TCP server",
    )
    parser.add_argument(
        "--tick-rate",
        type=float,
        default=2.5,
        help="Base simulation tick rate in Hz",
    )
    parser.add_argument(
        "--headless",
        "--no-gui",
        action="store_true",
        help="Run headless server only (do not launch Godot frontend)",
    )
    parser.add_argument(
        "--godot-bin",
        type=str,
        default="godot",
        help="Path to Godot 4 executable",
    )
    parser.add_argument(
        "--log-session",
        action="store_true",
        help="Log telemetry steps to logs/sessions/",
    )
    parser.add_argument(
        "--load",
        type=str,
        default=None,
        help="Path to a saved terrarium JSON state to restore",
    )
    return parser.parse_args(args)


def main(args=None) -> int:
    parsed = parse_args(args)

    print("=" * 65)
    print(" 🌸 PROJECT MOCHI — PLAYABLE TERRARIUM VERTICAL SLICE 🌸")
    print("=" * 65)
    print(f"[*] Checkpoint : {parsed.checkpoint}")
    print(f"[*] Ancestor   : {parsed.ancestor}")
    print(f"[*] Seed       : {parsed.seed}")
    print(f"[*] Server     : {parsed.host}:{parsed.port} (tick rate: {parsed.tick_rate} Hz)")
    print(f"[*] GUI Mode   : {'Headless (server only)' if parsed.headless else 'Godot 4 Client'}")
    print("=" * 65)

    # Initialize appearance from seed
    appearance = MochlingAppearance(pattern_seed=parsed.seed)

    # Initialize authoritative Python session
    print("[*] Initializing neural brain and terrarium physics (CPU FP32)...")
    t0 = time.time()
    try:
        session = TerrariumSession(
            checkpoint_path=parsed.checkpoint,
            ancestor_name=parsed.ancestor,
            seed=parsed.seed,
            device="cpu",
            appearance=appearance,
            log_session=parsed.log_session,
        )
    except FileNotFoundError as err:
        print(f"\n[!] CRITICAL STARTUP ERROR:\n    {err}\n")
        print("[!] Expected path: " + parsed.checkpoint)
        print("[!] The playable terrarium requires the trained MVP-0.7b bridge checkpoint.")
        print("[!] Terminating cleanly.")
        return 1
    print(f"[*] Brain initialized in {time.time() - t0:.2f}s.")

    # Load initial save if provided
    if parsed.load:
        print(f"[*] Restoring world state from {parsed.load}...")
        session.dispatch_command({"command": "load_world", "filepath": parsed.load})

    # Start TCP server
    server = TerrariumServer(
        session=session,
        host=parsed.host,
        port=parsed.port,
        base_tick_rate=parsed.tick_rate,
    )
    server.start()
    print(f"[*] TCP server listening on {parsed.host}:{parsed.port}")

    godot_proc: Optional[subprocess.Popen] = None
    if not parsed.headless:
        # Check for Godot executable
        godot_path = shutil.which(parsed.godot_bin)
        if not godot_path:
            print(f"[!] Warning: Godot binary '{parsed.godot_bin}' not found in PATH.")
            print("[!] Running in headless mode. Connect with Godot client manually.")
        else:
            repo_root = Path(__file__).resolve().parent.parent.parent
            terrarium_dir = repo_root / "terrarium"
            if not terrarium_dir.exists():
                print(f"[!] Warning: Terrarium project directory not found at {terrarium_dir}")
            else:
                print(f"[*] Launching Godot client: {godot_path} --path {terrarium_dir} ...")
                godot_env = os.environ.copy()
                godot_proc = subprocess.Popen(
                    [godot_path, "--path", str(terrarium_dir)],
                    env=godot_env,
                )

    print("\n[+] Terrarium running! Press Ctrl+C to terminate.\n")
    try:
        while True:
            if godot_proc is not None:
                ret = godot_proc.poll()
                if ret is not None:
                    print(f"[*] Godot client exited (code {ret}). Shutting down...")
                    break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[*] Interrupted by user. Shutting down...")
    finally:
        if godot_proc is not None and godot_proc.poll() is None:
            print("[*] Terminating Godot process...")
            godot_proc.terminate()
            try:
                godot_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                godot_proc.kill()

        print("[*] Stopping TCP server...")
        server.stop()
        print("[*] Terrarium vertical slice stopped cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
