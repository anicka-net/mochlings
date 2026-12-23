"""Command-line interface to launch the Playable Terrarium vertical slice."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from mochi.checkpoints import (
    CHECKPOINT_CATALOG,
    DEFAULT_HF_REPO,
    DEFAULT_HF_REVISION,
    LATEST_CHECKPOINT_ID,
    resolve_checkpoint,
)
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.day_cycle import CARE_PROFILES
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.server import TerrariumServer
from mochi.terrarium.session import TerrariumSession


def parse_args(args=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project Mochi — Playable Terrarium Vertical Slice",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Explicit local bridge checkpoint path. Missing explicit paths fail; no fallback is used.",
    )
    parser.add_argument(
        "--checkpoint-id",
        type=str,
        choices=sorted(CHECKPOINT_CATALOG),
        default=LATEST_CHECKPOINT_ID,
        help="Named checkpoint to resolve locally or fetch from Hugging Face",
    )
    parser.add_argument(
        "--checkpoint-repo",
        type=str,
        default=DEFAULT_HF_REPO,
        help="Hugging Face model repo containing published Mochi bridge checkpoints",
    )
    parser.add_argument(
        "--checkpoint-revision",
        type=str,
        default=None,
        help="Hugging Face revision/branch override when downloading a missing checkpoint (defaults to catalogue spec)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Never download missing checkpoints; fail loudly instead",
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
        default=None,
        help="Random seed for world and creature generation (default: fresh random seed per run)",
    )
    parser.add_argument(
        "--creatures",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help="Number of independent founders sharing the habitat "
             "(default 1, or 2 with --family-demo; three is not a birth)",
    )
    parser.add_argument("--family-demo", action="store_true",
                        help="Prepared nest-side birth scenario (defaults to two founders)")
    parser.add_argument(
        "--max-creatures",
        type=int,
        default=6,
        help="Maximum Mochlings allowed in the habitat before archiving (2..12, default 6)",
    )
    parser.add_argument(
        "--care-profile",
        type=str,
        default=None,
        choices=list(CARE_PROFILES),
        help=("Authored world pacing profile. Defaults to cozy-v3 with --family-demo "
              "and legacy otherwise (cozy-v2 remains available via --care-profile cozy-v2 "
              "for comparative research)."),
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.environ.get("MOCHI_HOST") or "127.0.0.1",
        help="Host interface to bind the TCP server (or MOCHI_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MOCHI_PORT") or 8765),
        help="Port to bind the TCP server (0 for ephemeral, or MOCHI_PORT)",
    )
    parser.add_argument(
        "--tick-rate",
        type=float,
        default=20.0,
        help="Authoritative physics/world-state rate in Hz; cognition remains at 2.5 Hz",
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
        "--record-history",
        action="store_true",
        help="Record a passive spatial history of what physically happened where "
             "(off by default; written to logs/history/ at shutdown). It never "
             "affects decisions, rewards, food or physics.",
    )
    parser.add_argument(
        "--starter-food",
        action="store_true",
        help="Scenario option (family demo only): place one ordinary food entity at "
             "each newborn's spawn position at birth. Off by default.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=list(TerrariumHabitat.KNOWN_PROFILES),
        default=None,
        help=("Habitat world profile (multi_biome, layered_habitat or flat_debug). "
              "Defaults to multi_biome with --family-demo and layered_habitat "
              "otherwise; an explicit --profile always wins."),
    )
    parser.add_argument(
        "--garden",
        type=str,
        choices=("off", "g1", "g2"),
        default="off",
        help=("Opt-in persistent garden: two rooted berry bushes that keep their identity "
              "across depletion and regrowth, replacing the ordinary standing berries. "
              "off = legacy world (default). g1 = depleted bushes visibly change shape, so "
              "ripeness is perceptible to the creature. g2 = a depleted bush looks identical "
              "to a ripe one, so the creature can only know from its own history."),
    )
    parser.add_argument(
        "--picnic-layout",
        action="store_true",
        default=False,
        help=("Opt-in Bramblebounce picnic layout (multi_biome): clear flat rolling lane in "
              "the Meadow with two fixed red-berry snack patches off either side and founders "
              "starting at the clearing's edge. Ordinary defaults are unchanged."),
    )
    parser.add_argument(
        "--day-length",
        type=float,
        default=240.0,
        help="Simulated seconds per full day/night cycle (phase 0 = noon)",
    )
    parser.add_argument(
        "--load",
        type=str,
        default=None,
        help="Path to a saved terrarium JSON state to restore",
    )
    parser.add_argument(
        "--speech-adapter",
        type=str,
        default="auto",
        help="Optional CPU speech adapter overlay ('auto', 'none', or path to .pt file)",
    )
    parser.add_argument(
        "--motor-adapter",
        type=str,
        default="auto",
        help="Optional CPU motor foraging adapter overlay ('auto', 'none', or path to .pt file)",
    )
    parsed = parser.parse_args(args)
    if parsed.profile is None:
        # The family demo now opens the spacious 4-biome world; every other
        # entry point keeps the historical 36m layered habitat. An explicit
        # --profile always wins over both defaults.
        parsed.profile = (
            TerrariumHabitat.PROFILE_MULTI_BIOME
            if parsed.family_demo
            else TerrariumHabitat.PROFILE_LAYERED_HABITAT
        )
    if parsed.seed is None:
        import random
        parsed.seed = random.SystemRandom().randint(1, 2_147_483_647)
        print(f"Using random world seed: {parsed.seed} (pass --seed {parsed.seed} to replay)")

    if parsed.creatures is None:
        # The family scenario is only meaningful with two founders, so asking for it
        # is enough: `--family-demo` alone now starts the intended world instead of
        # failing on a flag the player had no reason to know about. An explicit
        # number other than two is still an error, not silently overridden.
        parsed.creatures = 2 if parsed.family_demo else 1
    elif parsed.family_demo and parsed.creatures != 2:
        parser.error("--family-demo requires --creatures 2")
    if parsed.starter_food and not parsed.family_demo:
        parser.error("--starter-food requires --family-demo (births only happen there)")
    return parsed


def _resolve_speech_adapter_path(raw_value: str | None, repo_root: Path) -> Path | None:
    if not raw_value or raw_value.lower() == "none":
        return None
    if raw_value.lower() == "auto":
        for rel in (
            Path("mochi/adapters/speech_grounded_v3.pt"),
            Path("mochi/adapters/speech_grounded_v2.pt"),
            Path("artifacts/language-l1-20261107/adapter-grounded.pt"),
            Path("checkpoints/grounding/grounded_speech_adapter.pt"),
        ):
            candidate = repo_root / rel
            if candidate.exists():
                return candidate
        return None
    path = Path(raw_value)
    if not path.exists():
        raise FileNotFoundError(f"Speech adapter not found at {path}")
    return path


def _resolve_motor_adapter_path(raw_value: str | None, repo_root: Path) -> Path | None:
    if not raw_value or raw_value.lower() == "none":
        return None
    if raw_value.lower() == "auto":
        for rel in (
            Path("mochi/adapters/motor_foraging_v1.pt"),
            Path("checkpoints/grounding/motor_foraging_v1.pt"),
        ):
            candidate = repo_root / rel
            if candidate.exists():
                return candidate
        return None
    path = Path(raw_value)
    if not path.exists():
        raise FileNotFoundError(f"Motor adapter not found at {path}")
    return path


def main(args=None) -> int:
    parsed = parse_args(args)
    asset_root_env = os.environ.get("MOCHI_ASSET_ROOT")
    repo_root = Path(asset_root_env).resolve() if asset_root_env else Path(__file__).resolve().parent.parent.parent

    try:
        checkpoint_path = resolve_checkpoint(
            explicit_path=parsed.checkpoint,
            checkpoint_id=parsed.checkpoint_id,
            repo_id=parsed.checkpoint_repo,
            revision=parsed.checkpoint_revision,
            repo_root=repo_root,
            allow_download=not parsed.offline,
        )
        speech_adapter_path = _resolve_speech_adapter_path(parsed.speech_adapter, repo_root)
        motor_adapter_path = _resolve_motor_adapter_path(parsed.motor_adapter, repo_root)
    except (FileNotFoundError, ValueError, RuntimeError) as err:
        print(f"\n[!] CRITICAL CHECKPOINT ERROR:\n    {err}\n")
        print("[!] Refusing to substitute an older or unrelated bridge checkpoint.")
        print("[!] Publish/fetch the requested checkpoint or pass --checkpoint explicitly.")
        return 1

    print("=" * 65)
    print(" 🌸 PROJECT MOCHI — PLAYABLE TERRARIUM VERTICAL SLICE 🌸")
    print("=" * 65)
    print(f"[*] Checkpoint : {checkpoint_path}")
    print(f"[*] Checkpoint ID: {parsed.checkpoint_id if parsed.checkpoint is None else 'explicit'}")
    print(f"[*] Speech Adpt: {speech_adapter_path or 'none (checkpoint baseline)'}")
    print(f"[*] Motor Adpt : {motor_adapter_path or 'none (checkpoint baseline)'}")
    print(f"[*] Ancestor   : {parsed.ancestor}")
    print(f"[*] Seed       : {parsed.seed}")
    print(f"[*] Founders   : {parsed.creatures}")
    print(f"[*] Server     : {parsed.host}:{parsed.port} (physics: {parsed.tick_rate} Hz)")
    print("[*] Cognition  : 2.5 Hz (0.4 s interval)")
    print(f"[*] GUI Mode   : {'Headless (server only)' if parsed.headless else 'Godot 4 Client'}")
    garden_label = {
        "off": "off (legacy world: ordinary berries)",
        "g1": "g1_visible (depleted bushes look different; the creature can perceive ripeness)",
        "g2": "g2_hidden (depleted and ripe bushes look identical; the creature must remember)",
    }[parsed.garden]
    print(f"[*] Garden     : {garden_label}")
    if parsed.picnic_layout:
        print("[*] Layout     : Bramblebounce picnic clearing (Meadow, opt-in)")
    print("=" * 65)

    appearance = MochlingAppearance(pattern_seed=parsed.seed)

    print("[*] Initializing neural brain and terrarium physics (CPU FP32)...")
    t0 = time.time()
    try:
        if parsed.creatures == 1:
            session = TerrariumSession(
                checkpoint_path=checkpoint_path,
                ancestor_name=parsed.ancestor,
                seed=parsed.seed,
                device="cpu",
                appearance=appearance,
                log_session=parsed.log_session,
                habitat_profile=parsed.profile,
                day_length=parsed.day_length,
                garden_mode=parsed.garden,
                speech_adapter_path=speech_adapter_path,
                motor_adapter_path=motor_adapter_path,
            )
        else:
            from mochi.terrarium.population_session import PopulationSession

            if parsed.log_session:
                print(f"[i] Session telemetry will be written to {Path('logs/sessions')}/")
            session = PopulationSession(
                checkpoint_path=checkpoint_path,
                ancestor_name=parsed.ancestor,
                seed=parsed.seed,
                count=parsed.creatures,
                log_session=parsed.log_session,
                family_demo=parsed.family_demo,
                starter_food=parsed.starter_food,
                care_profile=parsed.care_profile,
                max_creatures=parsed.max_creatures,
                record_history=parsed.record_history,
                habitat_profile=parsed.profile,
                day_length=parsed.day_length,
                garden_mode=parsed.garden,
                speech_adapter_path=speech_adapter_path,
                motor_adapter_path=motor_adapter_path,
                picnic_layout=parsed.picnic_layout,
            )
    except FileNotFoundError as err:
        print(f"\n[!] CRITICAL STARTUP ERROR:\n    {err}\n")
        print("[!] Terminating cleanly.")
        return 1
    print(f"[*] Brain initialized in {time.time() - t0:.2f}s.")

    if parsed.load:
        print(f"[*] Restoring world state from {parsed.load}...")
        session.dispatch_command({"command": "load_world", "filepath": parsed.load})

    server = TerrariumServer(
        session=session,
        host=parsed.host,
        port=parsed.port,
        base_tick_rate=parsed.tick_rate,
    )
    server.start()
    print(f"[*] TCP server listening on {parsed.host}:{server.port}")

    godot_proc = None
    if not parsed.headless:
        godot_path = shutil.which(parsed.godot_bin)
        if not godot_path:
            print(f"[!] Warning: Godot binary '{parsed.godot_bin}' not found in PATH.")
            print("[!] Running in headless mode. Connect with Godot client manually.")
        else:
            terrarium_dir = repo_root / "terrarium"
            if not terrarium_dir.exists():
                print(f"[!] Warning: Terrarium project directory not found at {terrarium_dir}")
            else:
                print(f"[*] Launching Godot client: {godot_path} --path {terrarium_dir} ...")
                godot_env = os.environ.copy()
                godot_env["MOCHI_HOST"] = "127.0.0.1" if parsed.host == "0.0.0.0" else str(parsed.host)
                godot_env["MOCHI_PORT"] = str(server.port)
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

        if getattr(session, "history", None) is not None:
            stamp = Path("logs/history") / f"history-seed{parsed.seed}-epoch{session.timeline_epoch}.json"
            identity = getattr(session.primary_actor.cognition.brain,
                               "checkpoint_identity", None) or {}
            try:
                session.dump_history(stamp, meta={
                    "checkpoint_id": str(identity.get("checkpoint_id") or ""),
                    "checkpoint_sha256": str(identity.get("sha256") or ""),
                })
                print(f"[*] Spatial history written to {stamp}")
            except Exception as err:  # never let a diagnostic dump break shutdown
                print(f"[!] Could not write spatial history: {err}")

        print("[*] Stopping TCP server...")
        server.stop()
        print("[*] Terrarium vertical slice stopped cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
