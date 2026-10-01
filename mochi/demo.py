"""Headless terminal inspection and episode demo for Project Mochi organisms."""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from mochi.brain.heuristic import HeuristicBrain
from mochi.brain.transformer import MochiTransformerBrain
from mochi.core.physiology import BodyState
from mochi.logging.recorder import EpisodeRecorder
from mochi.logging.schema import StepRecord
from mochi.runner.episode import EpisodeRunner
from mochi.sim.world import ToyWorld


def render_bar(value: float, length: int = 10) -> str:
    """Render a text progress gauge for a [0, 1] normalized value."""
    filled = int(round(value * length))
    filled = max(0, min(length, filled))
    return f"[{'#' * filled}{'.' * (length - filled)}] {value:.2f}"


def render_ascii_map(world: ToyWorld, grid_w: int = 30, grid_h: int = 12) -> str:
    """Render a compact 2D ASCII spatial map of the world."""
    grid = [["." for _ in range(grid_w)] for _ in range(grid_h)]

    # Draw entities
    for entity in world.entities.values():
        gx = int((entity.position.x / world.width) * (grid_w - 1))
        gy = int((entity.position.y / world.height) * (grid_h - 1))
        gx = max(0, min(grid_w - 1, gx))
        gy = max(0, min(grid_h - 1, gy))

        if entity.entity_type.value == "food":
            grid[gy][gx] = "F"
        elif entity.entity_type.value == "toy":
            grid[gy][gx] = "T"
        elif entity.entity_type.value == "obstacle":
            grid[gy][gx] = "O"

    # Draw creature
    cx = int((world.creature_pos.x / world.width) * (grid_w - 1))
    cy = int((world.creature_pos.y / world.height) * (grid_h - 1))
    cx = max(0, min(grid_w - 1, cx))
    cy = max(0, min(grid_h - 1, cy))
    grid[cy][cx] = "M"

    lines = ["+" + "-" * grid_w + "+"]
    for row in grid:
        lines.append("|" + "".join(row) + "|")
    lines.append("+" + "-" * grid_w + "+")
    return "\n".join(lines)


def run_demo(
    seed: int = 42,
    steps: int = 20,
    brain_type: str = "transformer",
    log_path: Optional[str] = None,
) -> EpisodeRecorder:
    """Run an interactive or headless demo episode and display step telemetry."""
    print("=" * 64)
    print("  PROJECT MOCHI: MVP-0 EMBODIED ARTIFICIAL ORGANISM SIMULATOR")
    print(f"  Seed: {seed} | Controller: {brain_type.upper()} | Steps: {steps}")
    print("=" * 64)

    world = ToyWorld(seed=seed)
    if brain_type == "heuristic":
        brain = HeuristicBrain(seed=seed)
    else:
        brain = MochiTransformerBrain(seed=seed)

    runner = EpisodeRunner(world=world, brain=brain, recorder=EpisodeRecorder())
    recorder = runner.run(max_steps=steps, seed=seed)

    for i, record in enumerate(recorder.records):
        body = record.body_state
        print(f"\n--- [TICK {record.tick:02d}] ---")
        print(f"Energy:   {render_bar(body['energy'])}  | Hunger:    {render_bar(body['hunger'])}")
        print(f"Fatigue:  {render_bar(body['fatigue'])}  | Curiosity: {render_bar(body['curiosity'])}")

        prop = record.proposed_action
        exec_act = record.executed_action
        outcome = record.outcome

        prop_target = f" -> {prop['target_id']}" if prop['target_id'] else ""
        exec_target = f" -> {exec_act['target_id']}" if exec_act['target_id'] else ""

        print(f"Brain Proposed:  {prop['verb'].upper()}{prop_target}")
        print(f"World Executed:  {exec_act['verb'].upper()}{exec_target} [{outcome['action_status']}]")
        print(f"Physiology Delta: dEnergy={outcome.get('delta_energy', 0.0):+.3f}, dHunger={outcome.get('delta_hunger', 0.0):+.3f}")
        if outcome.get("reward", 0.0) > 0:
            print(f"Reinforcement:   +{outcome['reward']:.2f}")

    print("\n" + "=" * 64)
    print("EPISODE SUMMARY METRICS:")
    summary = recorder.get_summary()
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\nFINAL SPATIAL TERRARIUM (M=Mochling, F=Food, T=Toy, O=Obstacle):")
    print(render_ascii_map(world))
    print("=" * 64)

    if log_path:
        recorder.save_jsonl(log_path)
        print(f"\nScientific telemetry saved to: {log_path}")

    return recorder


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project Mochi MVP-0 Headless Simulation")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic integer seed")
    parser.add_argument("--steps", type=int, default=20, help="Number of simulation steps")
    parser.add_argument("--brain", type=str, default="transformer", choices=["transformer", "heuristic"], help="Brain controller")
    parser.add_argument("--save-log", type=str, default=None, help="Path to save JSONL telemetry")
    args = parser.parse_args()

    run_demo(seed=args.seed, steps=args.steps, brain_type=args.brain, log_path=args.save_log)


if __name__ == "__main__":
    main()
