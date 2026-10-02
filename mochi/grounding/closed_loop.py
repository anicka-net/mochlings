"""Closed-loop simulation evaluation harness for grounded controllers."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from mochi.brain.base import BrainInterface
from mochi.brain.heuristic import HeuristicBrain
from mochi.memory.bank import EngramMemoryBank
from mochi.runner.episode import EpisodeRunner
from mochi.sim.world import ToyWorld


class ClosedLoopEvaluator:
    """Multi-step closed-loop benchmark evaluating homeostasis, survival, and action validity."""

    def __init__(
        self,
        episodes: int = 5,
        max_steps_per_episode: int = 50,
        base_seed: int = 100,
    ) -> None:
        self.episodes = episodes
        self.max_steps = max_steps_per_episode
        self.base_seed = base_seed

    def evaluate_controller(
        self,
        brain: BrainInterface,
        controller_name: str = "controller",
        attach_memory_bank: bool = True,
    ) -> Dict[str, Any]:
        """Run multiple closed-loop episodes in ToyWorld and compile telemetry metrics."""
        total_steps_executed = 0
        total_reward = 0.0
        total_nutrition = 0.0
        energy_sum = 0.0
        hunger_sum = 0.0
        survived_episodes = 0
        action_counts: Dict[str, int] = {}
        status_counts: Dict[str, int] = {}
        total_memories_written = 0
        decision_times_ms: List[float] = []

        for ep in range(self.episodes):
            seed = self.base_seed + ep
            world = ToyWorld(seed=seed)

            # Ensure memory bank is fresh per episode
            if attach_memory_bank and hasattr(brain, "attach_memory_bank"):
                bank = EngramMemoryBank(capacity=100)
                brain.attach_memory_bank(bank)

            obs = world.reset(seed=seed)
            brain.reset(seed=seed)

            ep_steps = 0
            ep_alive = True

            for _ in range(self.max_steps):
                t0 = time.perf_counter()
                proposed = brain.decide(obs)
                t1 = time.perf_counter()
                decision_times_ms.append((t1 - t0) * 1000.0)

                obs, outcome, deltas = world.step(proposed)
                ep_steps += 1
                total_steps_executed += 1

                # Track metrics
                total_reward += outcome.reward
                total_nutrition += outcome.nutrition_gained
                energy_sum += obs.body_state.energy
                hunger_sum += obs.body_state.hunger

                v = outcome.executed_action.verb.value
                action_counts[v] = action_counts.get(v, 0) + 1

                st = outcome.status.value
                status_counts[st] = status_counts.get(st, 0) + 1

                if obs.body_state.energy <= 0.0:
                    ep_alive = False
                    break

            if ep_alive:
                survived_episodes += 1

            if hasattr(brain, "memory_bank") and brain.memory_bank is not None:
                total_memories_written += len(brain.memory_bank)

        # Compute summary aggregates
        total_actions = sum(status_counts.values()) or 1
        rejected_actions = total_actions - status_counts.get("success", 0)
        invalid_rate = round(rejected_actions / total_actions, 4)

        avg_latency = (
            sum(decision_times_ms) / len(decision_times_ms) if decision_times_ms else 0.0
        )

        return {
            "controller_name": controller_name,
            "episodes_run": self.episodes,
            "survival_rate": round(survived_episodes / self.episodes, 3),
            "avg_steps_survived": round(total_steps_executed / self.episodes, 2),
            "total_reward": round(total_reward, 3),
            "avg_reward_per_episode": round(total_reward / self.episodes, 3),
            "total_nutrition_gained": round(total_nutrition, 3),
            "avg_energy": round(energy_sum / max(1, total_steps_executed), 3),
            "avg_hunger": round(hunger_sum / max(1, total_steps_executed), 3),
            "invalid_action_rate": invalid_rate,
            "action_counts": action_counts,
            "status_counts": status_counts,
            "avg_memories_formed": round(total_memories_written / self.episodes, 2),
            "avg_cpu_decision_latency_ms": round(avg_latency, 2),
        }
