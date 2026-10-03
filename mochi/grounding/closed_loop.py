"""Closed-loop simulation evaluation harness for grounded controllers."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from mochi.brain.base import BrainInterface
from mochi.brain.heuristic import HeuristicBrain
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import (
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
    build_retrieval_key,
)
from mochi.memory.salience import SalienceCalculator, SalienceSignal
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
        zero_distance_actions: Dict[str, int] = {}
        total_memories_written = 0
        total_memories_retrieved = 0
        decision_times_ms: List[float] = []

        total_loops = 0
        max_loop_duration = 0
        total_loop_ticks = 0
        productive_episodes = 0
        learning_events_count = 0

        for ep in range(self.episodes):
            seed = self.base_seed + ep
            world = ToyWorld(seed=seed)

            # Ensure memory bank is fresh per episode
            if attach_memory_bank and hasattr(brain, "attach_memory_bank"):
                bank = EngramMemoryBank(capacity=100)
                brain.attach_memory_bank(bank)

            obs = world.reset(seed=seed)
            if hasattr(brain, "reset"):
                brain.reset(seed=seed)

            ep_steps = 0
            ep_alive = True
            ep_had_productive_consequence = False

            # Loop tracking state
            prev_action_key = None
            prev_pos = None
            consecutive_loop_ticks = 0
            in_loop = False

            # Learning event tracking state
            entities_with_written_memories = set()

            for _ in range(self.max_steps):
                prev_obs = obs
                body_snapshot = obs.body_state.to_dict()

                # Check if near zero distance to any entity
                nearest_dist = min([e.distance for e in obs.perceived_entities], default=999.0)
                is_near_zero = nearest_dist <= 0.25

                t0 = time.perf_counter()
                proposed = brain.decide(obs)
                t1 = time.perf_counter()
                decision_times_ms.append((t1 - t0) * 1000.0)

                v = proposed.verb.value
                if is_near_zero:
                    zero_distance_actions[v] = zero_distance_actions.get(v, 0) + 1

                # Track loop behavior (same action proposed, negligible movement)
                curr_pos = (world.creature_pos.x, world.creature_pos.y)
                curr_action_key = (proposed.verb.value, proposed.target_id)
                pos_disp = (
                    abs(curr_pos[0] - prev_pos[0]) + abs(curr_pos[1] - prev_pos[1])
                    if prev_pos is not None
                    else 999.0
                )

                if curr_action_key == prev_action_key and pos_disp < 0.02:
                    consecutive_loop_ticks += 1
                    if consecutive_loop_ticks == 3:
                        total_loops += 1
                        in_loop = True
                    if in_loop:
                        total_loop_ticks += 1
                    max_loop_duration = max(max_loop_duration, consecutive_loop_ticks)
                else:
                    consecutive_loop_ticks = 0
                    in_loop = False

                prev_action_key = curr_action_key
                prev_pos = curr_pos

                # Track memory retrievals and learning-from-experience events
                retrieved_ids = []
                if hasattr(brain, "get_last_memory_state"):
                    mem_state = brain.get_last_memory_state()
                    if mem_state and "engrams_retrieved" in mem_state:
                        retrieved = mem_state["engrams_retrieved"]
                        total_memories_retrieved += len(retrieved)
                        retrieved_ids = [m["id"] for m in retrieved]

                        # Check if a previously written engram was retrieved and influenced action
                        for m in retrieved:
                            if m.get("id") in entities_with_written_memories:
                                learning_events_count += 1

                obs, outcome, deltas = world.step(proposed)
                ep_steps += 1
                total_steps_executed += 1

                # Production episodic memory formation
                if attach_memory_bank and hasattr(brain, "memory_bank") and brain.memory_bank is not None:
                    from mochi.memory.experience import process_experience

                    engram, salience, should_write, reasons = process_experience(
                        observation_before=prev_obs,
                        proposed_action=proposed,
                        executed_action=outcome.executed_action,
                        outcome=outcome,
                        deltas=deltas,
                        body_state_after=obs.body_state,
                        memory_bank=brain.memory_bank,
                        salience_calculator=getattr(brain, "salience_calculator", None),
                        tick=world.tick - 1,
                    )
                    if should_write and engram is not None:
                        total_memories_written += 1
                        entities_with_written_memories.add(engram.id)

                # Track metrics
                total_reward += outcome.reward
                total_nutrition += outcome.nutrition_gained
                energy_sum += obs.body_state.energy
                hunger_sum += obs.body_state.hunger

                if outcome.nutrition_gained > 0.0 or deltas.get("delta_hunger", 0.0) < -0.1:
                    ep_had_productive_consequence = True

                exec_v = outcome.executed_action.verb.value
                action_counts[exec_v] = action_counts.get(exec_v, 0) + 1

                st = outcome.status.value
                status_counts[st] = status_counts.get(st, 0) + 1

                if obs.body_state.energy <= 0.0:
                    ep_alive = False
                    break

            if ep_alive:
                survived_episodes += 1
            if ep_had_productive_consequence:
                productive_episodes += 1

        # Compute summary aggregates
        total_actions = sum(status_counts.values()) or 1
        rejected_actions = total_actions - status_counts.get("success", 0)
        invalid_rate = round(rejected_actions / total_actions, 4)

        avg_latency = (
            sum(decision_times_ms) / len(decision_times_ms) if decision_times_ms else 0.0
        )
        loop_fraction = round(total_loop_ticks / max(1, total_steps_executed), 4)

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
            "zero_distance_action_counts": zero_distance_actions,
            "repeated_action_loops": {
                "loop_count": total_loops,
                "max_loop_duration": max_loop_duration,
                "loop_fraction": loop_fraction,
            },
            "productive_consequence_rate": round(productive_episodes / self.episodes, 3),
            "learning_events_count": learning_events_count,
            "total_memories_written": total_memories_written,
            "avg_memories_formed": round(total_memories_written / self.episodes, 2),
            "total_memories_retrieved": total_memories_retrieved,
            "avg_memories_retrieved": round(total_memories_retrieved / self.episodes, 2),
            "avg_cpu_decision_latency_ms": round(avg_latency, 2),
        }
