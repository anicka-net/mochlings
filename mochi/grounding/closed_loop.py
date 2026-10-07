"""Closed-loop simulation evaluation harness for grounded controllers."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from mochi.actions.schema import ActionVerb
from mochi.actions.validator import DEFAULT_CONTACT_THRESHOLD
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
from mochi.perception.observation import Observation
from mochi.runner.episode import EpisodeRunner
from mochi.sim.world import ToyWorld


def memory_effect_is_directional(
    p_real: Dict[str, Any],
    p_abl: Dict[str, Any],
    retrieved_details: List[Dict[str, Any]],
) -> bool:
    """Test whether the real-memory probability profile differs from the
    ablated profile in the direction implied by the memories' outcomes.

    Every criterion compares the real-memory replay against the memory-
    ablated replay of the identical observation. An effect with no ablated
    counterpart does not count; identical distributions (the memory-blind
    null) never count.
    """
    real_v = p_real.get("post_mask_verb_probabilities", p_real.get("verb_probabilities", {}))
    abl_v = p_abl.get("post_mask_verb_probabilities", p_abl.get("verb_probabilities", {}))

    for rd in retrieved_details:
        out = rd.get("outcome", {})
        st = out.get("status", "")
        rew = out.get("reward", 0.0)
        nut = out.get("nutrition_gained", 0.0)

        if nut > 0.0 or rew > 0.5:
            # Positive food memory: P(EAT) or P(APPROACH) higher than ablated
            if (real_v.get("eat", 0.0) > abl_v.get("eat", 0.0) + 0.02 or
                real_v.get("approach", 0.0) > abl_v.get("approach", 0.0) + 0.02):
                return True
        elif "rejected" in st or rew < 0.0:
            # Rejection memory: P(EAT) lower than ablated or target changed
            if (real_v.get("eat", 0.0) < abl_v.get("eat", 0.0) - 0.02 or
                p_real.get("selected_target_id") != p_abl.get("selected_target_id")):
                return True
        else:
            if p_real.get("selected_verb") != p_abl.get("selected_verb"):
                return True
    return False


class ClosedLoopEvaluator:
    """Multi-step closed-loop benchmark evaluating homeostasis, survival, and action validity."""

    def __init__(
        self,
        episodes: int = 5,
        max_steps_per_episode: int = 50,
        base_seed: int = 100,
        world_dynamics: str = "legacy",
    ) -> None:
        self.episodes = episodes
        self.max_steps = max_steps_per_episode
        self.base_seed = base_seed
        self.world_dynamics = world_dynamics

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
        homeostatic_success_episodes = 0
        exploratory_competence_episodes = 0
        memory_formation_episodes = 0
        memory_reuse_episodes = 0
        causal_memory_use_episodes = 0
        neural_memory_use_episodes = 0
        gating_memory_use_episodes = 0
        self_generated_retrievals_total = 0
        causal_memory_uses_total = 0
        neural_memory_uses_total = 0
        gating_memory_uses_total = 0

        for ep in range(self.episodes):
            seed = self.base_seed + ep
            world = ToyWorld(seed=seed, dynamics=self.world_dynamics)

            # Ensure memory bank is fresh per episode
            if attach_memory_bank and hasattr(brain, "attach_memory_bank"):
                bank = EngramMemoryBank(capacity=100)
                brain.attach_memory_bank(bank)

            obs = world.reset(seed=seed)
            if hasattr(brain, "reset"):
                brain.reset(seed=seed)

            from mochi.perception.working_state import WorkingInteractionState, update_working_state

            working_state = WorkingInteractionState()
            obs = Observation(
                body_state=obs.body_state,
                perceived_entities=obs.perceived_entities,
                attended_target_id=obs.attended_target_id,
                tick=obs.tick,
                working_state=working_state,
            )

            ep_steps = 0
            ep_alive = True
            ep_had_homeostatic_success = False
            ep_had_exploration = False
            ep_had_memory_formation = False
            ep_had_memory_reuse = False
            ep_had_causal_memory_use = False
            ep_had_neural_memory_use = False
            ep_had_gating_memory_use = False

            # Loop tracking state
            prev_action_key = None
            prev_pos = None
            consecutive_loop_ticks = 0
            in_loop = False

            # Learning event tracking state
            # written_engram_ids holds engram ids (for self-generated retrieval checks);
            # memorized_target_ids holds the entity ids those engrams are about
            # (for exploratory-competence checks). The two must not be conflated.
            written_engram_ids = set()
            memorized_target_ids = set()

            for _ in range(self.max_steps):
                prev_obs = obs
                body_snapshot = obs.body_state.to_dict()

                # Check if near zero distance to any entity
                nearest_dist = min([e.distance for e in obs.perceived_entities], default=999.0)
                is_near_zero = nearest_dist <= DEFAULT_CONTACT_THRESHOLD

                t0 = time.perf_counter()
                proposed = brain.decide(obs)
                t1 = time.perf_counter()
                decision_times_ms.append((t1 - t0) * 1000.0)

                v = proposed.verb.value
                if is_near_zero:
                    zero_distance_actions[v] = zero_distance_actions.get(v, 0) + 1

                # Track exploratory competence (action on initially un-memorized object)
                if proposed.verb in (ActionVerb.EAT, ActionVerb.LOOK) and proposed.target_id is not None:
                    if proposed.target_id not in memorized_target_ids:
                        ep_had_exploration = True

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

                        # Check if a previously written engram was retrieved
                        has_self_gen = any(m.get("id") in written_engram_ids for m in retrieved)
                        if has_self_gen:
                            self_generated_retrievals_total += 1
                            ep_had_memory_reuse = True

                            # Causal ablation on identical observations. Only a
                            # deterministic probability replay qualifies: a
                            # stochastic re-decision consumes selector RNG and
                            # counts independent draws as memory effects.
                            if hasattr(brain, "get_action_probabilities"):
                                ret_details = [m for m in retrieved if m.get("id") in written_engram_ids]
                                p_real = brain.get_action_probabilities(prev_obs, force_disable_memory=False)
                                p_abl = brain.get_action_probabilities(prev_obs, force_disable_memory=True)
                                if memory_effect_is_directional(p_real, p_abl, ret_details):
                                    ep_had_causal_memory_use = True
                                    causal_memory_uses_total += 1

                                # Attribution: separate the neural memory-prefix
                                # effect from the authored external gating effect.
                                try:
                                    p_neural = brain.get_action_probabilities(prev_obs, memory_mode="neural_only")
                                    p_gating = brain.get_action_probabilities(prev_obs, memory_mode="gating_only")
                                except (TypeError, ValueError):
                                    p_neural = p_gating = None
                                if p_neural is not None and p_gating is not None:
                                    if memory_effect_is_directional(p_neural, p_abl, ret_details):
                                        ep_had_neural_memory_use = True
                                        neural_memory_uses_total += 1
                                    if memory_effect_is_directional(p_gating, p_abl, ret_details):
                                        ep_had_gating_memory_use = True
                                        gating_memory_uses_total += 1

                obs, outcome, deltas = world.step(proposed)
                ep_steps += 1
                total_steps_executed += 1

                # Update working interaction state
                target_id = proposed.target_id or outcome.executed_action.target_id
                target_entity = next((e for e in prev_obs.perceived_entities if e.id == target_id), None)
                is_contact = any(e.distance <= DEFAULT_CONTACT_THRESHOLD for e in obs.perceived_entities)
                working_state = update_working_state(
                    current=working_state,
                    proposed_action=proposed,
                    executed_action=outcome.executed_action,
                    outcome_status=outcome.status,
                    target_entity=target_entity,
                    is_at_contact=is_contact,
                )
                obs = Observation(
                    body_state=obs.body_state,
                    perceived_entities=obs.perceived_entities,
                    attended_target_id=obs.attended_target_id,
                    tick=obs.tick,
                    working_state=working_state,
                )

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
                        written_engram_ids.add(engram.id)
                        if engram.content.target_id is not None:
                            memorized_target_ids.add(engram.content.target_id)
                        ep_had_memory_formation = True

                # Track metrics
                total_reward += outcome.reward
                total_nutrition += outcome.nutrition_gained
                energy_sum += obs.body_state.energy
                hunger_sum += obs.body_state.hunger

                if outcome.nutrition_gained > 0.0 or deltas.get("delta_hunger", 0.0) < -0.1:
                    ep_had_homeostatic_success = True

                exec_v = outcome.executed_action.verb.value
                action_counts[exec_v] = action_counts.get(exec_v, 0) + 1

                st = outcome.status.value
                status_counts[st] = status_counts.get(st, 0) + 1

                if obs.body_state.energy <= 0.0:
                    ep_alive = False
                    break

            if ep_alive:
                survived_episodes += 1
            if ep_had_homeostatic_success:
                homeostatic_success_episodes += 1
            if ep_had_exploration:
                exploratory_competence_episodes += 1
            if ep_had_memory_formation:
                memory_formation_episodes += 1
            if ep_had_memory_reuse:
                memory_reuse_episodes += 1
            if ep_had_causal_memory_use:
                causal_memory_use_episodes += 1
            if ep_had_neural_memory_use:
                neural_memory_use_episodes += 1
            if ep_had_gating_memory_use:
                gating_memory_use_episodes += 1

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
            "homeostatic_success_rate": round(homeostatic_success_episodes / self.episodes, 3),
            "exploratory_competence_rate": round(exploratory_competence_episodes / self.episodes, 3),
            "memory_formation_rate": round(memory_formation_episodes / self.episodes, 3),
            "memory_reuse_rate": round(memory_reuse_episodes / self.episodes, 3),
            "causal_memory_use_rate": round(causal_memory_use_episodes / self.episodes, 3),
            "causal_memory_use_neural_rate": round(neural_memory_use_episodes / self.episodes, 3),
            "causal_memory_use_gating_rate": round(gating_memory_use_episodes / self.episodes, 3),
            "self_generated_memory_retrieval_count": self_generated_retrievals_total,
            "causal_memory_use_count": causal_memory_uses_total,
            "causal_memory_use_neural_count": neural_memory_uses_total,
            "causal_memory_use_gating_count": gating_memory_uses_total,
            "productive_consequence_rate": round(homeostatic_success_episodes / self.episodes, 3),
            "learning_events_count": self_generated_retrievals_total,
            "total_memories_written": total_memories_written,
            "avg_memories_formed": round(total_memories_written / self.episodes, 2),
            "total_memories_retrieved": total_memories_retrieved,
            "avg_memories_retrieved": round(total_memories_retrieved / self.episodes, 2),
            "avg_cpu_decision_latency_ms": round(avg_latency, 2),
        }
