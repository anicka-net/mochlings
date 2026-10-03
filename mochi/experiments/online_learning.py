"""Canonical deterministic experiment demonstrating online episodic learning from cold start."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.core.entities import ColorType, ShapeType, create_food, create_obstacle
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.grounding.teacher import InformationLimitedTeacherBrain
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.experience import process_experience
from mochi.perception.observation import Observation
from mochi.sim.world import ToyWorld


class CanonicalOnlineLearningExperiment:
    """Demonstrates that a Mochling can perceive, act, experience consequences, form engrams,

    retrieve them, and alter future behavior entirely through grounded interaction.
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def run_cold_start_experiment(self) -> Dict[str, Any]:
        """Execute the two-phase canonical experiment:

        Phase 1: Cold start exploration, obstacle rejection, food ingestion, memory formation.
        Phase 2: Re-encounter testing demonstrating altered future behavior based on retrieved memories.
        """
        world = ToyWorld(seed=self.seed)
        world.entities.clear()
        world.creature_pos = Vec2D(10.0, 10.0)
        world.creature_heading = 0.0

        # Object 1 (Closer): Inedible Yellow Square Obstacle at dist 1.5
        world.entities["yellow_square_rock"] = create_obstacle(
            entity_id="yellow_square_rock",
            position=Vec2D(11.5, 10.0),
            color=ColorType.YELLOW,
            shape=ShapeType.SQUARE,
            name="yellow_square_rock",
        )

        # Object 2 (Farther): Nutritious Red Circle Food at dist 3.5
        world.entities["red_circle_berry"] = create_food(
            entity_id="red_circle_berry",
            position=Vec2D(13.5, 10.0),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.45,
            name="red_circle_berry",
        )

        # Creature starts hungry (hunger 0.70)
        world.body_state = BodyState(energy=0.5, hunger=0.70, fatigue=0.1, curiosity=0.4)

        bank = EngramMemoryBank(capacity=20)
        brain = InformationLimitedTeacherBrain(memory_bank=bank, seed=self.seed)

        event_log: List[Dict[str, Any]] = []
        phase_1_steps = 8

        # --- Phase 1: Cold-Start Exploration ---
        obs = world.get_observation()
        for step in range(phase_1_steps):
            prev_obs = obs
            body_before = obs.body_state.to_dict()

            action = brain.decide(obs)
            mem_state = brain.get_last_memory_state() or {}
            retrieved = mem_state.get("engrams_retrieved", [])

            obs, outcome, deltas = world.step(action)

            # Canonical process_experience call
            engram, salience, wrote_memory, reasons = process_experience(
                observation_before=prev_obs,
                proposed_action=action,
                executed_action=outcome.executed_action,
                outcome=outcome,
                deltas=deltas,
                body_state_after=obs.body_state,
                memory_bank=bank,
                tick=world.tick - 1,
            )

            event = {
                "tick": world.tick,
                "phase": 1,
                "creature_pos": [round(world.creature_pos.x, 2), round(world.creature_pos.y, 2)],
                "hunger_before": round(body_before["hunger"], 3),
                "proposed_action": {"verb": action.verb.value, "target_id": action.target_id},
                "executed_action": {"verb": outcome.executed_action.verb.value, "target_id": outcome.executed_action.target_id},
                "status": outcome.status.value,
                "memories_retrieved": [m["id"] for m in retrieved],
                "memory_written": engram.id if engram else None,
                "salience": salience,
                "hunger_after": round(obs.body_state.hunger, 3),
            }
            event_log.append(event)

        # --- Phase 2: Re-Encounter Verification ---
        # Respawn both items at opposite locations and induce hunger again
        world.entities["yellow_square_rock_2"] = create_obstacle(
            entity_id="yellow_square_rock_2",
            position=Vec2D(11.5, 10.0),
            color=ColorType.YELLOW,
            shape=ShapeType.SQUARE,
            name="yellow_square_rock_2",
        )
        world.entities["red_circle_berry_2"] = create_food(
            entity_id="red_circle_berry_2",
            position=Vec2D(8.5, 10.0),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.45,
            name="red_circle_berry_2",
        )
        world.creature_pos = Vec2D(10.0, 10.0)
        world.body_state = BodyState(energy=0.5, hunger=0.75, fatigue=0.1, curiosity=0.2)
        world.inspected_entity_ids.clear()
        brain.teacher.inspected_entity_ids.clear()

        obs = world.get_observation()
        # In step 1 of Phase 2, creature is in between yellow square and red berry.
        # With memories in bank, it should retrieve the yellow square memory (harmful/inedible)
        # and the red berry memory (useful/edible), leading to immediate preferential approach to red berry!
        for step in range(5):
            prev_obs = obs
            body_before = obs.body_state.to_dict()

            action = brain.decide(obs)
            mem_state = brain.get_last_memory_state() or {}
            retrieved = mem_state.get("engrams_retrieved", [])

            obs, outcome, deltas = world.step(action)

            engram, salience, wrote_memory, reasons = process_experience(
                observation_before=prev_obs,
                proposed_action=action,
                executed_action=outcome.executed_action,
                outcome=outcome,
                deltas=deltas,
                body_state_after=obs.body_state,
                memory_bank=bank,
                tick=world.tick - 1,
            )

            event = {
                "tick": world.tick,
                "phase": 2,
                "creature_pos": [round(world.creature_pos.x, 2), round(world.creature_pos.y, 2)],
                "hunger_before": round(body_before["hunger"], 3),
                "proposed_action": {"verb": action.verb.value, "target_id": action.target_id},
                "executed_action": {"verb": outcome.executed_action.verb.value, "target_id": outcome.executed_action.target_id},
                "status": outcome.status.value,
                "memories_retrieved": [m["id"] for m in retrieved],
                "memory_written": engram.id if engram else None,
                "salience": salience,
                "hunger_after": round(obs.body_state.hunger, 3),
            }
            event_log.append(event)

        return {
            "seed": self.seed,
            "bank_size_final": len(bank),
            "events": event_log,
        }


def format_human_readable_trace(events: List[Dict[str, Any]]) -> str:
    """Render event log into an intuitive step-by-step scientific trace."""
    lines = ["# Canonical Telemetry Trace: Online Episodic Learning from Experience\n"]
    for ev in events:
        lines.append(f"### Tick {ev['tick']:02d} (Phase {ev['phase']})")
        lines.append(f"- **Internal State:** Hunger = {ev['hunger_before']:.3f} | Position = {ev['creature_pos']}")
        if ev['memories_retrieved']:
            lines.append(f"- **Retrieved Memories:** {', '.join(ev['memories_retrieved'])}")
        else:
            lines.append("- **Retrieved Memories:** None (stimulus novel/unrecalled)")
        lines.append(f"- **Proposed Action:** `{ev['proposed_action']['verb'].upper()}` on `{ev['proposed_action']['target_id']}`")
        lines.append(f"- **Outcome:** Status = `{ev['status']}` | Executed = `{ev['executed_action']['verb'].upper()}`")
        if ev['memory_written']:
            lines.append(f"- **🧠 Engram Formed:** `{ev['memory_written']}` written to memory bank (salience={ev['salience']:.2f})")
        lines.append(f"- **Homeostatic Delta:** Hunger after = {ev['hunger_after']:.3f}\n")
    return "\n".join(lines)
