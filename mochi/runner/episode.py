"""Episode runner coordinating world simulation, brain controller, and telemetry."""

from __future__ import annotations

from typing import Optional

from mochi.actions.validator import DEFAULT_CONTACT_THRESHOLD, within_contact
from mochi.brain.base import BrainInterface
from mochi.logging.recorder import EpisodeRecorder
from mochi.logging.schema import StepRecord
from mochi.perception.observation import Observation
from mochi.sim.world import ToyWorld


class EpisodeRunner:
    """Executes deterministic closed-loop episodes between environment and brain."""

    def __init__(
        self,
        world: ToyWorld,
        brain: BrainInterface,
        recorder: Optional[EpisodeRecorder] = None,
    ) -> None:
        self.world = world
        self.brain = brain
        self.recorder = recorder if recorder is not None else EpisodeRecorder()

    def run(self, max_steps: int = 50, seed: Optional[int] = None) -> EpisodeRecorder:
        """Run an episode for a fixed number of cognitive steps."""
        obs = self.world.reset(seed=seed)
        self.brain.reset(seed=seed)
        self.recorder.clear()

        from mochi.perception.working_state import WorkingInteractionState, update_working_state

        working_state = WorkingInteractionState()
        obs = Observation(
            body_state=obs.body_state,
            perceived_entities=obs.perceived_entities,
            attended_target_id=obs.attended_target_id,
            tick=obs.tick,
            working_state=working_state,
        )

        for _ in range(max_steps):
            # Capture pre-transition states
            world_snapshot = self.world.to_dict()
            obs_snapshot = obs.to_dict()
            body_snapshot = obs.body_state.to_dict()
            model_input_summary = self.brain.get_model_input_summary(obs)

            # Controller decision
            proposed_action = self.brain.decide(obs)

            # Simulation transition
            new_obs, outcome, deltas = self.world.step(proposed_action)

            # Assemble complete 7-dimension audit record (plus episodic memory state)
            combined_outcome = {
                "action_status": outcome.status.value,
                "reward": outcome.reward,
                "nutrition_gained": outcome.nutrition_gained,
                "message": outcome.message,
                **deltas,
            }

            memory_state = None
            if hasattr(self.brain, "get_last_memory_state"):
                last_mem = self.brain.get_last_memory_state()
                memory_state = dict(last_mem) if last_mem is not None else {}

            # Handle episodic memory formation if brain has an attached memory bank
            if hasattr(self.brain, "memory_bank") and self.brain.memory_bank is not None:
                from mochi.memory.experience import process_experience

                engram, salience, should_write, reasons = process_experience(
                    observation_before=obs,
                    proposed_action=proposed_action,
                    executed_action=outcome.executed_action,
                    outcome=outcome,
                    deltas=deltas,
                    body_state_after=new_obs.body_state,
                    memory_bank=self.brain.memory_bank,
                    salience_calculator=getattr(self.brain, "salience_calculator", None),
                    tick=self.world.tick - 1,
                )

                if memory_state is None:
                    memory_state = {}
                memory_state["engram_written"] = should_write
                memory_state["salience_reasons"] = reasons
                memory_state["memory_bank_size"] = len(self.brain.memory_bank)

            record = StepRecord(
                tick=self.world.tick - 1,
                world_state=world_snapshot,
                sensory_observation=obs_snapshot,
                body_state=body_snapshot,
                model_input=model_input_summary,
                proposed_action=proposed_action.to_dict(),
                executed_action=outcome.executed_action.to_dict(),
                outcome=combined_outcome,
                memory_state=memory_state,
            )
            self.recorder.record_step(record)

            # Evolve working interaction state
            target_id = proposed_action.target_id or outcome.executed_action.target_id
            target_entity = next((e for e in obs.perceived_entities if e.id == target_id), None)
            is_contact = any(within_contact(e.distance, DEFAULT_CONTACT_THRESHOLD) for e in new_obs.perceived_entities)
            working_state = update_working_state(
                current=working_state,
                proposed_action=proposed_action,
                executed_action=outcome.executed_action,
                outcome_status=outcome.status,
                target_entity=target_entity,
                is_at_contact=is_contact,
            )

            obs = Observation(
                body_state=new_obs.body_state,
                perceived_entities=new_obs.perceived_entities,
                attended_target_id=new_obs.attended_target_id,
                tick=new_obs.tick,
                working_state=working_state,
            )

        return self.recorder
