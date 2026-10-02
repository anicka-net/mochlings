"""Episode runner coordinating world simulation, brain controller, and telemetry."""

from __future__ import annotations

from typing import Optional

from mochi.brain.base import BrainInterface
from mochi.logging.recorder import EpisodeRecorder
from mochi.logging.schema import StepRecord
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
                from mochi.memory.engram import (
                    Engram,
                    EngramContent,
                    EngramMetadata,
                    build_perceptual_features,
                    build_retrieval_key,
                )
                from mochi.memory.salience import SalienceCalculator, SalienceSignal

                calc = getattr(self.brain, "salience_calculator", None) or SalienceCalculator()
                signal = SalienceSignal(
                    body_state_before=body_snapshot,
                    body_state_after=new_obs.body_state.to_dict(),
                    outcome={
                        "status": outcome.status.value,
                        "reward": outcome.reward,
                        "nutrition_gained": outcome.nutrition_gained,
                    },
                )
                salience, should_write, reasons = calc.calculate(signal)
                if should_write:
                    # Memory of an action must be bound to the entity that action
                    # actually targeted, not whichever entity happened to be first
                    # in simulator iteration order.
                    target_entity = None
                    target_id = outcome.executed_action.target_id
                    if target_id is not None:
                        target_entity = next(
                            (e for e in obs.perceived_entities if e.id == target_id),
                            None,
                        )

                    key = build_retrieval_key(obs, target_entity=target_entity)
                    content = EngramContent(
                        perceptual_features=build_perceptual_features(target_entity),
                        body_state_before=body_snapshot,
                        action_verb=outcome.executed_action.verb.value,
                        outcome_delta={
                            "delta_energy": deltas.get("delta_energy", 0.0),
                            "delta_hunger": deltas.get("delta_hunger", 0.0),
                            "reward": outcome.reward,
                        },
                        target_id=target_id,
                    )
                    metadata = EngramMetadata(
                        timestamp=self.world.tick - 1,
                        salience=salience,
                        strength=1.0,
                        salience_reasons=reasons,
                    )
                    engram = Engram.create(
                        key=key,
                        content=content,
                        metadata=metadata,
                        engram_id=self.brain.memory_bank.allocate_id(),
                    )
                    self.brain.memory_bank.insert(engram)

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

            obs = new_obs

        return self.recorder
