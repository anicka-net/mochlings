"""Experiment harness for running reproducible evaluation batches."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from mochi.brain.base import BrainInterface
from mochi.logging.recorder import EpisodeRecorder
from mochi.runner.episode import EpisodeRunner
from mochi.sim.world import ToyWorld


class ExperimentRunner:
    """Manages multi-seed experiment runs and collects comparative statistics."""

    def __init__(
        self,
        world_factory: Callable[[Optional[int]], ToyWorld],
        brain_factory: Callable[[Optional[int]], BrainInterface],
    ) -> None:
        self.world_factory = world_factory
        self.brain_factory = brain_factory

    def run_trials(
        self,
        seeds: List[int],
        steps_per_episode: int = 50,
    ) -> List[Dict[str, Any]]:
        """Run batch of deterministic episodes across multiple seeds."""
        results: List[Dict[str, Any]] = []

        for seed in seeds:
            world = self.world_factory(seed)
            brain = self.brain_factory(seed)
            runner = EpisodeRunner(world=world, brain=brain, recorder=EpisodeRecorder())
            recorder = runner.run(max_steps=steps_per_episode, seed=seed)
            summary = recorder.get_summary()
            summary["seed"] = seed
            results.append(summary)

        return results
