"""Tests for boundary state generation, rollout collection, and loop detection."""

from __future__ import annotations

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.grounding.closed_loop import ClosedLoopEvaluator
from mochi.grounding.dataset import GroundingSample
from mochi.grounding.rollout import BoundaryStateGenerator, RolloutCollector


def test_boundary_state_generator():
    """Verify that BoundaryStateGenerator produces valid zero-distance and collision boundary samples."""
    generator = BoundaryStateGenerator(seed=123)
    samples = generator.generate_boundary_samples(num_samples=40)
    assert len(samples) == 40

    zero_dist_count = 0
    close_dist_count = 0
    eat_count = 0

    for s in samples:
        assert isinstance(s, GroundingSample)
        assert len(s.observation.perceived_entities) > 0
        min_dist = min(e.distance for e in s.observation.perceived_entities)
        if min_dist < 0.05:
            zero_dist_count += 1
        if min_dist < 0.25:
            close_dist_count += 1
        if s.target_verb == ActionVerb.EAT:
            eat_count += 1

    # Should have a significant fraction of zero-distance and close-distance states
    assert zero_dist_count > 10
    assert close_dist_count > 20
    assert eat_count > 0


def test_rollout_collector_disagreement_and_aggregation():
    """Verify RolloutCollector collects states where policy differs or hits loops."""
    # Stub brain that only approaches entity
    class StubApproachBrain:
        def reset(self, seed=None):
            pass

        def decide(self, observation):
            target = observation.perceived_entities[0].id if observation.perceived_entities else None
            return Action(verb=ActionVerb.APPROACH, target_id=target)

        def attach_memory_bank(self, bank):
            pass

    collector = RolloutCollector(base_seed=42)
    stub = StubApproachBrain()
    samples, stats = collector.collect_rollout_states(stub, episodes=2, max_steps=20)

    assert isinstance(samples, list)
    assert "total_rollout_ticks" in stats
    assert "disagreement_count" in stats
    assert stats["total_rollout_ticks"] > 0
    # Because stub approaches indefinitely, once distance reaches zero it disagrees with teacher
    assert stats["zero_distance_states"] > 0
    assert len(samples) > 0


def test_closed_loop_repeated_action_loops():
    """Verify ClosedLoopEvaluator accurately detects repeated action loops."""
    class LoopingBrain:
        def reset(self, seed=None):
            pass

        def decide(self, observation):
            # Loops WAIT indefinitely
            return Action(verb=ActionVerb.WAIT, target_id=None)

        def attach_memory_bank(self, bank):
            pass

    evaluator = ClosedLoopEvaluator(episodes=1, max_steps_per_episode=15, base_seed=10)
    report = evaluator.evaluate_controller(LoopingBrain(), "LoopingBrain", attach_memory_bank=False)

    assert "repeated_action_loops" in report
    loops = report["repeated_action_loops"]
    assert loops["loop_count"] >= 1
    assert loops["max_loop_duration"] >= 10
    assert loops["loop_fraction"] > 0.5
