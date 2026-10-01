"""Tests verifying strict deterministic reproducibility under fixed seeds."""

from mochi.brain.transformer import MochiTransformerBrain
from mochi.logging.recorder import EpisodeRecorder
from mochi.runner.episode import EpisodeRunner
from mochi.sim.world import ToyWorld


def test_deterministic_world_and_brain_trajectory():
    """Identical seeds must produce identical step-by-step telemetry records."""
    seed = 12345
    steps = 15

    # Run 1
    world_1 = ToyWorld(seed=seed)
    brain_1 = MochiTransformerBrain(seed=seed)
    runner_1 = EpisodeRunner(world=world_1, brain=brain_1, recorder=EpisodeRecorder())
    rec_1 = runner_1.run(max_steps=steps, seed=seed)

    # Run 2
    world_2 = ToyWorld(seed=seed)
    brain_2 = MochiTransformerBrain(seed=seed)
    runner_2 = EpisodeRunner(world=world_2, brain=brain_2, recorder=EpisodeRecorder())
    rec_2 = runner_2.run(max_steps=steps, seed=seed)

    assert len(rec_1.records) == steps
    assert len(rec_2.records) == steps

    for t in range(steps):
        r1 = rec_1.records[t]
        r2 = rec_2.records[t]

        assert r1.tick == r2.tick
        assert r1.proposed_action == r2.proposed_action
        assert r1.executed_action == r2.executed_action
        assert r1.outcome == r2.outcome
        assert r1.body_state == r2.body_state
        assert r1.world_state["creature"]["position"] == r2.world_state["creature"]["position"]


def test_different_seeds_produce_divergent_trajectories():
    """Different seeds must yield distinct stochastic initializations and decisions."""
    world_a = ToyWorld(seed=111)
    brain_a = MochiTransformerBrain(seed=111)
    runner_a = EpisodeRunner(world=world_a, brain=brain_a)
    rec_a = runner_a.run(max_steps=10, seed=111)

    world_b = ToyWorld(seed=999)
    brain_b = MochiTransformerBrain(seed=999)
    runner_b = EpisodeRunner(world=world_b, brain=brain_b)
    rec_b = runner_b.run(max_steps=10, seed=999)

    # Summaries or body states should diverge
    summary_a = rec_a.get_summary()
    summary_b = rec_b.get_summary()
    assert (summary_a["average_energy"] != summary_b["average_energy"]) or (
        rec_a.records[-1].proposed_action != rec_b.records[-1].proposed_action
    )
