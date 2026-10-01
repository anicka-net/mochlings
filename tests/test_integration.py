"""End-to-end integration tests for simulated episodes, telemetry persistence, and batch runner."""

import json
from pathlib import Path

from mochi.brain.heuristic import HeuristicBrain
from mochi.brain.transformer import MochiTransformerBrain
from mochi.logging.recorder import EpisodeRecorder
from mochi.runner.episode import EpisodeRunner
from mochi.runner.experiment import ExperimentRunner
from mochi.sim.world import ToyWorld


def test_full_episode_records_all_seven_dimensions(tmp_path: Path):
    """Episode runner must capture all 7 required scientific dimensions on every tick."""
    seed = 42
    world = ToyWorld(seed=seed)
    brain = MochiTransformerBrain(seed=seed)
    recorder = EpisodeRecorder()

    runner = EpisodeRunner(world=world, brain=brain, recorder=recorder)
    rec = runner.run(max_steps=10, seed=seed)

    assert len(rec.records) == 10

    for record in rec.records:
        # Dimension 1: Ground truth world state
        assert "creature" in record.world_state
        assert "entities" in record.world_state
        assert "bounds" in record.world_state

        # Dimension 2: Sensory observation
        assert "perceived_entities" in record.sensory_observation
        assert "body_state" in record.sensory_observation

        # Dimension 3: Body state
        assert "energy" in record.body_state
        assert "hunger" in record.body_state
        assert "fatigue" in record.body_state
        assert "curiosity" in record.body_state

        # Dimension 4: Model input representation
        assert "num_slots_active" in record.model_input
        assert "body_vector" in record.model_input

        # Dimension 5: Proposed action
        assert "verb" in record.proposed_action

        # Dimension 6: Executed action
        assert "verb" in record.executed_action

        # Dimension 7: Environmental outcome & physiological delta
        assert "action_status" in record.outcome
        assert "delta_energy" in record.outcome
        assert "delta_hunger" in record.outcome


def test_telemetry_jsonl_persistence_roundtrip(tmp_path: Path):
    """Episode telemetry must successfully serialize to JSONL and deserialize losslessly."""
    seed = 101
    world = ToyWorld(seed=seed)
    brain = HeuristicBrain(seed=seed)
    runner = EpisodeRunner(world=world, brain=brain)
    rec = runner.run(max_steps=8, seed=seed)

    log_file = tmp_path / "episode_audit.jsonl"
    rec.save_jsonl(log_file)

    assert log_file.exists()
    assert log_file.stat().st_size > 0

    # Read lines back and verify count
    with open(log_file, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    assert len(lines) == 8

    # Reload using EpisodeRecorder.load_jsonl
    loaded_rec = EpisodeRecorder.load_jsonl(log_file)
    assert len(loaded_rec.records) == 8

    for orig, loaded in zip(rec.records, loaded_rec.records):
        assert orig.tick == loaded.tick
        assert orig.proposed_action == loaded.proposed_action
        assert orig.executed_action == loaded.executed_action
        assert orig.body_state == loaded.body_state


def test_experiment_runner_batch_execution():
    """ExperimentRunner executes multiple seeds and gathers comparative summaries."""
    exp_runner = ExperimentRunner(
        world_factory=lambda s: ToyWorld(seed=s),
        brain_factory=lambda s: HeuristicBrain(seed=s),
    )

    seeds = [1, 2, 3]
    results = exp_runner.run_trials(seeds=seeds, steps_per_episode=12)

    assert len(results) == 3
    for i, res in enumerate(results):
        assert res["seed"] == seeds[i]
        assert res["total_steps"] == 12
        assert "average_energy" in res
        assert "action_counts" in res
