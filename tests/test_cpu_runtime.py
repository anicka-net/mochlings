"""Tests verifying the CPU-only gameplay and runtime hard invariant."""

from pathlib import Path
from unittest.mock import patch

import torch

from mochi.brain.heuristic import HeuristicBrain
from mochi.brain.transformer import MochiTransformerBrain
from mochi.core.physiology import BodyState
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import Observation, PerceivedEntity
from mochi.runner.episode import EpisodeRunner
from mochi.sim.world import ToyWorld


def test_simulation_runs_without_cuda():
    """Ensure complete simulation stack functions when CUDA is unavailable."""
    with patch("torch.cuda.is_available", return_value=False):
        assert not torch.cuda.is_available()

        world = ToyWorld(seed=42)
        brain = MochiTransformerBrain(seed=42, device="cpu")
        runner = EpisodeRunner(world=world, brain=brain)

        recorder = runner.run(max_steps=5, seed=42)
        assert len(recorder.records) == 5

        # Verify all tensors and parameters remain on CPU
        for param in brain.parameters():
            assert param.device == torch.device("cpu")


def test_model_weights_persistence_cpu_safe(tmp_path: Path):
    """Weight serialization and deserialization must default to CPU without GPU leakage."""
    weights_path = tmp_path / "mochi_cpu_weights.pt"

    brain_orig = MochiTransformerBrain(d_model=32, nhead=2, num_layers=1, dim_feedforward=64, device="cpu")
    brain_orig.save_weights(weights_path)

    assert weights_path.exists()

    # Load into new instance
    brain_loaded = MochiTransformerBrain(d_model=32, nhead=2, num_layers=1, dim_feedforward=64, device="cpu")
    brain_loaded.load_weights(weights_path, map_location="cpu")

    for p1, p2 in zip(brain_orig.parameters(), brain_loaded.parameters()):
        assert torch.allclose(p1, p2)
        assert p2.device == torch.device("cpu")


def test_sensory_encoder_and_forward_on_cpu():
    """Verify sensory encoding and forward pass operate cleanly on CPU."""
    encoder = SensoryEncoder(max_entities=4)
    obs = Observation(
        body_state=BodyState(energy=0.9, hunger=0.1, fatigue=0.0, curiosity=0.8),
        perceived_entities=[],
    )
    batch = encoder.encode([obs])

    assert batch.shape_ids.device == torch.device("cpu")
    assert batch.body_vector.device == torch.device("cpu")

    brain = MochiTransformerBrain(d_model=32, nhead=2, num_layers=1, dim_feedforward=64, device="cpu")
    verb_logits, target_logits = brain(batch)

    assert verb_logits.device == torch.device("cpu")
    assert target_logits.device == torch.device("cpu")


def test_cpu_benchmark_harness():
    """Verify that the CPU benchmark harness runs and computes valid latency metrics."""
    from mochi.benchmarks.cpu_benchmark import benchmark_model

    brain = MochiTransformerBrain(d_model=32, nhead=2, num_layers=1, dim_feedforward=64, device="cpu")
    res = benchmark_model(name="TestTiny", brain=brain, batch_size=2, warmup=2, iterations=4)

    assert res.model_name == "TestTiny"
    assert res.batch_size == 2
    assert res.median_ms > 0.0
    assert res.p95_ms >= res.min_ms
    assert res.ticks_per_sec > 0.0
    assert res.rss_mb > 0.0
    assert "median_ms" in res.to_dict()
