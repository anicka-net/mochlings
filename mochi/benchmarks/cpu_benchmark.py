"""Reproducible CPU inference benchmark harness for Project Mochi organisms."""

from __future__ import annotations

import argparse
import os
import platform
import resource
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from mochi.brain.transformer import MochiTransformerBrain
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.perception.encoder import EncodedSensoryBatch, SensoryEncoder
from mochi.perception.observation import Observation, PerceivedEntity


def get_cpu_info() -> str:
    """Detect CPU model string from system info."""
    try:
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if "model name" in line:
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def get_total_ram_gb() -> float:
    """Detect system total RAM in gigabytes."""
    try:
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def create_synthetic_batch(encoder: SensoryEncoder, batch_size: int, num_entities: int = 5) -> EncodedSensoryBatch:
    """Create realistic synthetic observation batch for benchmarking."""
    observations: List[Observation] = []
    shapes = list(ShapeType)
    colors = list(ColorType)
    types = list(EntityType)

    for b in range(batch_size):
        entities: List[PerceivedEntity] = []
        for e in range(min(num_entities, encoder.max_entities)):
            entities.append(
                PerceivedEntity(
                    id=f"obj_{b}_{e}",
                    shape=shapes[e % len(shapes)],
                    color=colors[e % len(colors)],
                    entity_type=types[e % len(types)],
                    rel_x=(e + 1) * 0.8 - 2.0,
                    rel_y=(e + 1) * 0.6 - 1.5,
                    distance=float((e + 1) * 1.0),
                    is_edible=(e % 2 == 0),
                    is_movable=(e % 3 != 0),
                    is_inspectable=True,
                )
            )

        observations.append(
            Observation(
                body_state=BodyState(energy=0.75, hunger=0.25, fatigue=0.15, curiosity=0.6),
                perceived_entities=entities,
                tick=10,
            )
        )

    return encoder.encode(observations)


@dataclass
class BenchmarkResult:
    model_name: str
    params: int
    batch_size: int
    threads: int
    iterations: int
    min_ms: float
    median_ms: float
    p95_ms: float
    max_ms: float
    ticks_per_sec: float
    rss_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "params": self.params,
            "batch_size": self.batch_size,
            "threads": self.threads,
            "iterations": self.iterations,
            "min_ms": round(self.min_ms, 3),
            "median_ms": round(self.median_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "max_ms": round(self.max_ms, 3),
            "ticks_per_sec": round(self.ticks_per_sec, 2),
            "rss_mb": round(self.rss_mb, 2),
        }


def benchmark_model(
    name: str,
    brain: MochiTransformerBrain,
    batch_size: int,
    warmup: int = 5,
    iterations: int = 30,
) -> BenchmarkResult:
    """Benchmark forward pass latency on CPU."""
    encoder = brain.encoder
    batch = create_synthetic_batch(encoder, batch_size=batch_size)

    # Force CPU
    brain.eval()
    brain.to("cpu")

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = brain(batch)

    # Timed runs
    latencies_ms: List[float] = []
    with torch.no_grad():
        for _ in range(iterations):
            t0 = time.perf_counter()
            _ = brain(batch)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    latencies_sorted = sorted(latencies_ms)
    min_ms = latencies_sorted[0]
    median_ms = statistics.median(latencies_sorted)
    p95_idx = int(round(0.95 * (len(latencies_sorted) - 1)))
    p95_ms = latencies_sorted[p95_idx]
    max_ms = latencies_sorted[-1]

    # Throughput: batch_size decisions per forward pass
    ticks_per_sec = (batch_size * 1000.0) / median_ms if median_ms > 0 else 0.0

    # Memory usage in MB
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On Linux ru_maxrss is in KiB
    rss_mb = rss_kb / 1024.0

    return BenchmarkResult(
        model_name=name,
        params=brain.parameter_count(),
        batch_size=batch_size,
        threads=torch.get_num_threads(),
        iterations=iterations,
        min_ms=min_ms,
        median_ms=median_ms,
        p95_ms=p95_ms,
        max_ms=max_ms,
        ticks_per_sec=ticks_per_sec,
        rss_mb=rss_mb,
    )


def run_cpu_benchmarks(
    batch_sizes: Optional[List[int]] = None,
    threads: Optional[int] = None,
    iterations: int = 25,
) -> List[BenchmarkResult]:
    """Run full CPU benchmark suite across tiny, medium, and spec-scale models."""
    if batch_sizes is None:
        batch_sizes = [1, 4, 8]

    if threads is not None:
        torch.set_num_threads(threads)

    current_threads = torch.get_num_threads()
    cpu_info = get_cpu_info()
    ram_gb = get_total_ram_gb()

    print("=" * 80)
    print("  PROJECT MOCHI: CPU INFERENCE BENCHMARK HARNESS")
    print(f"  CPU Model:    {cpu_info}")
    print(f"  System RAM:   {ram_gb:.1f} GB")
    print(f"  PyTorch:      {torch.__version__} (CUDA Available: {torch.cuda.is_available()})")
    print(f"  CPU Threads:  {current_threads}")
    print(f"  Iterations:   {iterations} (after 5 warmup passes)")
    print("=" * 80)

    model_configs = [
        (
            "Tiny (CI Default)",
            dict(d_model=64, nhead=4, num_layers=2, dim_feedforward=128),
        ),
        (
            "Medium (Intermediate)",
            dict(d_model=128, nhead=4, num_layers=4, dim_feedforward=512),
        ),
        (
            "Spec-Scale (Target)",
            dict(d_model=512, nhead=8, num_layers=8, dim_feedforward=1536),
        ),
    ]

    results: List[BenchmarkResult] = []

    for name, config in model_configs:
        print(f"\nInstantiating {name}...")
        brain = MochiTransformerBrain(**config, device="cpu")
        param_count = brain.parameter_count()
        print(f"  Parameters: {param_count:,}")

        for bsz in batch_sizes:
            res = benchmark_model(
                name=name,
                brain=brain,
                batch_size=bsz,
                warmup=5,
                iterations=iterations,
            )
            results.append(res)
            print(
                f"  Batch {bsz:2d} Mochlings | Median: {res.median_ms:6.2f} ms | "
                f"p95: {res.p95_ms:6.2f} ms | Throughput: {res.ticks_per_sec:6.1f} ticks/s | RSS: {res.rss_mb:6.1f} MB"
            )

    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON TABLE:")
    print(f"{'Model':<24} | {'Params':>10} | {'Batch':>5} | {'Median ms':>10} | {'p95 ms':>10} | {'Ticks/s':>9} | {'RSS MB':>8}")
    print("-" * 88)
    for r in results:
        print(
            f"{r.model_name:<24} | {r.params:>10,} | {r.batch_size:>5d} | "
            f"{r.median_ms:>10.2f} | {r.p95_ms:>10.2f} | {r.ticks_per_sec:>9.1f} | {r.rss_mb:>8.1f}"
        )
    print("=" * 80)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project Mochi CPU Inference Benchmark")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8], help="Batch sizes to evaluate")
    parser.add_argument("--threads", type=int, default=None, help="PyTorch CPU thread count override")
    parser.add_argument("--iterations", type=int, default=25, help="Number of benchmark iterations")
    args = parser.parse_args()

    run_cpu_benchmarks(
        batch_sizes=args.batch_sizes,
        threads=args.threads,
        iterations=args.iterations,
    )


if __name__ == "__main__":
    main()
