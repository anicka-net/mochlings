"""CPU autoregressive generation benchmarking suite for causal BabyLM models."""

from __future__ import annotations

import argparse
import os
import platform
import resource
import statistics
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_cpu_model() -> str:
    try:
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if "model name" in line:
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


@dataclass
class CausalBenchmarkResult:
    model_name: str
    params: int
    batch_size: int
    prompt_len: int
    gen_len: int
    threads: int
    ttft_median_ms: float
    ttft_p95_ms: float
    decode_tok_per_sec: float
    total_latency_ms: float
    rss_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "params": self.params,
            "batch_size": self.batch_size,
            "prompt_len": self.prompt_len,
            "gen_len": self.gen_len,
            "threads": self.threads,
            "ttft_median_ms": round(self.ttft_median_ms, 2),
            "ttft_p95_ms": round(self.ttft_p95_ms, 2),
            "decode_tok_per_sec": round(self.decode_tok_per_sec, 2),
            "total_latency_ms": round(self.total_latency_ms, 2),
            "rss_mb": round(self.rss_mb, 2),
        }


def benchmark_causal_generation(
    model: Any,
    tokenizer: Any,
    prompt_len: int,
    gen_len: int,
    batch_size: int = 1,
    iterations: int = 5,
    warmup: int = 2,
    device: str = "cpu",
) -> CausalBenchmarkResult:
    """Benchmark first-token latency and subsequent token generation throughput."""
    model.eval()
    model.to(device)

    # Construct synthetic prompt of exact token length
    vocab_size = model.config.vocab_size
    pad_id = tokenizer.eos_token_id or 0 if tokenizer else 0
    input_ids = torch.randint(10, min(vocab_size - 1, 1000), (batch_size, prompt_len), device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model.generate(
                input_ids,
                max_new_tokens=4,
                do_sample=False,
                pad_token_id=pad_id,
            )

    ttft_latencies: List[float] = []
    decode_rates: List[float] = []
    total_latencies: List[float] = []

    for _ in range(iterations):
        with torch.no_grad():
            # 1. Measure TTFT (prompt prefill + first token)
            t0 = time.perf_counter()
            out_prefill = model(input_ids)
            _ = torch.argmax(out_prefill.logits[:, -1, :], dim=-1)
            t_first = time.perf_counter()
            ttft_ms = (t_first - t0) * 1000.0
            ttft_latencies.append(ttft_ms)

            # 2. Measure full autoregressive generation
            t_start = time.perf_counter()
            _ = model.generate(
                input_ids,
                max_new_tokens=gen_len,
                do_sample=False,
                pad_token_id=pad_id,
            )
            t_end = time.perf_counter()
            total_sec = t_end - t_start
            total_latencies.append(total_sec * 1000.0)

            # Decode time for tokens 2..gen_len
            decode_sec = max(1e-5, total_sec - (ttft_ms / 1000.0))
            tokens_generated = (gen_len - 1) * batch_size
            tok_per_sec = tokens_generated / decode_sec
            decode_rates.append(tok_per_sec)

    ttft_sorted = sorted(ttft_latencies)
    ttft_median = statistics.median(ttft_sorted)
    p95_idx = int(round(0.95 * (len(ttft_sorted) - 1)))
    ttft_p95 = ttft_sorted[p95_idx]

    median_tok_sec = statistics.median(decode_rates)
    median_total_ms = statistics.median(total_latencies)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    return CausalBenchmarkResult(
        model_name=getattr(model.config, "_name_or_path", "causal_model"),
        params=sum(p.numel() for p in model.parameters()),
        batch_size=batch_size,
        prompt_len=prompt_len,
        gen_len=gen_len,
        threads=torch.get_num_threads(),
        ttft_median_ms=ttft_median,
        ttft_p95_ms=ttft_p95,
        decode_tok_per_sec=median_tok_sec,
        total_latency_ms=median_total_ms,
        rss_mb=rss_mb,
    )


def run_full_causal_benchmark(
    model_name: str = "qyxu1994/instanton-childes-heavy",
    threads: Optional[int] = None,
    iterations: int = 5,
) -> List[CausalBenchmarkResult]:
    """Run grid of prompt lengths, generation lengths, and batch sizes."""
    if threads is not None:
        torch.set_num_threads(threads)

    current_threads = torch.get_num_threads()
    cpu_name = get_cpu_model()

    print("=" * 88)
    print("  PROJECT MOCHI: CPU AUTOREGRESSIVE GENERATION BENCHMARK")
    print(f"  Model:        {model_name}")
    print(f"  CPU Model:    {cpu_name}")
    print(f"  CPU Threads:  {current_threads} (CUDA Disabled: {not torch.cuda.is_available()})")
    print(f"  Iterations:   {iterations}")
    print("=" * 88)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    configs = [
        # (prompt_len, gen_len, batch_size)
        (32, 8, 1),
        (32, 32, 1),
        (128, 32, 1),
        (256, 32, 1),
        (256, 64, 1),
        (32, 8, 4),
        (32, 32, 4),
        (128, 32, 4),
    ]

    results: List[CausalBenchmarkResult] = []

    for prompt_len, gen_len, bsz in configs:
        res = benchmark_causal_generation(
            model=model,
            tokenizer=tokenizer,
            prompt_len=prompt_len,
            gen_len=gen_len,
            batch_size=bsz,
            iterations=iterations,
            warmup=2,
            device="cpu",
        )
        results.append(res)
        print(
            f"Prompt {prompt_len:3d} | Gen {gen_len:2d} | Batch {bsz:1d} -> "
            f"TTFT: {res.ttft_median_ms:6.2f} ms (p95: {res.ttft_p95_ms:6.2f}) | "
            f"Decode: {res.decode_tok_per_sec:6.1f} tok/s | Total: {res.total_latency_ms:7.1f} ms"
        )

    print("\n" + "=" * 88)
    print("SUMMARY AUTOREGRESSIVE CPU TABLE:")
    print(f"{'Prompt':>6} | {'Gen':>4} | {'Batch':>5} | {'TTFT Med (ms)':>13} | {'TTFT p95 (ms)':>13} | {'Decode (tok/s)':>14} | {'Total ms':>9}")
    print("-" * 88)
    for r in results:
        print(
            f"{r.prompt_len:>6d} | {r.gen_len:>4d} | {r.batch_size:>5d} | "
            f"{r.ttft_median_ms:>13.2f} | {r.ttft_p95_ms:>13.2f} | {r.decode_tok_per_sec:>14.1f} | {r.total_latency_ms:>9.1f}"
        )
    print("=" * 88)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Causal CPU Autoregressive Benchmark")
    parser.add_argument("--model", type=str, default="qyxu1994/instanton-childes-heavy", help="Model name")
    parser.add_argument("--threads", type=int, default=4, help="CPU thread count")
    parser.add_argument("--iterations", type=int, default=5, help="Number of test iterations")
    args = parser.parse_args()

    run_full_causal_benchmark(model_name=args.model, threads=args.threads, iterations=args.iterations)


if __name__ == "__main__":
    main()
