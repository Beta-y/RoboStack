"""Inference benchmarking utilities.

Measures latency (single-sample time) and throughput (samples/second) for
deployed models across different backends.

Latency measurement best practices:
  - Use GPU synchronization (torch.cuda.synchronize) before timing
  - Run warmup iterations to exclude one-time overhead
  - Report p50/p95/p99, not just mean (jitter matters in real-time systems)
"""

import torch
import time
import numpy as np
from typing import Callable, Optional


def benchmark_latency(
    inference_fn: Callable[[torch.Tensor], torch.Tensor],
    input_tensor: torch.Tensor,
    warmup: int = 50,
    iterations: int = 500,
    device: Optional[torch.device] = None,
) -> dict[str, float]:
    """Measure single-sample inference latency.

    Args:
        inference_fn: Callable that takes a tensor and returns a tensor.
        input_tensor: Single sample (batch=1) input tensor.
        warmup: Number of warmup runs (excluded from stats).
        iterations: Number of measurement runs.
        device: torch.device for GPU synchronization.

    Returns:
        Dict with keys: mean_ms, median_ms, p95_ms, p99_ms, min_ms, max_ms.
    """
    timings = []

    # Warmup
    for _ in range(warmup):
        _ = inference_fn(input_tensor)

    # Benchmark
    if device is not None and device.type == "cuda":
        start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
        end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]

        for i in range(iterations):
            start_events[i].record()
            _ = inference_fn(input_tensor)
            end_events[i].record()

        torch.cuda.synchronize()
        timings = [
            start.elapsed_time(end)
            for start, end in zip(start_events, end_events)
        ]
    else:
        for _ in range(iterations):
            t0 = time.perf_counter()
            _ = inference_fn(input_tensor)
            timings.append((time.perf_counter() - t0) * 1000)  # ms

    timings = np.array(timings)
    return {
        "mean_ms": float(np.mean(timings)),
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "p99_ms": float(np.percentile(timings, 99)),
        "min_ms": float(np.min(timings)),
        "max_ms": float(np.max(timings)),
    }


def benchmark_throughput(
    inference_fn: Callable[[torch.Tensor], torch.Tensor],
    input_tensor: torch.Tensor,
    warmup: int = 10,
    iterations: int = 100,
    device: Optional[torch.device] = None,
) -> dict[str, float]:
    """Measure batch throughput in samples/second.

    Args:
        inference_fn: Callable that takes a batch tensor and returns a tensor.
        input_tensor: Batch input tensor.
        warmup: Number of warmup batches.
        iterations: Number of measurement batches.
        device: torch.device.

    Returns:
        Dict with keys: batches_per_sec, samples_per_sec, batch_size.
    """
    batch_size = input_tensor.shape[0]

    for _ in range(warmup):
        _ = inference_fn(input_tensor)

    if device is not None and device.type == "cuda":
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iterations):
            _ = inference_fn(input_tensor)
        torch.cuda.synchronize()
    else:
        t0 = time.perf_counter()
        for _ in range(iterations):
            _ = inference_fn(input_tensor)

    elapsed = time.perf_counter() - t0
    batches_per_sec = iterations / elapsed
    samples_per_sec = batches_per_sec * batch_size

    return {
        "batches_per_sec": batches_per_sec,
        "samples_per_sec": samples_per_sec,
        "batch_size": batch_size,
    }


def compare_backends(
    backends: dict[str, Callable],
    input_tensor: torch.Tensor,
    warmup: int = 30,
    iterations: int = 200,
    device: Optional[torch.device] = None,
) -> dict[str, dict]:
    """Benchmark multiple inference backends and compare.

    Args:
        backends: Dict mapping name → inference function.
        input_tensor: Input tensor (batch=1 for latency, batch>1 for throughput).
        warmup, iterations: Benchmark parameters.
        device: torch.device.

    Returns:
        Dict mapping backend name → latency stats.

    Example:
        >>> results = compare_backends({
        ...     "PyTorch": lambda x: model(x),
        ...     "TorchScript": lambda x: traced_model(x),
        ... }, input_tensor)
    """
    results = {}
    for name, fn in backends.items():
        print(f"Benchmarking {name}...")
        stats = benchmark_latency(fn, input_tensor, warmup, iterations, device)
        stats["latency_us"] = stats["mean_ms"] * 1000
        results[name] = stats
        print(f"  {name:20s}: {stats['mean_ms']:7.3f} ms (p99: {stats['p99_ms']:7.3f} ms)")

    return results
