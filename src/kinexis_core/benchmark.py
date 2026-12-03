"""Lightweight timing, memory, and efficiency metrics for Kinexis 1.618."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Callable, List, Tuple

from .state import run_latent_loop
from .ternary import quantize_ternary_matrix, ternary_matvec


@dataclass
class BenchmarkReport:
    elapsed_ms: float
    peak_mem_kb: float
    add_sub_ops: int
    mul_ops: int
    zero_ratio: float
    latent_iters: int
    latent_converged: bool


def measure_core_prototype(
    weights: List[List[float]],
    x: List[float],
    latent_step_fn: Callable[[List[float], int], List[float]],
    max_latent_iters: int = 8,
) -> Tuple[List[float], BenchmarkReport]:
    """Runs a combined ternary matvec + latent loop benchmark and records resource usage."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    t0 = time.perf_counter()
    try:
        q_w, scale = quantize_ternary_matrix(weights)
        out, op_stats = ternary_matvec(q_w, scale, x)
        latent_res = run_latent_loop(out, step_fn=latent_step_fn, max_iters=max_latent_iters)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing and tracemalloc.is_tracing():
            tracemalloc.stop()

    report = BenchmarkReport(
        elapsed_ms=elapsed_ms,
        peak_mem_kb=peak_bytes / 1024.0,
        add_sub_ops=op_stats.add_sub_ops,
        mul_ops=op_stats.mul_ops,
        zero_ratio=op_stats.zero_ratio,
        latent_iters=latent_res.iterations,
        latent_converged=latent_res.converged,
    )
    return latent_res.final_latent, report
