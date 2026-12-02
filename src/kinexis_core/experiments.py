"""Comparative ablation experiments for Kinexis 1.618 hypotheses."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Sequence, TypeVar

from .state import LinearStateCore

T = TypeVar("T")


@dataclass
class ScalingComparison:
    seq_len: int
    dim: int
    linear_ms: float
    quadratic_ms: float
    linear_ops: int
    quadratic_ops: int


def compare_sequence_scaling(seq_len: int = 64, dim: int = 16) -> ScalingComparison:
    """Compares linear recurrent state steps against O(T^2) pairwise token interactions."""
    n = max(1, seq_len)
    d = max(1, dim)
    tokens = [[((i + j) % 7 - 3) * 0.1 for j in range(d)] for i in range(n)]

    core = LinearStateCore(dim=d, use_ttt=False)
    t0 = time.perf_counter()
    for vec in tokens:
        core.step(vec)
    linear_ms = (time.perf_counter() - t0) * 1000.0
    linear_ops = n * d

    t1 = time.perf_counter()
    acc = 0.0
    quad_ops = 0
    for i in range(n):
        for j in range(n):
            dot = 0.0
            for k in range(d):
                dot += tokens[i][k] * tokens[j][k]
                quad_ops += 2
            acc += dot
    quadratic_ms = (time.perf_counter() - t1) * 1000.0
    _ = acc

    return ScalingComparison(
        seq_len=n,
        dim=d,
        linear_ms=linear_ms,
        quadratic_ms=quadratic_ms,
        linear_ops=linear_ops,
        quadratic_ops=quad_ops,
    )


@dataclass
class VerificationGainReport:
    total_candidates: int
    raw_pass_rate: float
    verified_pass_rate: float
    rejected_count: int


def evaluate_verification_gain(
    candidates: Sequence[T],
    verifier_fn: Callable[[T], bool],
    ground_truth_fn: Callable[[T], bool],
) -> VerificationGainReport:
    """Measures ground-truth validity before and after filtering candidates through verifier_fn."""
    if not candidates:
        return VerificationGainReport(
            total_candidates=0,
            raw_pass_rate=0.0,
            verified_pass_rate=0.0,
            rejected_count=0,
        )

    raw_valid = sum(1 for c in candidates if ground_truth_fn(c))
    kept = [c for c in candidates if verifier_fn(c)]
    rejected = len(candidates) - len(kept)

    if not kept:
        verified_rate = 0.0
    else:
        verified_valid = sum(1 for c in kept if ground_truth_fn(c))
        verified_rate = verified_valid / len(kept)

    return VerificationGainReport(
        total_candidates=len(candidates),
        raw_pass_rate=raw_valid / len(candidates),
        verified_pass_rate=verified_rate,
        rejected_count=rejected,
    )
