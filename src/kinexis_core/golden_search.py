"""Derivative-free 1D golden-section search for tuning scalar parameters in Kinexis 1.618."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

PHI: float = (1.0 + math.sqrt(5.0)) / 2.0
INV_PHI: float = 1.0 / PHI  # ~0.6180339887


@dataclass
class GoldenSearchResult:
    best_x: float
    best_value: float
    iterations: int
    evals: int


def golden_section_minimize(
    fn: Callable[[float], float],
    low: float,
    high: float,
    tol: float = 1e-4,
    max_iters: int = 50,
) -> GoldenSearchResult:
    """Minimizes a unimodal scalar function fn(x) over [low, high] using golden ratio cuts."""
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError("low and high bounds must be finite")
    if high < low:
        low, high = high, low
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be positive and finite")
    if max_iters < 1:
        raise ValueError("max_iters must be >= 1")

    a = float(low)
    b = float(high)
    c = b - INV_PHI * (b - a)
    d = a + INV_PHI * (b - a)
    fc = fn(c)
    fd = fn(d)
    evals = 2
    iters = 0

    for it in range(1, max_iters + 1):
        iters = it
        if abs(b - a) <= tol:
            break
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - INV_PHI * (b - a)
            fc = fn(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + INV_PHI * (b - a)
            fd = fn(d)
        evals += 1

    if fc <= fd:
        return GoldenSearchResult(best_x=c, best_value=fc, iterations=iters, evals=evals)
    return GoldenSearchResult(best_x=d, best_value=fd, iterations=iters, evals=evals)


def golden_section_maximize(
    fn: Callable[[float], float],
    low: float,
    high: float,
    tol: float = 1e-4,
    max_iters: int = 50,
) -> GoldenSearchResult:
    """Maximizes fn(x) over [low, high] by minimizing -fn(x)."""
    res = golden_section_minimize(lambda x: -fn(x), low=low, high=high, tol=tol, max_iters=max_iters)
    return GoldenSearchResult(
        best_x=res.best_x,
        best_value=-res.best_value,
        iterations=res.iterations,
        evals=res.evals,
    )
