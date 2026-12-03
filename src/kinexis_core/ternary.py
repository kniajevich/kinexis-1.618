"""1.58-bit ternary weights ({-1, 0, +1}) and operation accounting for Kinexis 1.618."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List


@dataclass
class OpStats:
    add_sub_ops: int
    mul_ops: int
    zero_ratio: float


def quantize_ternary_matrix(weights: List[List[float]], deadzone: float = 0.25) -> tuple[List[List[int]], float]:
    """Quantizes a 2D float matrix into {-1, 0, +1} with mean-abs scale."""
    if deadzone < 0.0 or not math.isfinite(deadzone):
        raise ValueError("deadzone must be a finite non-negative number")
    if not weights or not weights[0]:
        return [], 1.0

    for row in weights:
        if any(not math.isfinite(x) for x in row):
            raise ValueError("weights must contain only finite values")
    flat_abs = [abs(x) for row in weights for x in row]
    scale = sum(flat_abs) / len(flat_abs)
    if scale == 0.0:
        scale = 1.0

    ternary: List[List[int]] = []
    for row in weights:
        q_row: List[int] = []
        for w in row:
            norm = w / scale
            if norm > deadzone:
                q_row.append(1)
            elif norm < -deadzone:
                q_row.append(-1)
            else:
                q_row.append(0)
        ternary.append(q_row)

    return ternary, scale


def ternary_matvec(weights_t: List[List[int]], scale: float, x: List[float]) -> tuple[List[float], OpStats]:
    """Computes y = scale * (W_ternary @ x) using only additions/subtractions and scaling."""
    out_dim = len(weights_t)
    if out_dim == 0:
        if x:
            raise ValueError("weights_t is empty but x is not")
        return [], OpStats(add_sub_ops=0, mul_ops=0, zero_ratio=1.0)

    in_dim = len(weights_t[0])
    if len(x) != in_dim:
        raise ValueError(f"input dim {len(x)} != weight cols {in_dim}")

    if not math.isfinite(scale):
        raise ValueError("scale must be a finite number")

    if not all(math.isfinite(val) for val in x):
        raise ValueError("Input vector x contains non-finite value")

    for r_idx, row in enumerate(weights_t):
        if len(row) != in_dim:
            raise ValueError(
                f"Dimension mismatch at row {r_idx}: row length {len(row)} != expected cols {in_dim}"
            )

    total_entries = out_dim * in_dim
    zero_count = 0
    add_sub_ops = 0
    y: List[float] = []

    for row in weights_t:
        acc = 0.0
        for w_q, x_val in zip(row, x):
            if w_q == 0:
                zero_count += 1
                continue
            if w_q > 0:
                acc += x_val
            else:
                acc -= x_val
            add_sub_ops += 1
        y.append(acc * scale)

    # Scale multiplication happens once per output element, not per inner product weight.
    mul_ops = out_dim
    zero_ratio = zero_count / total_entries if total_entries else 1.0
    return y, OpStats(add_sub_ops=add_sub_ops, mul_ops=mul_ops, zero_ratio=zero_ratio)
