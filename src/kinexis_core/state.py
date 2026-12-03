"""Linear-time recurrent state (Mamba/RWKV style), optional TTT fast weights, and latent loop."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional


@dataclass
class LinearStateCore:
    """Fixed-size O(1)-per-step recurrent state with optional fast-weight (TTT) adaptation."""

    dim: int
    ttt_lr: float = 0.05
    use_ttt: bool = False
    state: List[float] = field(default_factory=list)
    fast_weights: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.state:
            self.state = [0.0] * self.dim
        if not self.fast_weights:
            self.fast_weights = [1.0] * self.dim

    @staticmethod
    def _sigmoid(val: float) -> float:
        clamped = max(-20.0, min(20.0, val))
        return 1.0 / (1.0 + math.exp(-clamped))

    def step(self, x: List[float], decay_raw: Optional[List[float]] = None) -> List[float]:
        """Updates recurrent state for one token/step in O(dim) time and O(dim) memory."""
        if len(x) != self.dim:
            raise ValueError(f"expected input dim {self.dim}, got {len(x)}")
        if any(not math.isfinite(v) for v in x):
            raise ValueError("input vector x must contain only finite values")

        if decay_raw is not None:
            if len(decay_raw) != self.dim:
                raise ValueError(f'expected decay_raw dim {self.dim}, got {len(decay_raw)}')
            if any(not math.isfinite(v) for v in decay_raw):
                raise ValueError("decay_raw must contain only finite values")
        decays = decay_raw if decay_raw is not None else [0.0] * self.dim
        next_state: List[float] = []
        out: List[float] = []

        for i in range(self.dim):
            keep = self._sigmoid(decays[i])
            fw = self.fast_weights[i] if self.use_ttt else 1.0
            val = x[i] * fw
            s_new = keep * self.state[i] + (1.0 - keep) * val

            if self.use_ttt:
                # Lightweight self-supervised prediction error update on the current step.
                err = s_new - val
                self.fast_weights[i] = max(-2.0, min(2.0, fw - self.ttt_lr * err * x[i]))

            next_state.append(s_new)
            out.append(math.tanh(s_new))

        self.state = next_state
        return out

    def reset_state(self) -> None:
        """Resets recurrent state and optional TTT fast weights to initial values."""
        self.state = [0.0] * self.dim
        self.fast_weights = [1.0] * self.dim

    def forward_sequence(self, seq: List[List[float]]) -> List[List[float]]:
        """Processes a sequence of vectors linearly in sequence length."""
        return [self.step(token) for token in seq]


@dataclass
class LatentLoopResult:
    final_latent: List[float]
    iterations: int
    converged: bool
    last_delta: float


def run_latent_loop(
    initial_latent: List[float],
    step_fn: Callable[[List[float], int], List[float]],
    max_iters: int = 8,
    tol: float = 1e-4,
) -> LatentLoopResult:
    """Iterates in latent space before emitting output, stopping early on convergence."""
    if max_iters < 1:
        raise ValueError('max_iters must be >= 1')
    if tol < 0.0:
        raise ValueError('tol must be non-negative')
    latent = list(initial_latent)
    last_delta = float("inf")
    converged = False

    for it in range(1, max_iters + 1):
        nxt = step_fn(latent, it)
        if len(nxt) != len(latent):
            raise ValueError("step_fn must preserve latent dimensionality")

        diff = math.sqrt(sum((a - b) ** 2 for a, b in zip(latent, nxt)))
        latent = nxt
        last_delta = diff

        if diff <= tol:
            converged = True
            return LatentLoopResult(final_latent=latent, iterations=it, converged=True, last_delta=diff)

    return LatentLoopResult(final_latent=latent, iterations=max_iters, converged=converged, last_delta=last_delta)
