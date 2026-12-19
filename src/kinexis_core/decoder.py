"""Block-oriented parallel / iterative refinement decoder for Kinexis 1.618."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence


@dataclass
class DecodeResult:
    tokens: List[str]
    passes: int
    confidences: List[float]


@dataclass
class BlockDiffusionDecoder:
    """Refines a block of tokens in parallel passes rather than strict left-to-right token-by-token."""

    block_size: int = 8
    max_passes: int = 4
    confidence_threshold: float = 0.85
    mask_token: str = "<MASK>"

    def decode_block(
        self,
        prompt_context: Sequence[str],
        scorer_fn: Callable[[Sequence[str], int, int], tuple[str, float]],
    ) -> DecodeResult:
        """scorer_fn(current_block, pass_idx, slot_idx) -> (candidate_token, confidence)."""
        if self.block_size <= 0:
            return DecodeResult(tokens=[], passes=0, confidences=[])

        tokens = [self.mask_token] * self.block_size
        confidences = [0.0] * self.block_size
        locked = [False] * self.block_size
        passes_run = 0

        for pass_idx in range(1, self.max_passes + 1):
            passes_run = pass_idx
            snapshot = list(tokens)
            for idx in range(self.block_size):
                if locked[idx]:
                    continue
                # Provide prompt context plus current unmasked neighbors as view.
                view = [*prompt_context, *snapshot]
                cand_tok, conf = scorer_fn(view, pass_idx, idx)
                tokens[idx] = cand_tok
                confidences[idx] = conf
                if conf >= self.confidence_threshold:
                    locked[idx] = True

            if all(locked):
                break

        return DecodeResult(tokens=tokens, passes=passes_run, confidences=confidences)
