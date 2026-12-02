"""Core modules for Kinexis 1.618: orchestrator, ternary ops, linear/TTT state, decoder, and text index."""

from .decoder import BlockDiffusionDecoder, DecodeResult
from .loop import BudgetConfig, Orchestrator, StepResult, ToolRunner
from .memory_store import DocEntry, LocalTextIndex
from .state import LatentLoopResult, LinearStateCore, run_latent_loop
from .ternary import OpStats, quantize_ternary_matrix, ternary_matvec

__all__ = [
    "BlockDiffusionDecoder",
    "BudgetConfig",
    "DecodeResult",
    "DocEntry",
    "LatentLoopResult",
    "LinearStateCore",
    "LocalTextIndex",
    "OpStats",
    "Orchestrator",
    "StepResult",
    "ToolRunner",
    "quantize_ternary_matrix",
    "run_latent_loop",
    "ternary_matvec",
]
