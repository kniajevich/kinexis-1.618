"""Budgeted orchestrator, ternary ops, linear/TTT state, and latent loop for Kinexis 1.618."""

from .loop import BudgetConfig, Orchestrator, StepResult, ToolRunner
from .state import LatentLoopResult, LinearStateCore, run_latent_loop
from .ternary import OpStats, quantize_ternary_matrix, ternary_matvec

__all__ = [
    "BudgetConfig",
    "LatentLoopResult",
    "LinearStateCore",
    "OpStats",
    "Orchestrator",
    "StepResult",
    "ToolRunner",
    "quantize_ternary_matrix",
    "run_latent_loop",
    "ternary_matvec",
]
