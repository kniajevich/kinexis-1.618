"""Core modules for Kinexis 1.618: orchestrator, ternary ops, linear/TTT state, decoder, index, verifier, and benchmark."""

from .benchmark import BenchmarkReport, measure_core_prototype
from .decoder import BlockDiffusionDecoder, DecodeResult
from .loop import BudgetConfig, Orchestrator, StepResult, ToolRunner
from .memory_store import DocEntry, LocalTextIndex
from .state import LatentLoopResult, LinearStateCore, run_latent_loop
from .ternary import OpStats, quantize_ternary_matrix, ternary_matvec
from .verifier import VerificationVerdict, check_z3_smt2, run_verification_suite

__all__ = [
    "BenchmarkReport",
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
    "VerificationVerdict",
    "check_z3_smt2",
    "measure_core_prototype",
    "quantize_ternary_matrix",
    "run_latent_loop",
    "run_verification_suite",
    "ternary_matvec",
]
