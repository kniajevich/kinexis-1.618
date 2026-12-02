"""Core modules for Kinexis 1.618."""

from .benchmark import BenchmarkReport, measure_core_prototype
from .cli import main as cli_main
from .cli import run_cli
from .decoder import BlockDiffusionDecoder, DecodeResult
from .golden_search import GoldenSearchResult, golden_section_maximize, golden_section_minimize
from .loop import BudgetConfig, Orchestrator, StepResult, ToolRunner
from .memory_store import DocEntry, LocalTextIndex
from .packing import PackedTernaryMatrix, pack_ternary_matrix, unpack_ternary_matrix
from .pipeline import INV_PHI, PHI, KinexisPipeline, PipelineResult
from .state import LatentLoopResult, LinearStateCore, run_latent_loop
from .ternary import OpStats, quantize_ternary_matrix, ternary_matvec
from .verifier import VerificationVerdict, check_z3_smt2, run_verification_suite

__all__ = [
    "BenchmarkReport",
    "BlockDiffusionDecoder",
    "BudgetConfig",
    "DecodeResult",
    "DocEntry",
    "GoldenSearchResult",
    "INV_PHI",
    "KinexisPipeline",
    "LatentLoopResult",
    "LinearStateCore",
    "LocalTextIndex",
    "OpStats",
    "Orchestrator",
    "PHI",
    "PackedTernaryMatrix",
    "PipelineResult",
    "StepResult",
    "ToolRunner",
    "VerificationVerdict",
    "check_z3_smt2",
    "cli_main",
    "golden_section_maximize",
    "golden_section_minimize",
    "measure_core_prototype",
    "pack_ternary_matrix",
    "quantize_ternary_matrix",
    "run_cli",
    "run_latent_loop",
    "run_verification_suite",
    "ternary_matvec",
    "unpack_ternary_matrix",
]
