"""Core modules for Kinexis 1.618."""

from .benchmark import BenchmarkReport, measure_core_prototype
from .cli import main as cli_main
from .cli import run_cli
from .decoder import BlockDiffusionDecoder, DecodeResult
from .experiments import (
    ScalingComparison,
    VerificationGainReport,
    compare_sequence_scaling,
    evaluate_verification_gain,
)
from .golden_search import GoldenSearchResult, golden_section_maximize, golden_section_minimize
from .loop import BudgetConfig, Orchestrator, StepResult, ToolRunner
from .memory_store import DocEntry, LocalTextIndex
from .packing import PackedTernaryMatrix, pack_ternary_matrix, unpack_ternary_matrix
from .pipeline import INV_PHI, PHI, KinexisPipeline, PipelineResult
from .report import KinexisReport, build_kinexis_report
from .snapshot import load_snapshot, save_snapshot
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
    "KinexisReport",
    "LatentLoopResult",
    "LinearStateCore",
    "LocalTextIndex",
    "OpStats",
    "Orchestrator",
    "PHI",
    "PackedTernaryMatrix",
    "PipelineResult",
    "ScalingComparison",
    "StepResult",
    "ToolRunner",
    "VerificationGainReport",
    "VerificationVerdict",
    "build_kinexis_report",
    "check_z3_smt2",
    "cli_main",
    "compare_sequence_scaling",
    "evaluate_verification_gain",
    "golden_section_maximize",
    "golden_section_minimize",
    "load_snapshot",
    "measure_core_prototype",
    "pack_ternary_matrix",
    "quantize_ternary_matrix",
    "run_cli",
    "run_latent_loop",
    "run_verification_suite",
    "save_snapshot",
    "ternary_matvec",
    "unpack_ternary_matrix",
]
