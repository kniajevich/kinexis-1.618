"""Kinexis 1.618 core package."""

from __future__ import annotations

from typing import Any

__all__ = [
    "run_cli",
    "main",
    "check_z3_smt2",
    "VerificationVerdict",
    "verify_python_snippet",
    "CodeCheckReport",
    "run_repair_loop",
    "RepairResult",
    "pack_ternary_matrix",
    "unpack_ternary_matrix",
    "PackedTernaryMatrix",
    "quantize_ternary_matrix",
    "ternary_matvec",
    "build_kinexis_report",
    "KinexisReport",
    "LinearStateCore",
    "run_latent_loop",
    "golden_section_minimize",
    "golden_section_maximize",
    "GoldenSearchResult",
    "save_snapshot",
    "load_snapshot",
    "KinexisPipeline",
]

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "run_cli": (".cli", "run_cli"),
    "main": (".cli", "main"),
    "check_z3_smt2": (".verifier", "check_z3_smt2"),
    "VerificationVerdict": (".verifier", "VerificationVerdict"),
    "verify_python_snippet": (".code_guard", "verify_python_snippet"),
    "CodeCheckReport": (".code_guard", "CodeCheckReport"),
    "run_repair_loop": (".repair_loop", "run_repair_loop"),
    "RepairResult": (".repair_loop", "RepairResult"),
    "pack_ternary_matrix": (".packing", "pack_ternary_matrix"),
    "unpack_ternary_matrix": (".packing", "unpack_ternary_matrix"),
    "PackedTernaryMatrix": (".packing", "PackedTernaryMatrix"),
    "quantize_ternary_matrix": (".ternary", "quantize_ternary_matrix"),
    "ternary_matvec": (".ternary", "ternary_matvec"),
    "build_kinexis_report": (".report", "build_kinexis_report"),
    "KinexisReport": (".report", "KinexisReport"),
    "LinearStateCore": (".state", "LinearStateCore"),
    "run_latent_loop": (".state", "run_latent_loop"),
    "golden_section_minimize": (".golden_search", "golden_section_minimize"),
    "golden_section_maximize": (".golden_search", "golden_section_maximize"),
    "GoldenSearchResult": (".golden_search", "GoldenSearchResult"),
    "save_snapshot": (".snapshot", "save_snapshot"),
    "load_snapshot": (".snapshot", "load_snapshot"),
    "KinexisPipeline": (".pipeline", "KinexisPipeline"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    from importlib import import_module

    mod = import_module(mod_name, __package__)
    return getattr(mod, attr_name)
