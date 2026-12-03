"""On-demand formal (Z3) and external-tool verification helpers for Kinexis 1.618."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .loop import ToolRunner


@dataclass
class VerificationVerdict:
    passed: bool
    checker: str
    summary: str
    status: str = "unknown"


def _evaluate_outcome(outcome: str, expected_status: Optional[str]) -> bool:
    if outcome not in ("sat", "unsat"):
        return False
    if expected_status is not None:
        return outcome == expected_status.strip().lower()
    return True


def check_z3_smt2(
    smt_script: str,
    timeout_sec: float = 5.0,
    expected_status: Optional[str] = None,
) -> VerificationVerdict:
    """Evaluates an SMT-LIB2 snippet using Z3 CLI or Python z3 bindings if available."""
    norm_expected = expected_status.strip().lower() if expected_status else None
    z3_bin = shutil.which("z3")
    if z3_bin:
        with tempfile.NamedTemporaryFile("w", suffix=".smt2", delete=False, encoding="utf-8") as tmp:
            tmp.write(smt_script)
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(
                [z3_bin, str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            first_line = out.splitlines()[0].strip().lower() if out else ""
            outcome = first_line if first_line in ("sat", "unsat") else "error"
            ok = proc.returncode == 0 and _evaluate_outcome(outcome, norm_expected)
            return VerificationVerdict(
                passed=ok,
                checker="z3-cli",
                summary=out[:1000],
                status=outcome,
            )
        except subprocess.TimeoutExpired:
            return VerificationVerdict(
                passed=False,
                checker="z3-cli",
                summary="z3 timed out",
                status="timeout",
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    if importlib.util.find_spec("z3") is not None:
        import z3  # type: ignore

        solver = z3.Solver()
        solver.set("timeout", int(timeout_sec * 1000))
        solver.from_string(smt_script)
        res = solver.check()
        if res == z3.sat:
            outcome = "sat"
        elif res == z3.unsat:
            outcome = "unsat"
        else:
            outcome = "unknown"
        ok = _evaluate_outcome(outcome, norm_expected)
        model_info = str(solver.model()) if res == z3.sat else ""
        return VerificationVerdict(
            passed=ok,
            checker="z3-py",
            summary=f"{res} {model_info}".strip()[:1000],
            status=outcome,
        )

    return VerificationVerdict(
        passed=False,
        checker="z3",
        summary="z3 not installed (neither CLI nor Python package found)",
        status="missing",
    )


def run_verification_suite(
    checks: List[tuple[str, List[str]]],
    runner: Optional[ToolRunner] = None,
) -> Dict[str, VerificationVerdict]:
    """Runs allowed external verification tools in sequence and returns verdicts by tool."""
    active_runner = runner or ToolRunner()
    results: Dict[str, VerificationVerdict] = {}
    for tool, args in checks:
        ok, out = active_runner.run(tool, args=args)
        results[tool] = VerificationVerdict(
            passed=ok,
            checker=tool,
            summary=out,
            status="pass" if ok else "fail",
        )
    return results
