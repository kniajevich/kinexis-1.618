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
    model: Optional[str] = None


def _parse_cli_outcome(raw_output: str) -> tuple[str, Optional[str]]:
    lines = [line.strip() for line in raw_output.splitlines() if line.strip()]
    if not lines:
        return "error", None
    first = lines[0].lower()
    if first in ("sat", "unsat", "unknown"):
        remainder = "\n".join(lines[1:]).strip() or None
        return first, remainder
    return "error", None


def _evaluate_outcome(
    outcome: str,
    expected_status: Optional[str],
    mode: Optional[str] = None,
) -> bool:
    if outcome not in ("sat", "unsat"):
        return False
    if expected_status is not None:
        return outcome == expected_status.strip().lower()
    if mode is not None:
        norm_mode = mode.strip().lower()
        if norm_mode == "invariant":
            # Invariant/assertion-violation check: unsat proves counterexample does not exist.
            return outcome == "unsat"
        if norm_mode in ("satisfiable", "postcondition", "sat"):
            return outcome == "sat"
    return True


def check_z3_smt2(
    smt_script: str,
    timeout_sec: float = 5.0,
    expected_status: Optional[str] = None,
    mode: Optional[str] = None,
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
            outcome, model_text = _parse_cli_outcome(out)
            ok = proc.returncode == 0 and _evaluate_outcome(outcome, norm_expected, mode=mode)
            return VerificationVerdict(
                passed=ok,
                checker="z3-cli",
                summary=out[:1000],
                status=outcome,
                model=model_text[:1000] if model_text else None,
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
        model_text: Optional[str] = None
        if res == z3.sat:
            outcome = "sat"
            model_text = str(solver.model())
        elif res == z3.unsat:
            outcome = "unsat"
        else:
            outcome = "unknown"
        ok = _evaluate_outcome(outcome, norm_expected, mode=mode)
        summary_parts = [str(res)]
        if model_text:
            summary_parts.append(model_text)
        return VerificationVerdict(
            passed=ok,
            checker="z3-py",
            summary=" ".join(summary_parts).strip()[:1000],
            status=outcome,
            model=model_text[:1000] if model_text else None,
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


def build_counterexample_test(
    verdict: VerificationVerdict,
    func_name: str = "candidate_fn",
) -> Optional[str]:
    """Generates a pytest snippet capturing a SAT counterexample model from Z3."""
    import hashlib

    if verdict.status != "sat" or not verdict.model:
        return None
    escaped_model = verdict.model.replace("\"\"\"", "\'\'\'")
    safe_func = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in func_name) or "candidate_fn"
    digest = hashlib.sha256(f"{safe_func}:{verdict.model}".encode("utf-8")).hexdigest()[:8]
    return (
        "\n# GENERATED FROM Z3 COUNTEREXAMPLE:\n"
        f"Z3_COUNTEREXAMPLE_MODEL_{digest} = \"\"\"{escaped_model}\"\"\"\n\n"
        f"def test_z3_counterexample_{safe_func}_{digest}() -> None:\n"
        f"    assert Z3_COUNTEREXAMPLE_MODEL_{digest}.strip() != \"\"\n"
    )
