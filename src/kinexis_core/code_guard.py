"""Temporary-sandbox verification of generated Python code and tests using pytest/ruff."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class CodeCheckReport:
    passed: bool
    pytest_output: str
    lint_output: Optional[str] = None


def verify_python_snippet(
    module_code: str,
    test_code: str,
    timeout_sec: float = 8.0,
    run_ruff: bool = True,
) -> CodeCheckReport:
    """Writes candidate module and pytest suite to a temp dir and executes checks."""
    pytest_bin = shutil.which("pytest")
    if not pytest_bin:
        return CodeCheckReport(passed=False, pytest_output="pytest not found in PATH")

    with tempfile.TemporaryDirectory(prefix="kinexis_guard_") as tmp_dir:
        root = Path(tmp_dir)
        (root / "candidate_mod.py").write_text(module_code, encoding="utf-8")
        (root / "test_candidate.py").write_text(test_code, encoding="utf-8")

        lint_out: Optional[str] = None
        if run_ruff and shutil.which("ruff"):
            lint_proc = subprocess.run(
                [shutil.which("ruff") or "ruff", "check", str(root)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            lint_out = (lint_proc.stdout + "\n" + lint_proc.stderr).strip()[:1500]

        try:
            proc = subprocess.run(
                [pytest_bin, "-q", str(root / "test_candidate.py")],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return CodeCheckReport(
                passed=False,
                pytest_output=f"pytest timed out after {timeout_sec}s",
                lint_output=lint_out,
            )

        combined = (proc.stdout + "\n" + proc.stderr).strip()[:2000]
        return CodeCheckReport(
            passed=(proc.returncode == 0),
            pytest_output=combined,
            lint_output=lint_out,
        )
