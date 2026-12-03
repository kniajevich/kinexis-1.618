"""Sandboxed verification of generated Python code and tests using pytest/ruff."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

try:
    import resource
except ImportError:  # pragma: no cover
    resource = None  # type: ignore


@dataclass
class CodeCheckReport:
    passed: bool
    pytest_output: str
    lint_output: Optional[str] = None


def _build_restricted_env() -> Dict[str, str]:
    blocked_prefixes = ("AWS_", "AZURE_", "GCP_", "GOOGLE_", "CF_", "CLOUDFLARE_", "OPENAI_", "ANTHROPIC_", "HF_")
    blocked_exact = {"GITHUB_TOKEN", "KINEXIS_LLM_API_KEY", "API_KEY", "SECRET_KEY"}
    clean: Dict[str, str] = {}
    for key, val in os.environ.items():
        upper = key.upper()
        if upper in blocked_exact or any(upper.startswith(p) for p in blocked_prefixes):
            continue
        clean[key] = val
    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    clean["PYTHONUNBUFFERED"] = "1"
    return clean


def _resolve_max_mem_mb(max_mem_mb: int) -> int:
    raw = os.environ.get("KINEXIS_SANDBOX_MAX_MEM_MB")
    if raw is not None:
        try:
            parsed = int(raw.strip())
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return max_mem_mb


def _preexec_limits(timeout_sec: float, max_mem_mb: int = 512):
    def _apply() -> None:
        if resource is None:
            return
        cpu_limit = max(1, int(timeout_sec) + 1)
        if hasattr(resource, "RLIMIT_CPU"):
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
            except (ValueError, OSError):
                pass
        if hasattr(resource, "RLIMIT_AS") and max_mem_mb > 0:
            mem_bytes = max_mem_mb * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass

        if hasattr(resource, "RLIMIT_NPROC"):
            try:
                resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
            except (ValueError, OSError):
                pass

    return _apply


def _wrap_net_isolation(
    cmd: list[str],
    isolate_network: bool,
    strict_isolation: bool = False,
) -> list[str]:
    if not isolate_network:
        return cmd
    unshare_bin = shutil.which("unshare") if os.name == "posix" else None
    if unshare_bin:
        probe = subprocess.run(
            [unshare_bin, "-n", "--", "true"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if probe.returncode == 0:
            return [unshare_bin, "-n", "--", *cmd]
    if strict_isolation:
        raise RuntimeError("Network isolation requested but unavailable")
    return cmd


def verify_python_snippet(
    module_code: str,
    test_code: str,
    timeout_sec: float = 8.0,
    run_ruff: bool = True,
    max_mem_mb: int = 512,
    isolate_network: bool = False,
    strict_isolation: bool = False,
) -> CodeCheckReport:
    """Writes candidate module and pytest suite to a temp dir and executes checks."""
    pytest_bin = shutil.which("pytest")
    if not pytest_bin:
        return CodeCheckReport(passed=False, pytest_output="pytest not found in PATH")

    restricted_env = _build_restricted_env()
    effective_mem_mb = _resolve_max_mem_mb(max_mem_mb)
    preexec = _preexec_limits(timeout_sec=timeout_sec, max_mem_mb=effective_mem_mb) if os.name == "posix" else None

    with tempfile.TemporaryDirectory(prefix="kinexis_guard_") as tmp_dir:
        root = Path(tmp_dir)
        (root / "candidate_mod.py").write_text(module_code, encoding="utf-8")
        (root / "test_candidate.py").write_text(test_code, encoding="utf-8")

        lint_out: Optional[str] = None
        ruff_bin = shutil.which("ruff") if run_ruff else None
        if run_ruff and ruff_bin:
            try:
                lint_proc = subprocess.run(
                    [ruff_bin, "check", str(root)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    env=restricted_env,
                    preexec_fn=preexec,
                    check=False,
                )
                lint_out = (lint_proc.stdout + "\n" + lint_proc.stderr).strip()[:1500]
            except (OSError, subprocess.TimeoutExpired) as exc:
                lint_out = f"ruff check error: {exc}"[:1500]

        try:
            proc = subprocess.run(
                _wrap_net_isolation([pytest_bin, "-q", str(root / "test_candidate.py")], isolate_network=isolate_network, strict_isolation=strict_isolation),
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=restricted_env,
                preexec_fn=preexec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return CodeCheckReport(
                passed=False,
                pytest_output=f"pytest timed out after {timeout_sec}s",
                lint_output=lint_out,
            )
        except OSError as exc:
            return CodeCheckReport(
                passed=False,
                pytest_output=f"pytest execution error: {exc}",
                lint_output=lint_out,
            )

        combined = (proc.stdout + "\n" + proc.stderr).strip()[:2000]
        return CodeCheckReport(
            passed=(proc.returncode == 0),
            pytest_output=combined,
            lint_output=lint_out,
        )
