"""Minimal bounded orchestration loop with external tool verification."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class BudgetConfig:
    max_steps: int = 5
    timeout_sec: float = 10.0
    max_context_chars: int = 8000


@dataclass
class StepResult:
    step: int
    tool: str
    ok: bool
    output: str
    elapsed_sec: float


class ToolRunner:
    """Runs external verification or lookup tools with strict timeout and availability checks."""

    ALLOWED_TOOLS = (
        "pytest",
        "gcc",
        "ruff",
        "shellcheck",
        "cppcheck",
        "z3",
        "ngspice",
    )

    def __init__(self, custom_handlers: Optional[Dict[str, Callable[[List[str]], tuple[bool, str]]]] = None) -> None:
        self.custom_handlers = custom_handlers or {}

    def run(self, tool: str, args: Optional[List[str]] = None, timeout_sec: float = 5.0) -> tuple[bool, str]:
        args = args or []
        if tool in self.custom_handlers:
            return self.custom_handlers[tool](args)

        if tool not in self.ALLOWED_TOOLS:
            return False, f"tool not allowed: {tool}"

        binary = shutil.which(tool)
        if not binary:
            return False, f"tool not installed: {tool}"

        env = {
            key: os.environ[key]
            for key in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL")
            if key in os.environ
        }
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(
                [binary, *args],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"tool timed out after {timeout_sec}s: {tool}"
        except OSError as exc:
            return False, f"tool execution error ({tool}): {exc}"

        combined = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, combined[:2000]


@dataclass
class Orchestrator:
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    runner: ToolRunner = field(default_factory=ToolRunner)

    def run_plan(
        self,
        plan: List[tuple[str, List[str]]],
        finalize_fn: Callable[[List[StepResult]], str],
    ) -> tuple[str, List[StepResult]]:
        start = time.monotonic()
        history: List[StepResult] = []

        for idx, (tool, args) in enumerate(plan, start=1):
            if idx > self.budget.max_steps:
                break
            elapsed_total = time.monotonic() - start
            if elapsed_total >= self.budget.timeout_sec:
                break

            remaining = max(0.1, min(5.0, self.budget.timeout_sec - elapsed_total))
            t0 = time.monotonic()
            ok, out = self.runner.run(tool, args=args, timeout_sec=remaining)
            dt = time.monotonic() - t0

            history.append(StepResult(step=idx, tool=tool, ok=ok, output=out, elapsed_sec=dt))

        final_answer = finalize_fn(history)
        return final_answer, history
