"""End-to-end pipeline connecting memory retrieval, linear/latent state, decoder, and verification."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .decoder import BlockDiffusionDecoder, DecodeResult
from .loop import BudgetConfig, Orchestrator, StepResult, ToolRunner
from .memory_store import LocalTextIndex
from .repair_loop import GeneratorFn, RepairResult, run_repair_loop
from .state import LatentLoopResult, LinearStateCore, run_latent_loop
from .verifier import VerificationVerdict, check_z3_smt2, run_verification_suite

PHI: float = (1.0 + math.sqrt(5.0)) / 2.0
INV_PHI: float = 1.0 / PHI  # ~0.6180339887


@dataclass
class PipelineResult:
    retrieved_context: str
    latent_result: LatentLoopResult
    decode_result: DecodeResult
    verification: Dict[str, VerificationVerdict] = field(default_factory=dict)
    step_history: List[StepResult] = field(default_factory=list)
    repair_result: Optional[RepairResult] = None


@dataclass
class KinexisPipeline:
    """Coordinates retrieval, latent reasoning, block decoding, and on-demand verification."""

    state_core: LinearStateCore
    decoder: BlockDiffusionDecoder = field(default_factory=BlockDiffusionDecoder)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    index: Optional[LocalTextIndex] = None
    runner: Optional[ToolRunner] = None
    use_phi_context_split: bool = True

    def _memory_char_budget(self) -> int:
        if not self.use_phi_context_split:
            return self.budget.max_context_chars // 2
        return max(64, int(self.budget.max_context_chars * INV_PHI))

    def run(
        self,
        query: str,
        latent_seed: List[float],
        latent_step_fn: Callable[[List[float], int], List[float]],
        token_scorer_fn: Callable[[Sequence[str], int, int], Tuple[str, float]],
        max_latent_iters: int = 8,
        smt2_query: Optional[str] = None,
        tool_checks: Optional[List[Tuple[str, List[str]]]] = None,
        code_task_prompt: Optional[str] = None,
        code_test_code: Optional[str] = None,
        code_generator_fn: Optional[GeneratorFn] = None,
        max_repair_attempts: int = 3,
        auto_reset: bool = True,
    ) -> PipelineResult:
        if auto_reset and hasattr(self.state_core, "reset_state"):
            self.state_core.reset_state()

        retrieved = ""
        if self.index is not None:
            retrieved = self.index.retrieve_compressed(query, max_chars=self._memory_char_budget())

        if len(latent_seed) == self.state_core.dim:
            self.state_core.step(latent_seed)

        latent_res = run_latent_loop(
            initial_latent=latent_seed,
            step_fn=latent_step_fn,
            max_iters=max_latent_iters,
        )

        prompt_ctx = [query] + ([retrieved] if retrieved else [])
        decode_res = self.decoder.decode_block(prompt_ctx, scorer_fn=token_scorer_fn)

        verdicts: Dict[str, VerificationVerdict] = {}
        history: List[StepResult] = []

        if smt2_query:
            verdicts["z3"] = check_z3_smt2(smt2_query, timeout_sec=min(5.0, self.budget.timeout_sec))

        if tool_checks:
            orch = Orchestrator(budget=self.budget, runner=self.runner or ToolRunner())
            _, history = orch.run_plan(tool_checks, finalize_fn=lambda h: f"steps={len(h)}")
            for step in history:
                verdicts[step.tool] = VerificationVerdict(
                    passed=step.ok,
                    checker=step.tool,
                    summary=step.output,
                    status="pass" if step.ok else "fail",
                )

        repair_res: Optional[RepairResult] = None
        if code_task_prompt and code_test_code and code_generator_fn is not None:
            repair_res = run_repair_loop(
                task_prompt=code_task_prompt,
                test_code=code_test_code,
                generate_fn=code_generator_fn,
                max_attempts=max_repair_attempts,
                timeout_sec=min(8.0, self.budget.timeout_sec),
                run_ruff=False,
            )

        return PipelineResult(
            retrieved_context=retrieved,
            latent_result=latent_res,
            decode_result=decode_res,
            verification=verdicts,
            step_history=history,
            repair_result=repair_res,
        )
