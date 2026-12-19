from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from kinexis_core.code_guard import CodeCheckReport, verify_python_snippet
from kinexis_core.verifier import VerificationVerdict, build_counterexample_test

GeneratorFn = Callable[[List[Dict[str, str]]], str]


@dataclass
class AttemptRecord:
    attempt: int
    code: str
    valid_syntax: bool
    syntax_error: Optional[str] = None
    report: Optional[CodeCheckReport] = None


@dataclass
class RepairResult:
    passed: bool
    attempts_used: int
    final_code: str
    history: List[AttemptRecord] = field(default_factory=list)
    last_feedback: Optional[str] = None


def extract_python_code(raw: str, prefer_single_func: bool = False) -> str:
    text = (raw or '').strip()
    if not text:
        return ''
    fence = re.search(r'```(?:python)?\s*\n(.*?)```', text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    else:
        idx = text.find('def ')
        if idx != -1:
            text = text[idx:].strip()
    if prefer_single_func and 'def ' in text:
        src_lines, out, started = text.splitlines(), [], False
        for line in src_lines:
            s = line.strip()
            if s.startswith('def '):
                if started:
                    break
                started = True
                out.append(line)
            elif started and (s == '' or line.startswith((' ', '\t', '#'))):
                out.append(line)
            elif started:
                break
        if out:
            return '\n'.join(out).strip() + '\n'
    return (text + '\n') if text else ''


def check_syntax(code: str) -> tuple[bool, Optional[str]]:
    if not code.strip():
        return False, 'Empty code snippet'
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as exc:
        return False, f'SyntaxError: {exc}'


def run_repair_loop(
    task_prompt: str,
    test_code: str,
    generate_fn: GeneratorFn,
    max_attempts: int = 3,
    timeout_sec: float = 8.0,
    run_ruff: bool = False,
    prefer_single_func: bool = True,
    z3_verdict: Optional[VerificationVerdict] = None,
) -> RepairResult:
    messages: List[Dict[str, str]] = [{'role': 'user', 'content': task_prompt}]
    history: List[AttemptRecord] = []
    last_code = ''

    effective_test_code = test_code
    if z3_verdict is not None:
        ce_test = build_counterexample_test(z3_verdict)
        if ce_test:
            effective_test_code = effective_test_code + ce_test

    for attempt in range(1, max(1, max_attempts) + 1):
        raw = generate_fn(messages)
        code = extract_python_code(raw, prefer_single_func=prefer_single_func)
        last_code = code
        ok_syn, syn_err = check_syntax(code)
        if not ok_syn:
            history.append(AttemptRecord(attempt, code, False, syn_err, None))
            messages.append({'role': 'assistant', 'content': code or raw})
            messages.append({'role': 'user', 'content': f'Fix syntax ({syn_err}). Return valid Python only.'})
            continue

        report = verify_python_snippet(code, test_code, timeout_sec=timeout_sec, run_ruff=run_ruff)
        history.append(AttemptRecord(attempt, code, True, None, report))
        if report.passed:
            return RepairResult(True, attempt, code, history)

        messages.append({'role': 'assistant', 'content': code})
        fail_msg = 'Tests failed:\n' + report.pytest_output + '\nFix the code.'
        messages.append({'role': 'user', 'content': fail_msg})

    last_fb = None
    if history:
        rec = history[-1]
        last_fb = rec.syntax_error if not rec.valid_syntax else (rec.report.pytest_output if rec.report else None)
    return RepairResult(False, len(history), last_code, history, last_fb)
