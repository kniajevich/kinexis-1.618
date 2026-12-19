"""Command-line interface for Kinexis 1.618 experiments and checks."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from .benchmark import measure_core_prototype
from .packing import pack_ternary_matrix
from .repair_loop import run_repair_loop
from .report import build_kinexis_report
from .ternary import quantize_ternary_matrix
from .verifier import check_z3_smt2


func_main: Optional[object] = None


def run_cli(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="kinexis", description="Kinexis 1.618 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    bench_p = sub.add_parser("bench", help="Run 1.58-bit + latent loop benchmark and byte packing stats")
    bench_p.add_argument("--dim", type=int, default=8, help="Vector dimension")
    bench_p.add_argument("--iters", type=int, default=12, help="Max latent iterations")
    bench_p.add_argument("--json", action="store_true", help="Print JSON output")

    report_p = sub.add_parser("report", help="Build combined metrics report")
    report_p.add_argument("--seq-len", type=int, default=64, help="Sequence length for scaling check")
    report_p.add_argument("--dim", type=int, default=8, help="Vector dimension")
    report_p.add_argument("--json", action="store_true", help="Print JSON output")

    z3_p = sub.add_parser("z3", help="Check an SMT-LIB2 string with Z3")
    z3_p.add_argument("--smt", type=str, required=True, help="SMT-LIB2 script")
    z3_p.add_argument("--timeout", type=float, default=5.0, help="Timeout in seconds")
    z3_p.add_argument("--expected-status", type=str, default=None, choices=["sat", "unsat"], help="Expected solver status")
    z3_p.add_argument("--json", action="store_true", help="Print JSON output")

    repair_p = sub.add_parser("repair", help="Run code repair loop against pytest tests")
    repair_p.add_argument("--prompt-file", type=str, required=True, help="Path to prompt text file")
    repair_p.add_argument("--tests-file", type=str, required=True, help="Path to pytest tests file")
    repair_p.add_argument("--max-attempts", type=int, default=3, help="Max repair attempts")
    repair_p.add_argument("--json", action="store_true", help="Print JSON output")

    args = parser.parse_args(argv)

    if args.command == "bench":
        dim = max(1, args.dim)
        weights = [
            [0.9 if (i + j) % 3 == 0 else (-0.8 if (i * 3 + j) % 5 == 0 else 0.02) for j in range(dim)]
            for i in range(dim)
        ]
        x = [((k % 5) - 2) * 0.25 for k in range(dim)]
        q_w, scale = quantize_ternary_matrix(weights)
        packed = pack_ternary_matrix(q_w, scale)
        _, report = measure_core_prototype(
            weights=weights,
            x=x,
            latent_step_fn=lambda z, _it: [v * 0.25 for v in z],
            max_latent_iters=max(1, args.iters),
        )
        payload = {
            "benchmark": asdict(report),
            "packed_bytes": packed.packed_bytes,
            "fp32_equivalent_bytes": packed.fp32_equivalent_bytes,
            "compression_vs_fp32": round(packed.compression_vs_fp32, 2),
        }
        print(json.dumps(payload, indent=2) if args.json else payload)
        return 0

    if args.command == "report":
        rep = build_kinexis_report(seq_len=args.seq_len, dim=args.dim)
        payload = rep.to_dict()
        print(json.dumps(payload, indent=2) if args.json else payload)
        return 0

    if args.command == "z3":
        if args.expected_status is not None:
            verdict = check_z3_smt2(args.smt, timeout_sec=args.timeout, expected_status=args.expected_status)
        else:
            verdict = check_z3_smt2(args.smt, timeout_sec=args.timeout)
        payload = asdict(verdict)
        print(json.dumps(payload, indent=2) if args.json else payload)
        return 0 if verdict.passed else 1

    if args.command == "repair":
        task_text = Path(args.prompt_file).read_text(encoding="utf-8")
        test_text = Path(args.tests_file).read_text(encoding="utf-8")
        llm_url = os.environ.get("KINEXIS_LLM_URL", "").strip()
        llm_model = os.environ.get("KINEXIS_LLM_MODEL", "qwen2.5-coder").strip()
        llm_key = os.environ.get("KINEXIS_LLM_API_KEY", "").strip()
        raw_timeout = os.environ.get("KINEXIS_LLM_TIMEOUT", "60.0").strip()
        try:
            llm_timeout = float(raw_timeout)
            if not math.isfinite(llm_timeout) or llm_timeout <= 0.0:
                llm_timeout = 60.0
        except ValueError:
            llm_timeout = 60.0

        def _gen(msgs):
            if not llm_url:
                return "def solution(x):\n    return x\n"
            req_body = json.dumps({
                "model": llm_model,
                "messages": msgs,
                "temperature": 0.0,
            }).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if llm_key:
                headers["Authorization"] = f"Bearer {llm_key}"
            req = urllib.request.Request(llm_url, data=req_body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=llm_timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]

        try:
            res = run_repair_loop(
                task_prompt=task_text,
                test_code=test_text,
                generate_fn=_gen,
                max_attempts=max(1, args.max_attempts),
                run_ruff=False,
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            err_payload = {"passed": False, "error": f"LLM generator failure: {exc}"}
            print(json.dumps(err_payload, indent=2) if args.json else err_payload, file=sys.stderr if not args.json else sys.stdout)
            return 2

        payload = {
            "passed": res.passed,
            "attempts_used": res.attempts_used,
            "final_code": res.final_code,
            "last_feedback": res.last_feedback,
        }
        print(json.dumps(payload, indent=2) if args.json else payload)
        return 0 if res.passed else 1

    return 1


func_main = run_cli


def main() -> None:
    assert callable(func_main)
    raise SystemExit(func_main())


if __name__ == "__main__":
    main()
