"""Tests for verification helpers and prototype benchmark metrics."""

from src.kinexis_core.benchmark import measure_core_prototype
from src.kinexis_core.verifier import check_z3_smt2, run_verification_suite


def test_benchmark_prototype_reports_metrics() -> None:
    weights = [
        [1.5, 0.01, -1.2, 0.02],
        [-0.8, 1.4, 0.0, 0.03],
        [0.01, -0.9, 1.1, 0.0],
    ]
    x = [0.5, -0.25, 1.0, 0.2]
    final_z, report = measure_core_prototype(
        weights=weights,
        x=x,
        latent_step_fn=lambda z, _it: [v * 0.25 for v in z],
        max_latent_iters=10,
    )
    assert len(final_z) == 3
    assert report.elapsed_ms >= 0.0
    assert report.peak_mem_kb > 0.0
    assert report.mul_ops == 3
    assert report.latent_converged


def test_check_z3_smt2_handles_missing_or_valid_z3() -> None:
    smt = "(declare-const x Int)\n(assert (> x 5))\n(assert (< x 10))\n(check-sat)\n"
    verdict = check_z3_smt2(smt)
    assert verdict.checker in ("z3-cli", "z3-py", "z3")
    if verdict.checker != "z3":
        assert verdict.passed is True


def test_run_verification_suite_missing_tool_is_safe() -> None:
    res = run_verification_suite([("ruff", ["--version"])])
    assert "ruff" in res
    assert isinstance(res["ruff"].passed, bool)


def test_check_z3_smt2_empty_query() -> None:
    res = check_z3_smt2('', timeout_sec=1.0)
    assert isinstance(res.passed, bool)
    assert res.checker == 'z3'


def test_check_z3_expected_status_mismatch() -> None:
    from src.kinexis_core.verifier import check_z3_smt2
    res = check_z3_smt2('(check-sat)', timeout_sec=1.0, expected_status='unsat')
    assert res.passed is False
