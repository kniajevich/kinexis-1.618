from __future__ import annotations
import subprocess
import time
import pytest

from src.kinexis_core.loop import ToolRunner
from src.kinexis_core.packing import PackedTernaryMatrix, unpack_ternary_matrix
from src.kinexis_core.state import LinearStateCore
from src.kinexis_core.ternary import ternary_matvec


def test_ternary_matvec_non_finite() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        ternary_matvec([[1, 0, -1]], 1.0, [1.0, float("nan"), 2.0])

    with pytest.raises(ValueError, match="non-finite"):
        ternary_matvec([[1, 0]], 1.0, [float("inf"), 0.0])


def test_ternary_matvec_jagged_matrix() -> None:
    with pytest.raises(ValueError, match="Dimension mismatch"):
        ternary_matvec([[1, 0], [1]], 1.0, [1.0, 2.0])


def test_unpack_invalid_trit_bits() -> None:
    packed = PackedTernaryMatrix(rows=1, cols=1, scale=1.0, data=bytes([0b00000011]))
    with pytest.raises(ValueError):
        unpack_ternary_matrix(packed)


def test_tool_runner_timeout_process_cleanup(monkeypatch) -> None:
    import shutil

    monkeypatch.setattr(shutil, "which", lambda _cmd: "/usr/bin/python3")
    runner = ToolRunner()
    t0 = time.monotonic()
    ok, _out = runner.run(
        "pytest",
        args=["-c", "import subprocess, time; subprocess.Popen(['sleep', '10']); time.sleep(10)"],
        timeout_sec=0.2,
    )
    elapsed = time.monotonic() - t0
    assert ok is False
    assert elapsed < 2.5


def test_linear_state_core_independence_with_reset() -> None:
    core = LinearStateCore(dim=2, use_ttt=True)
    y1 = core.step([0.8, -0.4])
    y_dirty = core.step([0.8, -0.4])
    assert y1 != y_dirty

    core.reset_state()
    y2 = core.step([0.8, -0.4])
    assert y1 == y2


def test_ternary_matvec_non_finite_scale() -> None:
    with pytest.raises(ValueError, match="scale"):
        ternary_matvec([[1, 0]], float("nan"), [1.0, 2.0])


def test_z3_semantic_modes_and_cli_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    from kinexis_core.verifier import _evaluate_outcome, _parse_cli_outcome, check_z3_smt2

    assert _evaluate_outcome("unsat", expected_status=None, mode="invariant") is True
    assert _evaluate_outcome("sat", expected_status=None, mode="invariant") is False
    assert _evaluate_outcome("sat", expected_status=None, mode="satisfiable") is True

    status, model = _parse_cli_outcome("sat\n((x 42))")
    assert status == "sat"
    assert model == "((x 42))"

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/z3" if name == "z3" else None)

    class _FakeProc:
        returncode = 0
        stdout = "unsat\n"
        stderr = ""

    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: _FakeProc())
    verdict = check_z3_smt2("(check-sat)", mode="invariant")
    assert verdict.passed is True
    assert verdict.status == "unsat"


def test_tool_runner_timeout_bounded_communicate(monkeypatch: pytest.MonkeyPatch) -> None:
    from kinexis_core.loop import ToolRunner

    killed_pgids: list[int] = []
    comm_calls: list[Optional[float]] = []

    class _FakeProc:
        pid = 4242
        returncode = 0

        def communicate(self, timeout: Optional[float] = None):
            comm_calls.append(timeout)
            if timeout is not None and timeout < 0.5:
                raise subprocess.TimeoutExpired(cmd="pytest", timeout=timeout)
            return "", ""

        def kill(self) -> None:
            pass

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/pytest")
    monkeypatch.setattr("subprocess.Popen", lambda *args, **kwargs: _FakeProc())
    monkeypatch.setattr("os.getpgid", lambda pid: 777)
    monkeypatch.setattr("os.killpg", lambda pgid, sig: killed_pgids.append(pgid))

    runner = ToolRunner()
    ok, out = runner.run("pytest", timeout_sec=0.01)
    assert ok is False
    assert "timed out" in out
    assert killed_pgids == [777]
    assert 1.0 in comm_calls


def test_strict_network_isolation_raises_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    from kinexis_core.code_guard import _wrap_net_isolation

    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="Network isolation requested"):
        _wrap_net_isolation(["pytest"], isolate_network=True, strict_isolation=True)


def test_build_counterexample_test_from_sat_verdict() -> None:
    from kinexis_core.verifier import VerificationVerdict, build_counterexample_test

    verdict = VerificationVerdict(passed=False, checker="z3-cli", summary="sat", status="sat", model="((x (- 1)))")
    snippet = build_counterexample_test(verdict, func_name="solve")
    assert snippet is not None
    assert "test_z3_counterexample_solve_" in snippet
    assert "((x (- 1)))" in snippet


def test_sandbox_max_mem_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from kinexis_core.code_guard import _resolve_max_mem_mb

    monkeypatch.setenv("KINEXIS_SANDBOX_MAX_MEM_MB", "1024")
    assert _resolve_max_mem_mb(512) == 1024

    monkeypatch.setenv("KINEXIS_SANDBOX_MAX_MEM_MB", "invalid")
    assert _resolve_max_mem_mb(512) == 512
