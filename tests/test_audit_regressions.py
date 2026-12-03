from __future__ import annotations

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
