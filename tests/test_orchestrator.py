"""Tests for the bounded orchestrator and tool runner."""

from src.kinexis_core.loop import BudgetConfig, Orchestrator, ToolRunner


def test_orchestrator_respects_step_budget() -> None:
    runner = ToolRunner(
        custom_handlers={
            "mock_check": lambda args: (True, f"checked:{','.join(args)}"),
        }
    )
    orch = Orchestrator(budget=BudgetConfig(max_steps=2, timeout_sec=5.0), runner=runner)
    plan = [
        ("mock_check", ["a"]),
        ("mock_check", ["b"]),
        ("mock_check", ["c"]),
    ]
    answer, steps = orch.run_plan(plan, finalize_fn=lambda h: f"done:{len(h)}")
    assert len(steps) == 2
    assert answer == "done:2"


def test_tool_runner_blocks_unknown_tool() -> None:
    runner = ToolRunner()
    ok, msg = runner.run("rm_rf_fake")
    assert not ok
    assert "not allowed" in msg
