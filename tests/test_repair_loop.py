from kinexis_core.repair_loop import extract_python_code, run_repair_loop


def test_extract_clean():
    raw = "Intro\n```python\ndef add_nums(a: int, b: int) -> int:\n    return a + b\n\nprint(1)\n```\nOutro"
    got = extract_python_code(raw, prefer_single_func=True)
    assert got.startswith("def add_nums(")
    assert "return a + b" in got
    assert "print(" not in got


def test_repair_after_failure():
    seq = iter([
        "def clamp(x: int) -> int:\n    return x",
        "def clamp(x: int) -> int:\n    return x if x > 0 else 0",
    ])
    tests = "from candidate_mod import clamp\ndef test_c():\n    assert clamp(-2) == 0\n    assert clamp(4) == 4\n"
    res = run_repair_loop("Write clamp", tests, lambda _m: next(seq), max_attempts=3, run_ruff=False)
    assert res.passed is True
    assert res.attempts_used == 2


def test_repair_loop_exhausts_attempts_with_feedback():
    seen_messages = []

    def _gen(msgs):
        seen_messages.append(msgs)
        return "def broken_fn(x):\n    return x - 1\n"

    test_code = "from candidate_mod import broken_fn\ndef test_b():\n    assert broken_fn(2) == 5\n"
    res = run_repair_loop(
        task_prompt="Return x + 3",
        test_code=test_code,
        generate_fn=_gen,
        max_attempts=2,
        run_ruff=False,
    )
    assert res.passed is False
    assert res.attempts_used == 2
    assert len(seen_messages) == 2
    assert any("assert broken_fn(2) == 5" in m.get("content", "") or "failed" in m.get("content", "").lower() for m in seen_messages[1])


def test_repair_loop_exposes_last_feedback() -> None:
    from src.kinexis_core.repair_loop import run_repair_loop
    res = run_repair_loop(
        task_prompt='Return 42',
        test_code='from candidate_mod import f\ndef test_f():\n    assert f() == 42\n',
        generate_fn=lambda _msgs: 'def f():\n    return 1\n',
        max_attempts=1,
        run_ruff=False,
    )
    assert res.passed is False
    assert res.last_feedback
