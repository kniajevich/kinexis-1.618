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
