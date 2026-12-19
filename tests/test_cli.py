"""Tests for Kinexis 1.618 CLI entry point."""

import json

from src.kinexis_core.cli import run_cli


def test_cli_bench_json(capsys) -> None:
    rc = run_cli(["bench", "--dim", "4", "--iters", "12", "--json"])
    assert rc == 0
    captured = capsys.readouterr().out
    data = json.loads(captured)
    assert data["packed_bytes"] == 4
    assert data["fp32_equivalent_bytes"] == 64
    assert data["compression_vs_fp32"] == 16.0
    assert data["benchmark"]["latent_converged"] is True


def test_cli_repair_command(tmp_path):
    p_file = tmp_path / 'prompt.txt'
    t_file = tmp_path / 'test_sol.py'
    p_file.write_text('Return x', encoding='utf-8')
    t_file.write_text('from candidate_mod import solution\ndef test_s():\n    assert solution(5) == 5\n', encoding='utf-8')
    code = run_cli(['repair', '--prompt-file', str(p_file), '--tests-file', str(t_file), '--json'])
    assert code == 0


def test_cli_repair_http_generator(tmp_path, monkeypatch):
    import io, json
    p_file = tmp_path / 'prompt.txt'
    t_file = tmp_path / 'test_add.py'
    p_file.write_text('Add two numbers', encoding='utf-8')
    t_file.write_text('from candidate_mod import add2\ndef test_a():\n    assert add2(2, 3) == 5\n', encoding='utf-8')
    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps({'choices': [{'message': {'content': 'def add2(a, b):\n    return a + b\n'}}]}).encode('utf-8')
    monkeypatch.setenv('KINEXIS_LLM_URL', 'http://localhost:8000/v1/chat/completions')
    monkeypatch.setattr('urllib.request.urlopen', lambda req, timeout=20.0: _Resp())
    rc = run_cli(['repair', '--prompt-file', str(p_file), '--tests-file', str(t_file), '--json'])
    assert rc == 0


def test_cli_repair_multi_turn_fix(tmp_path, monkeypatch):
    p_file = tmp_path / "prompt.txt"
    t_file = tmp_path / "test_clamp.py"
    p_file.write_text("Clamp x between lo and hi", encoding="utf-8")
    t_file.write_text(
        "from candidate_mod import clamp\n"
        "def test_c():\n"
        "    assert clamp(15, 0, 10) == 10\n"
        "    assert clamp(-5, 0, 10) == 0\n"
        "    assert clamp(4, 0, 10) == 4\n",
        encoding="utf-8",
    )
    replies = [
        "def clamp(x, lo, hi):\n    return min(x, hi)\n",
        "def clamp(x, lo, hi):\n    return max(lo, min(x, hi))\n",
    ]
    it = iter(replies)

    class _Resp:
        def __init__(self, txt):
            self._txt = txt
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": self._txt}}]}).encode("utf-8")

    monkeypatch.setenv("KINEXIS_LLM_URL", "http://localhost:8000/v1/chat/completions")
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=20.0: _Resp(next(it)))
    rc = run_cli(["repair", "--prompt-file", str(p_file), "--tests-file", str(t_file), "--max-attempts", "3", "--json"])
    assert rc == 0


def test_cli_repair_http_error_returns_2(tmp_path, monkeypatch, capsys):
    import urllib.error
    p_file = tmp_path / "prompt.txt"
    t_file = tmp_path / "test_x.py"
    p_file.write_text("Return x", encoding="utf-8")
    t_file.write_text("from candidate_mod import solution\ndef test_s():\n    assert solution(1) == 1\n", encoding="utf-8")

    def _boom(req, timeout=20.0):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setenv("KINEXIS_LLM_URL", "http://localhost:8000/v1/chat/completions")
    monkeypatch.setattr("urllib.request.urlopen", _boom)
    rc = run_cli(["repair", "--prompt-file", str(p_file), "--tests-file", str(t_file), "--json"])
    out = capsys.readouterr().out
    assert rc == 2
    assert '"passed": false' in out.lower()


def test_cli_z3_missing_binary_returns_nonzero(monkeypatch, capsys):
    from src.kinexis_core.verifier import VerificationVerdict

    monkeypatch.setattr(
        "src.kinexis_core.cli.check_z3_smt2",
        lambda smt, timeout_sec=5.0: VerificationVerdict(passed=False, checker="z3", summary="z3 not installed"),
    )
    rc = run_cli(["z3", "--smt", "(check-sat)", "--json"])
    out = capsys.readouterr().out
    assert rc == 1
    assert '"passed": false' in out.lower()


def test_cli_repair_json_includes_last_feedback(tmp_path, capsys) -> None:
    from src.kinexis_core.cli import run_cli
    p_file = tmp_path / 'prompt.txt'
    t_file = tmp_path / 'test_sol.py'
    p_file.write_text('Return 10', encoding='utf-8')
    t_file.write_text('from candidate_mod import solution\ndef test_s():\n    assert solution(1) == 10\n', encoding='utf-8')
    rc = run_cli(['repair', '--prompt-file', str(p_file), '--tests-file', str(t_file), '--max-attempts', '1', '--json'])
    assert rc == 1
    out = capsys.readouterr().out
    assert 'last_feedback' in out


def test_cli_z3_expected_status(monkeypatch, capsys) -> None:
    from src.kinexis_core.cli import run_cli
    from src.kinexis_core.verifier import VerificationVerdict
    seen = {}
    def _fake_z3(smt, timeout_sec=5.0, expected_status=None):
        seen['expected_status'] = expected_status
        return VerificationVerdict(passed=False, checker='z3-py', summary='sat', status='sat')
    monkeypatch.setattr('src.kinexis_core.cli.check_z3_smt2', _fake_z3)
    rc = run_cli(['z3', '--smt', '(check-sat)', '--expected-status', 'unsat', '--json'])
    assert rc == 1
    assert seen['expected_status'] == 'unsat'
    out = capsys.readouterr().out
    assert '"status": "sat"' in out
