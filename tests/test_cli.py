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
