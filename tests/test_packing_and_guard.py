"""Tests for packed ternary matrices and live code verification guard."""

from src.kinexis_core.code_guard import verify_python_snippet
from src.kinexis_core.packing import pack_ternary_matrix, unpack_ternary_matrix


def test_pack_and_unpack_roundtrip() -> None:
    mat = [
        [1, 0, -1, 1],
        [-1, -1, 0, 1],
        [0, 1, -1, 0],
    ]
    packed = pack_ternary_matrix(mat, scale=0.5)
    assert packed.packed_bytes == 3
    assert packed.fp32_equivalent_bytes == 48
    assert packed.compression_vs_fp32 == 16.0
    assert unpack_ternary_matrix(packed) == mat


def test_verify_python_snippet_passes_valid_code() -> None:
    mod = "def add_nums(a: int, b: int) -> int:\n    return a + b\n"
    tests = "from candidate_mod import add_nums\n\ndef test_add() -> None:\n    assert add_nums(2, 3) == 5\n"
    report = verify_python_snippet(mod, tests, run_ruff=False)
    assert report.passed


def test_verify_python_snippet_rejects_syntax_error() -> None:
    rep = verify_python_snippet('def broken(:\n    return 1\n', 'from candidate_mod import broken\ndef test_ok():\n    assert broken() == 1\n')
    assert rep.passed is False


def test_restricted_env_strips_secrets(monkeypatch) -> None:
    from src.kinexis_core.code_guard import _build_restricted_env
    monkeypatch.setenv('GITHUB_TOKEN', 'secret_val')
    monkeypatch.setenv('OPENAI_API_KEY', 'secret_key')
    env = _build_restricted_env()
    assert 'GITHUB_TOKEN' not in env
    assert 'OPENAI_API_KEY' not in env
    assert env.get('PYTHONDONTWRITEBYTECODE') == '1'


def test_kinexis_report_markdown_and_small_dims() -> None:
    from src.kinexis_core.report import build_kinexis_report
    rep = build_kinexis_report(seq_len=1, dim=1)
    md = rep.to_markdown()
    assert 'Kinexis 1.618 Benchmark Report' in md
    assert 'T=1, D=1' in md


def test_golden_maximize_degenerate_and_empty_candidates() -> None:
    from src.kinexis_core.experiments import evaluate_verification_gain
    from src.kinexis_core.golden_search import golden_section_maximize
    g = golden_section_maximize(lambda x: -(x - 0.5) ** 2, low=0.5, high=0.5, tol=1e-4, max_iters=10)
    assert abs(g.best_x - 0.5) < 1e-6
    assert abs(g.best_value - 0.0) < 1e-6
    vg = evaluate_verification_gain([], lambda _x: True, lambda _x: True)
    assert vg.total_candidates == 0
    assert vg.raw_pass_rate == 0.0
    assert vg.verified_pass_rate == 0.0
    assert vg.rejected_count == 0


def test_state_and_latent_loop_validation() -> None:
    import pytest
    from src.kinexis_core.state import LinearStateCore, run_latent_loop
    core = LinearStateCore(dim=2)
    with pytest.raises(ValueError):
        core.step([0.1, 0.2], decay_raw=[0.0])
    with pytest.raises(ValueError):
        run_latent_loop([0.0], lambda z, _it: z, max_iters=0)
    with pytest.raises(ValueError):
        run_latent_loop([0.0], lambda z, _it: z, tol=-1e-3)


def test_tool_runner_handles_oserror(monkeypatch) -> None:
    import subprocess
    from src.kinexis_core.loop import ToolRunner
    monkeypatch.setattr('shutil.which', lambda _t: '/usr/bin/fake_tool')
    monkeypatch.setattr(ToolRunner, 'ALLOWED_TOOLS', {'fake_tool'})
    def _boom(*_a, **_kw):
        raise OSError('permission denied')
    monkeypatch.setattr(subprocess, 'Popen', _boom)
    runner = ToolRunner()
    ok, out = runner.run('fake_tool')
    assert ok is False
    assert 'permission denied' in out


def test_top_level_package_lazy_exports() -> None:
    import pytest
    import kinexis_core
    assert callable(kinexis_core.check_z3_smt2)
    assert callable(kinexis_core.build_kinexis_report)
    assert callable(kinexis_core.pack_ternary_matrix)
    with pytest.raises(AttributeError):
        _ = kinexis_core.nonexistent_symbol_xyz


def test_local_text_index_search_and_budget() -> None:
    from src.kinexis_core.memory_store import LocalTextIndex
    idx = LocalTextIndex()
    idx.add_document('d1', 'Ternary quantization and Z3 formal verification', tags=['z3', 'ternary'])
    idx.add_document('d2', 'Latent loop convergence with golden ratio step', tags=['latent'])
    assert idx.search('ternary', top_k=0) == []
    assert idx.search('ternary', top_k=-1) == []
    hits = idx.search('ternary z3', top_k=2)
    assert hits and hits[0][0] == 'd1'
    compressed = idx.retrieve_compressed('ternary z3', max_chars=45, top_k=2)
    assert len(compressed) <= 45


def test_pipeline_runs_tool_checks_once() -> None:
    from src.kinexis_core.loop import ToolRunner
    from src.kinexis_core.pipeline import KinexisPipeline
    from src.kinexis_core.state import LinearStateCore
    calls = []
    runner = ToolRunner()
    runner.custom_handlers['echo_chk'] = lambda args: (calls.append(args) or True, 'ok')
    pipe = KinexisPipeline(state_core=LinearStateCore(dim=4), runner=runner)
    res = pipe.run(
        query='q',
        latent_seed=[0.1] * pipe.state_core.dim,
        latent_step_fn=lambda z, _it: [v * 0.5 for v in z],
        token_scorer_fn=lambda toks, _step, _pos: (toks[0], 1.0),
        max_latent_iters=2,
        tool_checks=[('echo_chk', ['--check'])],
    )
    assert len(calls) == 1
    assert res.verification['echo_chk'].passed is True


def test_snapshot_roundtrip_and_decoder(tmp_path) -> None:
    import json
    import struct
    import pytest
    from src.kinexis_core.decoder import BlockDiffusionDecoder
    from src.kinexis_core.memory_store import LocalTextIndex
    from src.kinexis_core.packing import pack_ternary_matrix
    from src.kinexis_core.snapshot import MAGIC, load_snapshot, save_snapshot
    from src.kinexis_core.state import LinearStateCore

    packed = pack_ternary_matrix([[1, -1, 0], [1, 0, -1]], scale=0.5)
    core = LinearStateCore(dim=3, use_ttt=False)
    core.state = [0.25, -0.5, 0.75]
    idx = LocalTextIndex()
    idx.add_document('m1', 'Golden ratio convergence in latent loops', tags=['phi'])

    snap_file = tmp_path / 'state.knx'
    n_bytes = save_snapshot(snap_file, packed, core, index=idx)
    assert n_bytes > 12

    p2, c2, idx2 = load_snapshot(snap_file)
    assert (p2.rows, p2.cols) == (2, 3)
    assert c2.state == [0.25, -0.5, 0.75]
    assert idx2.search('phi', top_k=1)[0][0] == 'm1'

    bad_meta = json.dumps({'rows': 2, 'cols': 3, 'scale': 1.0, 'state_dim': 3, 'use_ttt': False, 'state': [0.1, 0.2], 'docs': []}).encode('utf-8')
    bad_file = tmp_path / 'bad_state.knx'
    bad_file.write_bytes(MAGIC + struct.pack('<II', len(bad_meta), len(packed.data)) + bad_meta + packed.data)
    with pytest.raises(ValueError, match='state length'):
        load_snapshot(bad_file)

    dec = BlockDiffusionDecoder(block_size=4, max_passes=4, confidence_threshold=0.9)
    out = dec.decode_block(['ctx'], lambda _view, pass_idx, slot: (f't{slot}', 0.95 if pass_idx >= 1 else 0.1))
    assert out.passes == 1
    assert out.tokens == ['t0', 't1', 't2', 't3']
    assert BlockDiffusionDecoder(block_size=0).decode_block(['ctx'], lambda _v, _p, _s: ('x', 1.0)).passes == 0


def test_state_core_rejects_non_finite_and_runner_filters_env(monkeypatch, tmp_path) -> None:
    import math
    import os
    import pytest
    from src.kinexis_core.loop import ToolRunner
    from src.kinexis_core.state import LinearStateCore

    core = LinearStateCore(dim=2, use_ttt=True)
    with pytest.raises(ValueError, match='finite values'):
        core.step([math.nan, 0.1])
    with pytest.raises(ValueError, match='decay_raw'):
        core.step([0.1, 0.2], decay_raw=[0.0, math.inf])

    script = tmp_path / 'fake_pytest'
    out_file = tmp_path / 'secret_seen.txt'
    script.write_text(
        '#!/usr/bin/env python3\n'
        'import os, pathlib, sys\n'
        f'pathlib.Path({str(out_file)!r}).write_text(os.environ.get("SECRET_TOKEN", "<missing>"))\n'
        'sys.exit(0)\n',
        encoding='utf-8',
    )
    script.chmod(0o755)
    import shutil
    monkeypatch.setenv('SECRET_TOKEN', 'super-secret-value')
    monkeypatch.setattr(shutil, 'which', lambda _name: str(script))
    ok, out = ToolRunner().run('pytest', args=[])
    assert ok is True, out
    assert out_file.read_text(encoding='utf-8') == '<missing>'


def test_cli_repair_invalid_timeout_fallback(monkeypatch, tmp_path) -> None:
    from src.kinexis_core.cli import run_cli
    prompt_f = tmp_path / 'prompt.txt'
    tests_f = tmp_path / 'test_sol.py'
    prompt_f.write_text('Return x unchanged', encoding='utf-8')
    tests_f.write_text('from solution import solution\ndef test_ok():\n    assert solution(3) == 3\n', encoding='utf-8')
    monkeypatch.setenv('KINEXIS_LLM_URL', '')
    monkeypatch.setenv('KINEXIS_LLM_TIMEOUT', 'not-a-number')
    rc = run_cli(['repair', '--prompt-file', str(prompt_f), '--tests-file', str(tests_f), '--max-attempts', '1'])
    assert rc in (0, 1)


def test_verify_python_snippet_handles_oserror(monkeypatch) -> None:
    import subprocess
    from src.kinexis_core.code_guard import verify_python_snippet

    def _boom(*_args, **_kwargs):
        raise OSError('exec format error')

    monkeypatch.setattr(subprocess, 'Popen', _boom)
    rep = verify_python_snippet('def f(x): return x', 'def test_f(): assert True', run_ruff=False)
    assert rep.passed is False
    assert 'execution error' in rep.pytest_output


def test_benchmark_preserves_external_tracemalloc_and_report_md() -> None:
    import tracemalloc
    from src.kinexis_core.benchmark import measure_core_prototype
    from src.kinexis_core.report import build_kinexis_report

    tracemalloc.start()
    try:
        weights = [[1.0, -1.0], [0.0, 0.5]]
        x = [0.5, -0.5]
        out_vec, rep = measure_core_prototype(weights, x, lambda z, _it: [v * 0.1 for v in z], max_latent_iters=3)
        assert len(out_vec) == 2
        assert rep.elapsed_ms >= 0.0
        assert rep.peak_mem_kb >= 0.0
        assert tracemalloc.is_tracing()
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()

    md = build_kinexis_report(seq_len=16, dim=4).to_markdown()
    assert 'Kinexis 1.618 Benchmark Report' in md


def test_ternary_and_golden_search_edge_guards() -> None:
    import math
    import pytest
    from src.kinexis_core.golden_search import golden_section_maximize, golden_section_minimize
    from src.kinexis_core.ternary import quantize_ternary_matrix, ternary_matvec

    with pytest.raises(ValueError, match='deadzone'):
        quantize_ternary_matrix([[1.0, 0.0]], deadzone=-0.1)
    with pytest.raises(ValueError, match='finite values'):
        quantize_ternary_matrix([[math.nan, 0.0]])

    q_w, scale = quantize_ternary_matrix([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]], deadzone=0.25)
    y, stats = ternary_matvec(q_w, scale, [1.0, 2.0, 3.0])
    assert len(y) == 2
    assert stats.mul_ops == 2

    with pytest.raises(ValueError, match='bounds must be finite'):
        golden_section_minimize(lambda x: x * x, -math.inf, 1.0)
    max_res = golden_section_maximize(lambda x: -((x - 0.5) ** 2), 0.0, 1.0, tol=1e-4, max_iters=40)
    assert abs(max_res.best_x - 0.5) < 0.02


def test_packing_roundtrip_and_truncated_guard() -> None:
    import pytest
    from src.kinexis_core.experiments import compare_sequence_scaling, evaluate_verification_gain
    from src.kinexis_core.packing import PackedTernaryMatrix, pack_ternary_matrix, unpack_ternary_matrix

    mat = [[1, -1, 0], [0, 1, -1], [-1, 0, 1], [1, 1, 0]]
    packed = pack_ternary_matrix(mat, scale=0.5)
    assert packed.packed_bytes == 3
    assert packed.fp32_equivalent_bytes == 48
    assert packed.compression_vs_fp32 == 16.0
    assert unpack_ternary_matrix(packed) == mat

    short_packed = PackedTernaryMatrix(rows=2, cols=3, scale=1.0, data=b'\x00')
    with pytest.raises(ValueError, match='truncated'):
        unpack_ternary_matrix(short_packed)

    sc = compare_sequence_scaling(seq_len=8, dim=4)
    assert sc.linear_ops == 32
    assert sc.quadratic_ops == 512

    vg = evaluate_verification_gain([1, 2, 3, 4], lambda x: x % 2 == 0, lambda x: x % 2 == 0)
    assert vg.verified_pass_rate == 1.0
    assert vg.rejected_count == 2


def test_top_level_lazy_exports() -> None:
    import src.kinexis_core as kc
    assert hasattr(kc, 'save_snapshot')
    assert hasattr(kc, 'load_snapshot')
    assert hasattr(kc, 'LinearStateCore')
    assert hasattr(kc, 'KinexisPipeline')


def test_snapshot_roundtrip_and_corrupt_metadata(tmp_path) -> None:
    import struct
    import pytest
    from src.kinexis_core.memory_store import LocalTextIndex
    from src.kinexis_core.packing import pack_ternary_matrix
    from src.kinexis_core.snapshot import MAGIC, load_snapshot, save_snapshot
    from src.kinexis_core.state import LinearStateCore

    packed = pack_ternary_matrix([[1, 0, -1], [0, 1, 0]], scale=0.5)
    core = LinearStateCore(dim=3, use_ttt=True)
    core.step([0.1, 0.2, 0.3])
    idx = LocalTextIndex()
    idx.add_document('d1', 'golden ratio ternary state', tags=['kinexis'])

    snap_file = tmp_path / 'state.knx1'
    n_bytes = save_snapshot(snap_file, packed, core, index=idx)
    assert n_bytes > 12

    restored_p, restored_c, restored_idx = load_snapshot(snap_file)
    assert restored_p.rows == 2 and restored_p.cols == 3
    assert restored_c.dim == 3 and restored_c.use_ttt is True
    assert len(restored_idx.search('golden', top_k=2)) == 1

    bad_meta = b'{not json'
    bad_file = tmp_path / 'bad.knx1'
    bad_file.write_bytes(MAGIC + struct.pack('<II', len(bad_meta), 0) + bad_meta)
    with pytest.raises(ValueError, match='corrupted Kinexis snapshot metadata'):
        load_snapshot(bad_file)


def test_orchestrator_step_budget_and_tool_runner() -> None:
    import shutil
    from src.kinexis_core.loop import BudgetConfig, Orchestrator, ToolRunner

    runner = ToolRunner()
    ok, msg = runner.run('nonexistent_kinexis_tool_xyz', args=['--version'], timeout_sec=1.0)
    assert ok is False
    assert 'tool not allowed' in msg

    allowed_attr = getattr(runner, 'allowed_tools', None) or getattr(ToolRunner, 'ALLOWED_TOOLS', ())
    available_tool = next((t for t in allowed_attr if shutil.which(t)), None)
    assert available_tool is not None

    orch = Orchestrator(budget=BudgetConfig(max_steps=2, timeout_sec=10.0), runner=runner)
    plan = [(available_tool, ['--version']), (available_tool, ['--version']), (available_tool, ['--version'])]
    ans, hist = orch.run_plan(plan, finalize_fn=lambda h: f'steps={len(h)}')
    assert ans == 'steps=2'
    assert len(hist) == 2
    assert all(isinstance(step.elapsed_sec, float) and step.elapsed_sec >= 0.0 for step in hist)

def test_cli_repair_nonfinite_timeout_fallback(tmp_path, monkeypatch, capsys) -> None:
    import json
    import sys
    import urllib.request
    from src.kinexis_core.cli import run_cli

    task_file = tmp_path / 'task.txt'
    test_file = tmp_path / 'test_sol.py'
    task_file.write_text('Return x unchanged', encoding='utf-8')
    test_file.write_text(
        'import importlib.util\n'
        'from pathlib import Path\n'
        '_here = Path(__file__).resolve().parent\n'
        '_cand_files = [p for p in _here.glob("*.py") if not p.name.startswith("test_") and not p.name.startswith("conftest")]\n'
        'assert _cand_files, f"No candidate module in {list(_here.iterdir())}"\n'
        '_spec = importlib.util.spec_from_file_location("candidate_mod", _cand_files[0])\n'
        '_mod = importlib.util.module_from_spec(_spec)\n'
        '_spec.loader.exec_module(_mod)\n'
        'def test_ok(): assert _mod.solution(3) == 3\n',
        encoding='utf-8',
    )

    seen_timeouts = []
    class _DummyResp:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self):
            body = {'choices': [{'message': {'content': 'def solution(x):\n    return x\n'}}]}
            return json.dumps(body).encode('utf-8')

    def _fake_urlopen(req, timeout=None):
        seen_timeouts.append(timeout)
        return _DummyResp()

    monkeypatch.setenv('KINEXIS_LLM_URL', 'http://127.0.0.1:9/v1/chat/completions')
    monkeypatch.setenv('KINEXIS_LLM_TIMEOUT', 'nan')
    monkeypatch.setattr(urllib.request, 'urlopen', _fake_urlopen)
    monkeypatch.setattr(sys, 'argv', ['kinexis', 'repair', '--prompt-file', str(task_file), '--tests-file', str(test_file), '--json'])

    rc = run_cli()
    assert rc == 0
    assert seen_timeouts == [60.0]
    out = json.loads(capsys.readouterr().out)
    assert out['passed'] is True
