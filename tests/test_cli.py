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
