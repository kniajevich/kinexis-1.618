"""Tests for combined Kinexis 1.618 report builder and CLI report command."""

import json

from src.kinexis_core.cli import run_cli
from src.kinexis_core.report import build_kinexis_report


def test_build_kinexis_report() -> None:
    rep = build_kinexis_report(seq_len=24, dim=8)
    data = rep.to_dict()
    assert data["compression_vs_fp32"] == 16.0
    assert data["scaling"]["linear_ops"] < data["scaling"]["quadratic_ops"]
    assert data["verification_gain"]["verified_pass_rate"] == 1.0


def test_cli_report_json(capsys) -> None:
    rc = run_cli(["report", "--seq-len", "16", "--dim", "4", "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["packed_bytes"] == 4
