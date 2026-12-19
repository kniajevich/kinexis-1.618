"""Tests for binary snapshot persistence and Markdown report export."""

from pathlib import Path

from src.kinexis_core.memory_store import LocalTextIndex
from src.kinexis_core.packing import pack_ternary_matrix, unpack_ternary_matrix
from src.kinexis_core.report import build_kinexis_report
from src.kinexis_core.snapshot import load_snapshot, save_snapshot
from src.kinexis_core.state import LinearStateCore


def test_snapshot_roundtrip(tmp_path: Path) -> None:
    mat = [[1, 0, -1, 1], [-1, 1, 0, 0]]
    packed = pack_ternary_matrix(mat, scale=0.75)
    core = LinearStateCore(dim=4, use_ttt=True)
    core.step([0.5, -0.25, 0.1, 0.8])

    idx = LocalTextIndex()
    idx.add_document("note1", "Compact snapshot test document.", tags=["core"])

    snap_file = tmp_path / "kinexis.snap"
    written = save_snapshot(snap_file, packed, core, idx)
    assert written > 12

    loaded_packed, loaded_core, loaded_idx = load_snapshot(snap_file)
    assert unpack_ternary_matrix(loaded_packed) == mat
    assert loaded_packed.scale == 0.75
    assert loaded_core.state == core.state
    assert "note1" in loaded_idx.retrieve_compressed("snapshot", max_chars=200)


def test_report_markdown() -> None:
    md = build_kinexis_report(seq_len=16, dim=4).to_markdown()
    assert "# Kinexis 1.618 Benchmark Report" in md
    assert "16.0x compression" in md


def test_snapshot_roundtrip_without_index(tmp_path: Path) -> None:
    mat = [[1, 0, -1], [0, 1, -1]]
    packed = pack_ternary_matrix(mat, scale=0.5)
    core = LinearStateCore(dim=3, use_ttt=False)
    core.step([0.2, -0.4, 0.6])

    snap_file = tmp_path / "kinexis_no_idx.snap"
    written = save_snapshot(snap_file, packed, core, None)
    assert written > 12

    loaded_packed, loaded_core, loaded_idx = load_snapshot(snap_file)
    assert unpack_ternary_matrix(loaded_packed) == mat
    assert loaded_packed.scale == 0.5
    assert loaded_core.state == core.state
    assert isinstance(loaded_idx, LocalTextIndex)
    assert loaded_idx.retrieve_compressed("anything", max_chars=100) == ""
