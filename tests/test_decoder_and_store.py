"""Tests for block-parallel decoder and lightweight text index."""

from src.kinexis_core.decoder import BlockDiffusionDecoder
from src.kinexis_core.memory_store import LocalTextIndex


def test_block_decoder_locks_confident_tokens() -> None:
    decoder = BlockDiffusionDecoder(block_size=4, max_passes=3, confidence_threshold=0.9)

    def scorer(_view, pass_idx, slot_idx):
        if pass_idx == 1 and slot_idx in (0, 2):
            return f"tok{slot_idx}", 0.95
        return f"p{pass_idx}_s{slot_idx}", 0.6

    res = decoder.decode_block(["ctx"], scorer_fn=scorer)
    assert res.tokens[0] == "tok0"
    assert res.tokens[2] == "tok2"
    assert res.passes == 3


def test_local_text_index_respects_char_budget() -> None:
    idx = LocalTextIndex()
    idx.add_document("d1", "Ternary weights use -1, 0, +1 to avoid multiplications.", tags=["1.58-bit", "math"])
    idx.add_document("d2", "Linear state keeps O(1) memory per token step.", tags=["mamba", "rwkv"])

    out = idx.retrieve_compressed("ternary weights", max_chars=80)
    assert len(out) <= 80
    assert "d1" in out


def test_local_text_index_zero_budget_and_empty_query() -> None:
    idx = LocalTextIndex()
    idx.add_document('doc1', 'Some content here', tags=['t1'])
    assert idx.retrieve_compressed('content', max_chars=0) == ''
    assert idx.retrieve_compressed('nonexistent_xyz_999', max_chars=120) == ''
