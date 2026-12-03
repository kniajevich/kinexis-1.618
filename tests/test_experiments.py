"""Tests for comparative scaling and verification gain experiments."""

from src.kinexis_core.experiments import compare_sequence_scaling, evaluate_verification_gain


def test_compare_sequence_scaling() -> None:
    rep = compare_sequence_scaling(seq_len=20, dim=8)
    assert rep.seq_len == 20
    assert rep.linear_ops < rep.quadratic_ops
    assert rep.linear_ms >= 0.0
    assert rep.quadratic_ms >= 0.0


def test_evaluate_verification_gain_improves_precision() -> None:
    items = [2, 3, 4, 5, 6, 7]
    # Verifier checks evenness; ground truth checks divisibility by 2
    rep = evaluate_verification_gain(
        candidates=items,
        verifier_fn=lambda x: x % 2 == 0,
        ground_truth_fn=lambda x: x % 2 == 0,
    )
    assert rep.total_candidates == 6
    assert rep.raw_pass_rate == 0.5
    assert rep.verified_pass_rate == 1.0
    assert rep.rejected_count == 3


def test_compare_sequence_scaling_small_seq() -> None:
    res = compare_sequence_scaling(seq_len=4, dim=4)
    assert res.seq_len == 4
    assert res.dim == 4
    assert res.linear_ops <= res.quadratic_ops
