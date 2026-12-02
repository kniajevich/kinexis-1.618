"""Tests for 1.58-bit ternary ops, linear/TTT state, and latent reasoning loop."""

from src.kinexis_core.state import LinearStateCore, run_latent_loop
from src.kinexis_core.ternary import quantize_ternary_matrix, ternary_matvec


def test_ternary_quantization_and_zero_skip() -> None:
    raw = [
        [1.2, 0.05, -0.9],
        [-0.02, 0.8, 0.01],
    ]
    q_w, scale = quantize_ternary_matrix(raw, deadzone=0.25)
    assert scale > 0
    for row in q_w:
        assert set(row).issubset({-1, 0, 1})

    y, stats = ternary_matvec(q_w, scale, [1.0, 2.0, -1.0])
    assert len(y) == 2
    assert stats.mul_ops == 2
    assert stats.zero_ratio > 0.0


def test_linear_state_and_ttt_update() -> None:
    base = LinearStateCore(dim=4, use_ttt=False)
    ttt = LinearStateCore(dim=4, use_ttt=True, ttt_lr=0.1)

    seq = [[1.0, 0.5, -0.2, 0.3] for _ in range(6)]
    out_base = base.forward_sequence(seq)
    out_ttt = ttt.forward_sequence(seq)

    assert len(out_base) == 6
    assert len(out_ttt) == 6
    assert ttt.fast_weights != [1.0, 1.0, 1.0, 1.0]
    assert out_ttt[-1] != out_base[-1]


def test_latent_loop_converges_early() -> None:
    res = run_latent_loop(
        initial_latent=[1.0, -1.0],
        step_fn=lambda z, _it: [v * 0.2 for v in z],
        max_iters=10,
        tol=1e-3,
    )
    assert res.converged
    assert res.iterations < 10
