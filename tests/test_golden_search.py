"""Tests for golden-section search optimizer."""

from src.kinexis_core.golden_search import golden_section_maximize, golden_section_minimize


def test_golden_section_finds_parabola_minimum() -> None:
    res = golden_section_minimize(lambda x: (x - 0.618) ** 2 + 1.0, low=0.0, high=2.0, tol=1e-4, max_iters=60)
    assert abs(res.best_x - 0.618) < 1e-2
    assert abs(res.best_value - 1.0) < 1e-3
    assert res.evals >= 3


def test_golden_section_maximizes_concave_curve() -> None:
    res = golden_section_maximize(lambda x: -(x - 1.2) ** 2 + 5.0, low=0.0, high=3.0, tol=1e-4, max_iters=60)
    assert abs(res.best_x - 1.2) < 1e-2
    assert abs(res.best_value - 5.0) < 1e-3


def test_golden_section_single_iteration_and_narrow_bracket() -> None:
    res = golden_section_minimize(lambda x: (x - 0.5) ** 2, low=0.0, high=1.0, max_iters=1)
    assert res.iterations == 1
    assert 0.0 <= res.best_x <= 1.0
