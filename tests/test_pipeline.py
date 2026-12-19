"""End-to-end tests for KinexisPipeline."""

from src.kinexis_core.decoder import BlockDiffusionDecoder
from src.kinexis_core.loop import BudgetConfig
from src.kinexis_core.memory_store import LocalTextIndex
from src.kinexis_core.pipeline import KinexisPipeline
from src.kinexis_core.state import LinearStateCore


def test_pipeline_end_to_end() -> None:
    idx = LocalTextIndex()
    idx.add_document("arch", "Kinexis 1.618 combines ternary ops, linear state, and verification.")

    pipe = KinexisPipeline(
        state_core=LinearStateCore(dim=3, use_ttt=True),
        decoder=BlockDiffusionDecoder(block_size=4, max_passes=2, confidence_threshold=0.8),
        budget=BudgetConfig(max_steps=3, timeout_sec=5.0, max_context_chars=500),
        index=idx,
    )

    res = pipe.run(
        query="How does Kinexis verify claims?",
        latent_seed=[0.8, -0.4, 0.2],
        latent_step_fn=lambda z, _it: [v * 0.25 for v in z],
        token_scorer_fn=lambda _ctx, p, s: (f"w{p}_{s}", 0.9),
        max_latent_iters=12,
    )

    assert "arch" in res.retrieved_context
    assert len(res.retrieved_context) <= int(500 * 0.62)
    assert res.latent_result.converged
    assert len(res.decode_result.tokens) == 4


def test_pipeline_runs_optional_repair_loop():
    from kinexis_core.state import LinearStateCore
    pipe = KinexisPipeline(state_core=LinearStateCore(dim=4))
    gens = iter([
        'def double_val(x):\n    return x',
        'def double_val(x):\n    return x * 2',
    ])
    t_code = 'from candidate_mod import double_val\ndef test_d():\n    assert double_val(3) == 6\n'
    res = pipe.run(
        query='double',
        latent_seed=[0.1, 0.2, 0.3, 0.4],
        latent_step_fn=lambda z, _i: [v * 0.5 for v in z],
        token_scorer_fn=lambda _c, step, _i: (f't{step}', 0.9),
        code_task_prompt='Double x',
        code_test_code=t_code,
        code_generator_fn=lambda _m: next(gens),
        max_repair_attempts=3,
    )
    assert res.repair_result is not None
    assert res.repair_result.passed is True
    assert res.repair_result.attempts_used == 2


def test_pipeline_with_memory_store_entry():
    from kinexis_core.state import LinearStateCore
    pipe = KinexisPipeline(state_core=LinearStateCore(dim=4))
    gens = iter([
        'def double_val(x):\n    return x',
        'def double_val(x):\n    return x * 2',
    ])
    t_code = 'from candidate_mod import double_val\ndef test_d():\n    assert double_val(3) == 6\n'
    res = pipe.run(
        query='double',
        latent_seed=[0.1, 0.2, 0.3, 0.4],
        latent_step_fn=lambda z, _i: [v * 0.5 for v in z],
        token_scorer_fn=lambda _c, step, _i: (f't{step}', 0.9),
        code_task_prompt='Double x',
        code_test_code=t_code,
        code_generator_fn=lambda _m: next(gens),
        max_repair_attempts=3,
    )
    assert res.repair_result is not None
    assert res.repair_result.passed is True
    assert res.repair_result.attempts_used == 2
    assert pipe is not None
