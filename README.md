# Kinexis 1.618

Experimental prototype combining 1.58-bit ternary quantization/packing, latent convergence loops, verification helpers, and an iterative code generation + pytest repair loop.

## Key Modules

- `src/kinexis_core/repair_loop.py` — extracts Python code from model responses, validates syntax with `ast.parse`, and iterates using `pytest` failure feedback.
- `src/kinexis_core/pipeline.py` — end-to-end orchestration (`KinexisPipeline`) with optional code verification/repair integration.
- `src/kinexis_core/cli.py` — command-line entry point (`bench`, `report`, `z3`, `repair`).
- `src/kinexis_core/ternary.py`, `packing.py`, `state.py`, `decoder.py`, `memory_store.py`, `golden_search.py`, `verifier.py`, `benchmark.py`, `report.py`, `snapshot.py`, `experiments.py` — core numerical, verification, and reporting building blocks.

## CLI Usage

```bash
python -m kinexis_core.cli bench --dim 8 --iters 12 --json
python -m kinexis_core.cli report --seq-len 64 --dim 8 --json
python -m kinexis_core.cli z3 --smt "(assert true) (check-sat)" --json
python -m kinexis_core.cli repair --prompt-file prompt.txt --tests-file test_sol.py --max-attempts 3 --json
```

### HTTP Generator Environment Variables (`kinexis repair`)

- `KINEXIS_LLM_URL` — OpenAI-compatible chat completions endpoint (optional; falls back to a local stub if unset).
- `KINEXIS_LLM_MODEL` — model identifier (default: `qwen2.5-coder`).
- `KINEXIS_LLM_API_KEY` — optional Bearer token.
- `KINEXIS_LLM_TIMEOUT` — HTTP request timeout in seconds (default: `60.0`).

## Running Tests

```bash
python -m pytest -q
```
