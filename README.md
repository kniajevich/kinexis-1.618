# Kinexis 1.618

Compact ternary representations, linear state/TTT dynamics, golden-ratio search, verification guards, and an automated code repair loop (`kinexis_core`).

## Core Modules (`src/kinexis_core/`)

- `ternary.py` & `packing.py` — ternary quantization, zero-skip execution, and packed byte representations.
- `state.py` & `loop.py` — linear state core with test-time training (TTT) updates and convergent latent loops.
- `decoder.py` & `memory_store.py` — block decoding and budget-bounded local text retrieval.
- `golden_search.py` — golden-section minimization and maximization over continuous intervals.
- `code_guard.py`, `verifier.py`, & `repair_loop.py` — AST/code verification, optional external checkers (such as Z3), and iterative `pytest`-driven code repair.
- `pipeline.py` & `cli.py` — `KinexisPipeline` orchestration and CLI commands (`bench`, `report`, `z3`, `repair`) with lazy package exports (`__getattr__`) and OpenAI-compatible HTTP generator support.
- `snapshot.py`, `report.py`, & `experiments.py` — binary snapshot persistence, benchmark/Markdown reports, and scaling/verification experiments.

## Commands

- `PYTHONPATH=src pytest -q`
- `PYTHONPATH=src python -m kinexis_core.cli bench --dim 8 --iters 10 --json`
- `PYTHONPATH=src python -m kinexis_core.cli report --seq-len 32 --dim 8 --json`
- `PYTHONPATH=src python -m kinexis_core.cli repair --help`

## Verification & Guard Highlights

- **Z3 Status Checks:** `check_z3_smt2` and `kinexis z3 --expected-status {sat,unsat}` report normalized solver outcomes (`sat`, `unsat`, `timeout`, `error`, `missing`) and verify expected satisfiability/unsatisfiability.
- **Sandboxed Snippet Execution:** `code_guard.verify_python_snippet` strips sensitive secret/cloud environment variables and applies POSIX CPU/memory `rlimit` bounds during `pytest`/`ruff` runs.
- **Repair Feedback:** `run_repair_loop` and `kinexis repair --json` expose `last_feedback` when repair attempts are exhausted.

- **Numerical & Snapshot Hardening:** `LinearStateCore.step` rejects non-finite inputs, `unpack_ternary_matrix` guards against truncated buffers, `load_snapshot` validates state vector length, and `measure_core_prototype` preserves external `tracemalloc` sessions.
## Recent Hardening & Audit Summary

- **Quantization & Search Bounds (`ternary.py`, `golden_search.py`):** Reject negative/non-finite `deadzone` values and non-finite matrix entries in `quantize_ternary_matrix`, and enforce finite interval bounds and positive finite `tol` in `golden_section_minimize` / `golden_section_maximize`.
- **Ternary Unpacking & Snapshot Integrity (`packing.py`, `snapshot.py`):** Guard `unpack_ternary_matrix` against negative dimensions and truncated byte buffers, and normalize malformed snapshot metadata/JSON errors to `ValueError`.
- **CLI, Orchestrator & Lazy Exports (`cli.py`, `loop.py`, `__init__.py`):** Safely fall back to `60.0s` when `KINEXIS_LLM_TIMEOUT` is non-finite or non-positive, preserve `tracemalloc` state in benchmark runs, expand lazy top-level exports, and verify the test suite (`61 passed`).
