# Kinexis 1.618

> **Licensing Notice (Dual Licensing)**
> This project is source-available under the **PolyForm Noncommercial License 1.0.0**.
> Commercial use, SaaS hosting, or redistribution in commercial products requires a paid license.
> **Commercial licensing:** contact kniajevich.


Compact ternary representations, linear state/TTT dynamics, golden-ratio search, verification guards, and an automated code repair loop (`kinexis_core`).

## Core Modules (`src/kinexis_core/`)

- `ternary.py` & `packing.py` — ternary quantization, finite-input guards, zero-skip execution, and packed byte representations.
- `state.py` & `loop.py` — linear state core with test-time training (TTT) updates, state reset (`reset_state()`), and `ToolRunner` with process-group cleanup and step budgets.
- `decoder.py` & `memory_store.py` — block decoding and budget-bounded local text retrieval.
- `golden_search.py` — golden-section minimization and maximization over bounded continuous intervals.
- `code_guard.py`, `verifier.py`, & `repair_loop.py` — sandboxed snippet execution (`RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_NPROC`, network isolation with `strict_isolation`), Z3 verdict evaluation and counterexample test synthesis (`build_counterexample_test()`), and iterative `pytest`-driven repair (`run_repair_loop()`).
- `pipeline.py` & `cli.py` — `KinexisPipeline` orchestration (with `auto_reset=True`) and CLI commands (`bench`, `report`, `z3`, `repair`) with lazy package exports (`__getattr__`) and OpenAI-compatible HTTP generator support.
- `snapshot.py`, `benchmark.py`, `report.py`, & `experiments.py` — binary snapshot persistence, core benchmarking, Markdown reports, and scaling/verification experiments.

## Commands

- `PYTHONPATH=src pytest -q`
- `PYTHONPATH=src python -m kinexis_core.cli bench --dim 8 --iters 10 --json`
- `PYTHONPATH=src python -m kinexis_core.cli report --seq-len 32 --dim 8 --json`
- `PYTHONPATH=src python -m kinexis_core.cli repair --help`

## Verification & Guard Highlights

- **Z3 Semantic Checks & Counterexamples:** `check_z3_smt2` and `kinexis z3 --expected-status {sat,unsat}` parse solver outcomes (`sat`, `unsat`, `unknown`, `timeout`, `error`, `missing`), evaluate modes (`invariant`, `satisfiable`, `postcondition`), extract models, and synthesize regression tests via `build_counterexample_test()` for `run_repair_loop()`.
- **Sandboxed Snippet Execution:** `code_guard.verify_python_snippet` strips sensitive secret/cloud environment variables, applies POSIX CPU/memory/process `rlimit` bounds (with optional `KINEXIS_SANDBOX_MAX_MEM_MB`), and supports network namespace isolation (`isolate_network=True`) with fail-closed enforcement via `strict_isolation=True`.
- **Process & State Safety:** `ToolRunner.run()` isolates process groups and cleans up child processes on timeout or `OSError` (including `ProcessLookupError` and `PermissionError`), while `LinearStateCore.reset_state()` and `KinexisPipeline(..., auto_reset=True)` prevent unintended state drift across runs.
- **Repair Feedback:** `run_repair_loop` and `kinexis repair --json` expose `last_feedback` when repair attempts are exhausted.

## Recent Hardening & Audit Summary

- **Quantization & Search Bounds (`ternary.py`, `golden_search.py`):** Reject negative/non-finite `deadzone`, non-finite matrix/scale/activation values, and non-rectangular rows; enforce finite interval bounds and positive finite `tol` in golden-section search.
- **Ternary Unpacking & Snapshot Integrity (`packing.py`, `snapshot.py`):** Guard `unpack_ternary_matrix` against negative dimensions, truncated buffers, and invalid trit encodings; normalize malformed snapshot metadata/JSON errors to `ValueError`.
- **Sandbox Isolation, Z3 Loop & CLI (`code_guard.py`, `verifier.py`, `repair_loop.py`, `loop.py`, `cli.py`):** Add `strict_isolation` and `KINEXIS_SANDBOX_MAX_MEM_MB`, unique counterexample test generation (`build_counterexample_test`) and `z3_verdict` injection in `run_repair_loop`, safe process-group teardown, fallback handling for `KINEXIS_LLM_TIMEOUT`, and verified test suite (`72 passed`).
