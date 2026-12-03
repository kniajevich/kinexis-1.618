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
