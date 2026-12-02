# Kinexis 1.618 (Apache-2.0)

Experimental architecture for Kinexis 1.618: a compact, low-overhead reasoning core designed to run efficiently on constrained hardware while delegating facts, storage, and formal checks to external tools and indexes.

## Core Architecture Pillars

1. **Compact Core (`1.58-bit` + Linear State / `Mamba` / `RWKV` + optional `TTT`):**
   - Ternary/low-precision weights (`{-1, 0, +1}`) to minimize multiplications and memory bandwidth.
   - Linear-time state / recurrent memory (`Mamba` / `RWKV`) with optional Test-Time Training (`TTT`) fast-weight adaptation instead of unbounded KV-cache growth.
2. **Latent Reasoning & Output:**
   - Internal latent iteration loop before emitting final text, paired with fast/block-oriented decoding.
3. **External Knowledge & Memory (No GPU Required):**
   - Lightweight external store and indexes serving compressed context chunks on demand.
4. **On-Demand Verification Loop (Anti-Hallucination):**
   - Triggered with strict step and timeout budgets: `pytest`, `gcc`, `Z3`, `ngspice`, `ruff`, `shellcheck`, `cppcheck`.
5. **Budgeted Orchestrator:**
   - Bounded loop (`max_steps`, `timeout_sec`, context budget) with optional golden-ratio (`phi = 1.618`) step/budget heuristics where empirically useful.
6. **Benchmarks & Metrics:**
   - Tracks accuracy, caught hallucinations, RAM usage, latency, and energy efficiency.

## Quick Start

```bash
pytest -q
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
