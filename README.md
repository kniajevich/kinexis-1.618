# Kinexis 1.618

Lean, modular architecture prototype for low-overhead reasoning on constrained hardware, combining 1.58-bit ternary operations, linear/TTT recurrent state, latent reasoning loops, block-diffusion decoding, golden-ratio budgeting, and external verification tools.

## Quick Start

```bash
pip install -e ".[dev]"
pytest -q
kinexis bench --dim 8 --iters 8 --json
```

## License

Apache-2.0 — Copyright (c) Kniajevich.
