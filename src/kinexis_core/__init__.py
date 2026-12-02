"""Kinexis 1.618 core package."""

from __future__ import annotations

from typing import Any

__all__ = ["run_cli", "main"]


def __getattr__(name: str) -> Any:
    if name in {"run_cli", "main"}:
        from .cli import main, run_cli
        return run_cli if name == "run_cli" else main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
