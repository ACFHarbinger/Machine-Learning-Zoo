"""Backward-compatible package path: ``src.backtesting`` is now ``src.pipeline.backtesting``."""

from __future__ import annotations

from typing import Any

__all__ = ["BacktestEngine", "BaseStrategy", "calculate_metrics"]


def __getattr__(name: str) -> Any:
    if name in {"BacktestEngine", "BaseStrategy", "calculate_metrics"}:
        from src.pipeline import backtesting as _pkg

        return getattr(_pkg, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
