"""
NGLab Backtesting Framework.
"""

from __future__ import annotations

from typing import Any

__all__ = ["BacktestEngine", "BaseStrategy", "calculate_metrics"]


def __getattr__(name: str) -> Any:
    if name == "BacktestEngine":
        from .engine import BacktestEngine

        return BacktestEngine
    if name == "BaseStrategy":
        from .strategy import BaseStrategy

        return BaseStrategy
    if name == "calculate_metrics":
        from .metrics import calculate_metrics

        return calculate_metrics
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
