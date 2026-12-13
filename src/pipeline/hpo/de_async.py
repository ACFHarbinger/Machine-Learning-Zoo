"""Backward-compatible re-export of asynchronous DE from ``dehb``."""

from __future__ import annotations

from dehb import AsyncDE as AsyncDifferentialEvolution

__all__ = ["AsyncDifferentialEvolution"]
