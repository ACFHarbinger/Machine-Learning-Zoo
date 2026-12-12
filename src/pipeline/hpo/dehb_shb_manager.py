"""Backward-compatible re-export of Successive Halving brackets from ``dehb``."""

from __future__ import annotations

from dehb import SHBracketManager as SynchronousHalvingBracketManager

__all__ = ["SynchronousHalvingBracketManager"]
