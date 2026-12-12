"""Compatibility re-export of the SAC training entry point."""

from __future__ import annotations

from ..reinforcement_learning.core.train_sac import ContinuousActionWrapper

__all__ = ["ContinuousActionWrapper"]
