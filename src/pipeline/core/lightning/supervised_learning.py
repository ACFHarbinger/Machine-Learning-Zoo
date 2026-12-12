"""Compatibility re-export of the supervised Lightning module."""

from __future__ import annotations

from ...supervised_learning.core.supervised_learning import (
    ProgressCallback,
    SLLightningModule,
)

__all__ = ["ProgressCallback", "SLLightningModule"]
