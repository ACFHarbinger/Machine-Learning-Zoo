"""Compatibility package for the pre-refactor ``src.pipeline.core`` import path.

Submodules are imported lazily so ``from src.pipeline.core.lightning.base``
does not pull every training family.
"""

from __future__ import annotations

from typing import Any

__all__ = ["BaseModule", "SLLightningModule"]


def __getattr__(name: str) -> Any:
    if name == "BaseModule":
        from .lightning.base import BaseModule

        return BaseModule
    if name == "SLLightningModule":
        from .lightning.supervised_learning import SLLightningModule

        return SLLightningModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
