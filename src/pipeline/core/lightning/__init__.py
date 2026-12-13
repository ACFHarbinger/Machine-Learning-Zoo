"""Compatibility re-exports for Lightning training modules (lazy)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "BaseModule",
    "ProgressCallback",
    "SLLightningModule",
    "SelfSupervisedModule",
    "SemiSupervisedModule",
    "UnsupervisedModule",
]


def __getattr__(name: str) -> Any:
    if name == "BaseModule":
        from .base import BaseModule

        return BaseModule
    if name in {"SLLightningModule", "ProgressCallback"}:
        from .supervised_learning import ProgressCallback, SLLightningModule

        return {
            "SLLightningModule": SLLightningModule,
            "ProgressCallback": ProgressCallback,
        }[name]
    if name == "SelfSupervisedModule":
        from .self_supervised import SelfSupervisedModule

        return SelfSupervisedModule
    if name == "SemiSupervisedModule":
        from .semi_supervised import SemiSupervisedModule

        return SemiSupervisedModule
    if name == "UnsupervisedModule":
        from .unsupervised_learning import UnsupervisedModule

        return UnsupervisedModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
