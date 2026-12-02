"""Registries of the NCO training algorithms and REINFORCE baselines.

Algorithm modules in :mod:`src.pipeline.nco` register themselves at import time;
:func:`src.pipeline.nco.load_all` imports every module of the package, so adding an algorithm means adding a file.

Attributes:
    NCO_ALGORITHM_REGISTRY: Algorithm name -> class (e.g. ``"reinforce"``).
    NCO_BASELINE_REGISTRY: Baseline name -> class (e.g. ``"rollout"``).
    register_nco_algorithm: Class decorator ``@register_nco_algorithm("pomo")``.
    register_nco_baseline: Class decorator ``@register_nco_baseline("my_baseline")``.

Example:
    >>> from src.pipeline.nco.registry import register_nco_algorithm
    >>> @register_nco_algorithm("my_algorithm")
    ... class MyAlgorithm(REINFORCE): ...
"""

from __future__ import annotations

from typing import Any

from ...utils.registry import Registry

NCO_ALGORITHM_REGISTRY: Registry[Any] = Registry("NCOAlgorithm")
NCO_BASELINE_REGISTRY: Registry[Any] = Registry("NCOBaseline")

register_nco_algorithm = NCO_ALGORITHM_REGISTRY.register
register_nco_baseline = NCO_BASELINE_REGISTRY.register

__all__ = [
    "NCO_ALGORITHM_REGISTRY",
    "NCO_BASELINE_REGISTRY",
    "register_nco_algorithm",
    "register_nco_baseline",
]
