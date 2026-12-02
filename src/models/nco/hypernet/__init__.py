"""Hypernetwork for adaptive reward weighting.

Adapted from WSmart-Route ``logic/src/models/meta/hypernet``. A hypernetwork maps performance metrics and a cyclic
time index to the relative weights of the components of a composite reward; the optimizer trains it from a
replay buffer of the weights that performed best.

Attributes:
    HyperNetwork: Weight generator (registered as ``"nco_hypernetwork"``).
    HyperNetworkOptimizer: Replay buffer, training and weight generation.
    METRIC_NAMES, metric_vector: The 6-entry metric input.
"""

from __future__ import annotations

from .hypernetwork import HyperNetwork
from .optimizer import METRIC_NAMES, HyperNetworkOptimizer, metric_vector

__all__ = ["METRIC_NAMES", "HyperNetwork", "HyperNetworkOptimizer", "metric_vector"]
