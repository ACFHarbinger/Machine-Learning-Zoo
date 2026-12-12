"""Backward-compatible re-export.

``DistanceAwareGraphConvolution`` lives in ``src.models.graphs``. This module
keeps the historical import path working for downstream repos.
"""

from __future__ import annotations

from ..graphs.distance_graph_convolution import DistanceAwareGraphConvolution

__all__ = ["DistanceAwareGraphConvolution"]
