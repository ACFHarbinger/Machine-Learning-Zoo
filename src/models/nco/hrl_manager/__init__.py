"""Hierarchical-RL manager (upper level of a manager-worker routing hierarchy).

Adapted from WSmart-Route ``logic/src/models/meta/hrl_manager`` (``mandatory`` renamed ``required``).

Attributes:
    RequiredManager: Manager with dispatch gate, per-node required flags and critic (``"nco_hrl_manager"``).
    TemporalEncoder: Per-node history encoder.
    GateHead, RequiredHead, CriticHead: The heads.
"""

from __future__ import annotations

from .heads import CriticHead, GateHead, RequiredHead
from .model import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CRITICAL_THRESHOLD,
    DEFAULT_HISTORY_LENGTH,
    STATIC_DIM,
    RequiredManager,
)
from .temporal_encoder import TemporalEncoder

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CRITICAL_THRESHOLD",
    "DEFAULT_HISTORY_LENGTH",
    "STATIC_DIM",
    "CriticHead",
    "GateHead",
    "RequiredHead",
    "RequiredManager",
    "TemporalEncoder",
]
