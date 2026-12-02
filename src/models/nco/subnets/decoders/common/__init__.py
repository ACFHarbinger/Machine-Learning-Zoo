"""Shared decoder components.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/common``.

Attributes:
    AttentionDecoderCache: Precomputed decoder values.
    FeedForwardSubLayer: Feed-forward sublayer.
    select_action, select_action_log_prob: Action selection (mask True = feasible).
"""

from __future__ import annotations

from .cache import AttentionDecoderCache
from .feed_forward_sublayer import FeedForwardSubLayer
from .selection import select_action, select_action_log_prob

__all__ = ["AttentionDecoderCache", "FeedForwardSubLayer", "select_action", "select_action_log_prob"]
