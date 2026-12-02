"""Recurrent meta-model that proposes reward-weight adjustments from a history of weights and metrics.

Adapted from WSmart-Route ``logic/src/models/meta/weight_adjustment_rnn``.

Attributes:
    WeightAdjustmentRNN: LSTM + MLP head (registered as ``"nco_weight_adjustment_rnn"``).
"""

from __future__ import annotations

from .model import WeightAdjustmentRNN

__all__ = ["WeightAdjustmentRNN"]
