"""Temporal attention model (attention model + recurrent per-node demand forecast).

Adapted from WSmart-Route ``logic/src/models/core/temporal_attention_model``. Importing this package registers
``"nco_temporal_am"`` with the zoo model registry.

Attributes:
    TemporalAMPolicy: The policy.
    TemporalEncoder: Its encoder.
    update_demand_history: Rolling history window helper.
"""

from __future__ import annotations

from .policy import DEMAND_HISTORY_KEY, TemporalAMPolicy, TemporalEncoder, update_demand_history

__all__ = ["DEMAND_HISTORY_KEY", "TemporalAMPolicy", "TemporalEncoder", "update_demand_history"]
