"""Mixture-of-experts NCO models.

Adapted from WSmart-Route ``logic/src/models/core/moe``. Importing this package registers ``"nco_moe"`` and
``"nco_moe_temporal_am"`` with the zoo model registry. The MVMoE training wrappers are in
:mod:`src.pipeline.nco.mvmoe`.

Attributes:
    DEFAULT_MOE_KWARGS: Default MoE configuration.
    MoEPolicy: MoE attention-model policy.
    MoETemporalAMPolicy: MoE temporal attention model.
"""

from __future__ import annotations

from .policy import DEFAULT_MOE_KWARGS, MoEAttentionEncoder, MoEPolicy, encoder_moe_options
from .temporal import MoETemporalAMPolicy

__all__ = ["DEFAULT_MOE_KWARGS", "MoEAttentionEncoder", "MoEPolicy", "MoETemporalAMPolicy", "encoder_moe_options"]
