"""Other NCO subnetworks: recurrent per-node demand forecasters.

Adapted from WSmart-Route ``logic/src/models/subnets/other`` (the fill predictors, renamed to demand predictors).

Attributes:
    GatedRecurrentUnitDemandPredictor, LongShortTermMemoryDemandPredictor: Forecasters.
    build_demand_predictor: Build one by name.
"""

from __future__ import annotations

from .demand_predictors import (
    DEMAND_PREDICTORS,
    GatedRecurrentUnitDemandPredictor,
    LongShortTermMemoryDemandPredictor,
    build_demand_predictor,
)

__all__ = [
    "DEMAND_PREDICTORS",
    "GatedRecurrentUnitDemandPredictor",
    "LongShortTermMemoryDemandPredictor",
    "build_demand_predictor",
]
