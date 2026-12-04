"""
Gaussian processes and conformal prediction.

Importing this package registers every model below with ``MODEL_REGISTRY`` (see ``src/utils/registry.py``):

==========================  ==================================================================
Registry name               Class
==========================  ==================================================================
``gp_regressor``            :class:`GaussianProcessRegressor`
``gp_classifier``           :class:`GaussianProcessClassifier`
``split_conformal``         :class:`SplitConformalRegressor`
``cqr``                     :class:`ConformalizedQuantileRegressor`
``aps_classifier``          :class:`AdaptivePredictionSets`
``aci_regressor``           :class:`AdaptiveConformalRegressor`
==========================  ==================================================================
"""

from __future__ import annotations

from .conformal import (
    AdaptiveConformalRegressor,
    AdaptivePredictionSets,
    ConformalConfig,
    ConformalizedQuantileRegressor,
    SplitConformalRegressor,
    conformal_quantile,
)
from .gaussian_process import (
    GaussianProcessClassifier,
    GaussianProcessConfig,
    GaussianProcessRegressor,
    MaternKernel,
    RBFKernel,
    StationaryKernel,
    make_kernel,
)

__all__ = [
    "AdaptiveConformalRegressor",
    "AdaptivePredictionSets",
    "ConformalConfig",
    "ConformalizedQuantileRegressor",
    "GaussianProcessClassifier",
    "GaussianProcessConfig",
    "GaussianProcessRegressor",
    "MaternKernel",
    "RBFKernel",
    "SplitConformalRegressor",
    "StationaryKernel",
    "conformal_quantile",
    "make_kernel",
]
