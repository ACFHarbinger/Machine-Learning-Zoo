"""
Classical probabilistic, state-space and uncertainty-quantification models.

Importing this package registers every model below with ``MODEL_REGISTRY`` (see ``src/utils/registry.py``):

==========================  ==================================================================
Registry name               Class
==========================  ==================================================================
``gp_regressor``            :class:`GaussianProcessRegressor`
``gp_classifier``           :class:`GaussianProcessClassifier`
``rvm_regressor``           :class:`RVMRegressor`
``rvm_classifier``          :class:`RVMClassifier`
``kalman_filter``           :class:`KalmanFilter`
``particle_filter``         :class:`BootstrapParticleFilter`
``hmm``                     :class:`HiddenMarkovModel`
``linear_chain_crf``        :class:`LinearChainCRF`
``crf_tagger``              :class:`CRFTagger`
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
from .crf import CRFConfig, CRFTagger, LinearChainCRF, bio_transition_constraints
from .gaussian_process import (
    GaussianProcessClassifier,
    GaussianProcessConfig,
    GaussianProcessRegressor,
    MaternKernel,
    RBFKernel,
    StationaryKernel,
    make_kernel,
)
from .hmm import HiddenMarkovModel, HMMPosterior
from .rvm import RVMClassifier, RVMConfig, RVMRegressor, rvm_kernel
from .state_space import (
    BootstrapParticleFilter,
    KalmanFilter,
    KalmanFilterResult,
    KalmanSmootherResult,
    ParticleFilterResult,
)

__all__ = [
    "AdaptiveConformalRegressor",
    "AdaptivePredictionSets",
    "BootstrapParticleFilter",
    "CRFConfig",
    "CRFTagger",
    "ConformalConfig",
    "ConformalizedQuantileRegressor",
    "GaussianProcessClassifier",
    "GaussianProcessConfig",
    "GaussianProcessRegressor",
    "HMMPosterior",
    "HiddenMarkovModel",
    "KalmanFilter",
    "KalmanFilterResult",
    "KalmanSmootherResult",
    "LinearChainCRF",
    "MaternKernel",
    "ParticleFilterResult",
    "RBFKernel",
    "RVMClassifier",
    "RVMConfig",
    "RVMRegressor",
    "SplitConformalRegressor",
    "StationaryKernel",
    "bio_transition_constraints",
    "conformal_quantile",
    "make_kernel",
    "rvm_kernel",
]
