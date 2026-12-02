"""Configuration dataclasses of the activation and normalization layers.

Adapted from WSmart-Route ``logic/src/configs/models/activation_function.py`` and
``logic/src/configs/models/normalization.py``.

Attributes:
    NORM_EPSILON: Default normalization epsilon.
    ActivationConfig: Activation function configuration.
    NormalizationConfig: Normalization layer configuration.

Example:
    >>> ActivationConfig(name="relu")
    >>> NormalizationConfig(norm_type="instance")
"""

from __future__ import annotations

from dataclasses import dataclass, field

NORM_EPSILON = 1e-5


@dataclass
class ActivationConfig:
    """Activation function configuration.

    Attributes:
        name: Activation name (see :class:`~src.models.nco.subnets.modules.activation.ActivationFunction`).
        param: Primary parameter (negative slope, alpha, ...).
        threshold: Output values above it are replaced by ``replacement_value`` (0 disables).
        replacement_value: Replacement for values above ``threshold``.
        n_params: Number of learnable parameters (PReLU).
        range: ``[lower, upper]`` bounds (RReLU, Hardtanh).
    """

    name: str = "gelu"
    param: float = 1.0
    threshold: float = 6.0
    replacement_value: float = 6.0
    n_params: int = 3
    range: list[float] = field(default_factory=lambda: [0.125, 1 / 3])


@dataclass
class NormalizationConfig:
    """Normalization layer configuration.

    Attributes:
        norm_type: ``"batch"``, ``"layer"``, ``"instance"``, ``"group"`` or ``"local_response"``.
        epsilon: Numerical epsilon (alpha for local response normalization).
        learn_affine: Learn gain and bias.
        track_stats: Track running statistics (batch / instance).
        momentum: Running-statistics momentum (beta for local response normalization).
        n_groups: Groups of group normalization.
        k_lrnorm: ``k`` of local response normalization.
    """

    norm_type: str = "batch"
    epsilon: float = NORM_EPSILON
    learn_affine: bool = True
    track_stats: bool = False
    momentum: float = 0.1
    n_groups: int = 1
    k_lrnorm: float = 1.0


__all__ = ["NORM_EPSILON", "ActivationConfig", "NormalizationConfig"]
