"""DeepACO: neural-enhanced ant colony optimisation (heatmap encoder + ant colony decoder), TSP only.

Adapted from WSmart-Route ``logic/src/models/core/deepaco``, ``subnets/encoders/deepaco`` and
``subnets/decoders/deepaco``.

Attributes:
    DeepACOPolicy: The policy (registered as ``"nco_deepaco"``).
    DeepACOEncoder: Heatmap encoder.
    ACODecoder: Ant colony decoder.

Example:
    >>> from src.models.nco.deepaco import DeepACOPolicy
    >>> policy = DeepACOPolicy(embed_dim=16, num_encoder_layers=1, num_heads=2, n_ants=4)
"""

from __future__ import annotations

from .decoder import ACODecoder, tours_to_actions
from .encoder import DeepACOEncoder
from .policy import SUPPORTED_ENVS, DeepACOPolicy, check_env_supported

__all__ = ["SUPPORTED_ENVS", "ACODecoder", "DeepACOEncoder", "DeepACOPolicy", "check_env_supported", "tours_to_actions"]
