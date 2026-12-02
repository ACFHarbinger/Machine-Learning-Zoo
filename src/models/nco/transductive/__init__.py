"""Transductive (test-time adaptation) search for the NCO policies.

Adapted from WSmart-Route ``logic/src/models/common/transductive``. Each class wraps a trained policy and
fine-tunes (a subset of) its weights on the instances being solved, then restores the weights.

Attributes:
    TransductiveModel: Base class.
    ActiveSearch: All parameters (``"nco_active_search"``).
    EAS: Parameters selected by name (``"nco_eas"``).
    EASEmb: Initial embeddings only (``"nco_eas_emb"``).
    EASLay: Selected layers only (``"nco_eas_lay"``).

Example:
    >>> from src.models.nco.transductive import EASEmb
    >>> out = EASEmb(policy, n_search_steps=20)(env.reset(instances), env)
"""

from __future__ import annotations

from .active_search import ActiveSearch
from .base import TransductiveModel
from .eas import EAS
from .eas_embeddings import EASEmb
from .eas_layers import EAS_LAYER_PARAM_NAMES, EASLay

__all__ = ["EAS", "EAS_LAYER_PARAM_NAMES", "ActiveSearch", "EASEmb", "EASLay", "TransductiveModel"]
