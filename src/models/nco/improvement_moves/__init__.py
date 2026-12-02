"""Shared refinement loop of the k-opt improvement models (DACT, N2S, NeuOpt).

Holds no model of its own (nothing is registered); the model subpackages import it.

Attributes:
    MoveImprovementPolicy: Improvement policy with a move-replay (teacher-forcing) path.
    select_index: Greedy / sampled / given move selection with its log-probability.
    SeededSamplerMixin: Pickling of a decoder that owns a sampling generator.
"""

from __future__ import annotations

from .policy import MoveImprovementPolicy
from .selection import SeededSamplerMixin, select_index

__all__ = ["MoveImprovementPolicy", "SeededSamplerMixin", "select_index"]
