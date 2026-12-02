"""Hybrid attention models: neural control of classical local search.

Adapted from WSmart-Route ``logic/src/models/core/hybrid_attention_model``. Importing this package registers
``"nco_hybrid_two_stage"`` and ``"nco_neural_heuristic_hybrid"`` with the zoo model registry.

Attributes:
    HybridTwoStagePolicy: Learned initial-solver choice + learned operator scheduling.
    NeuralHeuristicHybrid: Neural construction + heuristic refinement.
    ImprovementStepDecoder: Operator-selection decoder.
    LocalSearchRefiner: Local-search refiner on the ported operators.
"""

from __future__ import annotations

from .hybrid_neural_heuristic_policy import LocalSearchRefiner, NeuralHeuristicHybrid
from .hybrid_two_step_policy import (
    HybridTwoStagePolicy,
    actions_to_tours,
    constructive_init_solver,
    random_init_solver,
)
from .improvement_step_decoder import ImprovementStepDecoder
from .operators import (
    DEFAULT_OPERATORS,
    tour_length,
    vectorized_relocate,
    vectorized_swap,
    vectorized_two_opt,
)

__all__ = [
    "DEFAULT_OPERATORS",
    "HybridTwoStagePolicy",
    "ImprovementStepDecoder",
    "LocalSearchRefiner",
    "NeuralHeuristicHybrid",
    "actions_to_tours",
    "constructive_init_solver",
    "random_init_solver",
    "tour_length",
    "vectorized_relocate",
    "vectorized_swap",
    "vectorized_two_opt",
]
