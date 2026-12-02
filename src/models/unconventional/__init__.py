"""
Unconventional and esoteric learners.

- Tsetlin Machine: propositional clauses learned by teams of Tsetlin automata (arXiv:1804.01508).
- Hyperdimensional computing / VSA (MAP, BSC and HRR) with a prototype classifier (arXiv:2111.06077).
- GMDH: self-organising network of quadratic two-input polynomials (DOI 10.1109/TSMC.1971.4308320).
- ANFIS: Takagi-Sugeno neuro-fuzzy network with hybrid least-squares / gradient training
  (DOI 10.1109/21.256541).
- Genetic-programming symbolic regression producing closed-form formulas (arXiv:2107.14351).
- CMAC: tile coding with an LMS-trained weight table (DOI 10.1115/1.3426922).

The Kolmogorov-Arnold Network lives next to the MLP in ``src/models/general/kan_bspline.py``.

Registry names (``MODEL_REGISTRY``): ``'tsetlin_machine'``, ``'hdc_classifier'``, ``'gmdh'``, ``'anfis'``,
``'symbolic_regression'`` and ``'cmac'``.
"""

from __future__ import annotations

from .anfis import ANFIS
from .cmac import CMAC
from .gmdh import GMDHModel, GMDHNeuron, GMDHRegressor, quadratic_features
from .hdc import (
    BSCBackend,
    HDCBackend,
    HDCClassifierModel,
    HDClassifier,
    HRRBackend,
    ItemMemory,
    LevelEncoder,
    MAPBackend,
    NGramEncoder,
    RecordEncoder,
    cosine_similarity,
    make_backend,
)
from .symbolic_regression import (
    PRIMITIVES,
    Primitive,
    Program,
    SymbolicRegressionModel,
    SymbolicRegressor,
    protected_div,
    protected_log,
)
from .tsetlin import Booleanizer, TsetlinMachine, TsetlinMachineModel, booleanize

__all__ = [
    "ANFIS",
    "CMAC",
    "PRIMITIVES",
    "BSCBackend",
    "Booleanizer",
    "GMDHModel",
    "GMDHNeuron",
    "GMDHRegressor",
    "HDCBackend",
    "HDCClassifierModel",
    "HDClassifier",
    "HRRBackend",
    "ItemMemory",
    "LevelEncoder",
    "MAPBackend",
    "NGramEncoder",
    "Primitive",
    "Program",
    "RecordEncoder",
    "SymbolicRegressionModel",
    "SymbolicRegressor",
    "TsetlinMachine",
    "TsetlinMachineModel",
    "booleanize",
    "cosine_similarity",
    "make_backend",
    "protected_div",
    "protected_log",
    "quadratic_features",
]
