"""Group Method of Data Handling (GMDH): a self-organising polynomial network.

The multilayer iterative GMDH algorithm builds a network layer by layer. Every *partial description* (neuron)
of a layer takes two inputs ``u, v`` from the previous layer and is the quadratic Ivakhnenko polynomial::

    z = a0 + a1 u + a2 v + a3 u v + a4 u^2 + a5 v^2

whose coefficients are fitted by least squares on the *training* part of the data. Every pair of inputs is
tried; the candidates are ranked by an *external criterion* computed on the separate *validation* part (the
regularity criterion: validation mean squared error), and the best ``n_survivors`` become the inputs of the
next layer. Layers are added while the best criterion keeps improving; the first layer that does not improve
is rejected and the network is the stack of accepted layers, with the best neuron of the last accepted layer
as output.

Reference:
    Polynomial Theory of Complex Systems (1971), IEEE Transactions on Systems, Man, and Cybernetics,
    DOI 10.1109/TSMC.1971.4308320.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import torch

from ...exceptions import ConfigurationError, DataError
from ...utils.registry import register_model
from ..mac.base import ClassicalModel
from ._utils import SeedLike, as_generator, check_2d, to_numpy

__all__ = ["GMDHModel", "GMDHNeuron", "GMDHRegressor", "quadratic_features"]


def quadratic_features(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Design matrix ``[1, u, v, u v, u^2, v^2]`` of the Ivakhnenko polynomial.

    Args:
        u: First input, shape ``(n,)``.
        v: Second input, shape ``(n,)``.

    Returns:
        Array of shape ``(n, 6)``.
    """
    return np.stack([np.ones_like(u), u, v, u * v, u * u, v * v], axis=1)


@dataclass
class GMDHNeuron:
    """One partial description: inputs ``(i, j)`` of the previous layer and its six coefficients."""

    i: int
    j: int
    coef: np.ndarray
    criterion: float

    def __call__(self, Z: np.ndarray) -> np.ndarray:
        """Evaluate on the previous layer's outputs ``Z`` of shape ``(n, width)``."""
        return quadratic_features(Z[:, self.i], Z[:, self.j]) @ self.coef


class GMDHRegressor:
    """Multilayer iterative GMDH with quadratic two-input neurons and the regularity criterion.

    Attributes:
        layers_: Accepted layers; each is a list of surviving :class:`GMDHNeuron` sorted by criterion.
        n_layers_: Number of accepted layers.
        criterion_history_: Best validation MSE of every layer that was *tried* (the last entry belongs to the
            rejected layer when training stopped because the criterion worsened).
        stop_reason_: ``'criterion_worsened'``, ``'max_layers'`` or ``'too_few_inputs'``.
        val_r2_: Validation ``R^2`` of the final network.
    """

    def __init__(
        self,
        max_layers: int = 6,
        n_survivors: int = 8,
        val_fraction: float = 0.33,
        ridge: float = 1e-10,
        tol: float = 0.0,
        seed: SeedLike = None,
    ) -> None:
        """Create the regressor.

        Args:
            max_layers: Maximum number of layers.
            n_survivors: Neurons kept per layer (the selection width ``F``).
            val_fraction: Fraction of the data held out for the external criterion (``0 < f < 1``).
            ridge: Tiny Tikhonov term for the 6x6 normal equations (numerical safety only).
            tol: A new layer must reduce the best criterion by more than ``tol * previous`` to be accepted.
            seed: Seed or generator for the train/validation split.

        Raises:
            ConfigurationError: On invalid hyperparameters.
        """
        if max_layers < 1 or n_survivors < 1:
            raise ConfigurationError("max_layers and n_survivors must be >= 1.")
        if not 0.0 < val_fraction < 1.0:
            raise ConfigurationError(f"val_fraction must be in (0, 1), got {val_fraction}.")
        self.max_layers = int(max_layers)
        self.n_survivors = int(n_survivors)
        self.val_fraction = float(val_fraction)
        self.ridge = float(ridge)
        self.tol = float(tol)
        self.seed = seed
        self._rng = as_generator(seed)
        self.layers_: list[list[GMDHNeuron]] = []
        self.criterion_history_: list[float] = []
        self.n_layers_ = 0
        self.stop_reason_ = ""
        self.val_r2_ = float("nan")
        self.n_features_: int | None = None

    def _fit_neuron(self, Zt: np.ndarray, yt: np.ndarray, Zv: np.ndarray, yv: np.ndarray, i: int, j: int) -> GMDHNeuron:
        A = quadratic_features(Zt[:, i], Zt[:, j])
        gram = A.T @ A + self.ridge * np.eye(6)
        coef = np.linalg.solve(gram, A.T @ yt)
        pred = quadratic_features(Zv[:, i], Zv[:, j]) @ coef
        crit = float(np.mean((pred - yv) ** 2))
        return GMDHNeuron(i, j, coef, crit if np.isfinite(crit) else np.inf)

    def fit(self, X: Any, y: Any) -> GMDHRegressor:
        """Grow the network until the external criterion stops improving.

        Args:
            X: Inputs of shape ``(n_samples, n_features)`` (numpy or torch), ``n_features >= 2``.
            y: Targets of shape ``(n_samples,)``.

        Returns:
            ``self``.

        Raises:
            DataError: On malformed data.
        """
        X = check_2d(X)
        y_arr = to_numpy(y).astype(np.float64).ravel()
        if y_arr.shape[0] != X.shape[0]:
            raise DataError("X and y have different numbers of samples.")
        if X.shape[1] < 2:
            raise DataError("GMDH needs at least two input features.")
        n = X.shape[0]
        n_val = max(1, round(self.val_fraction * n))
        if n - n_val < 6:
            raise DataError("Too few training samples for the six-coefficient neurons.")
        perm = self._rng.permutation(n)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        Zt, Zv = X[tr_idx], X[val_idx]
        yt, yv = y_arr[tr_idx], y_arr[val_idx]
        self.n_features_ = X.shape[1]
        self.layers_, self.criterion_history_ = [], []
        best = np.inf
        self.stop_reason_ = "max_layers"
        for _ in range(self.max_layers):
            if Zt.shape[1] < 2:
                self.stop_reason_ = "too_few_inputs"
                break
            cands = [self._fit_neuron(Zt, yt, Zv, yv, i, j) for i, j in combinations(range(Zt.shape[1]), 2)]
            cands.sort(key=lambda nr: nr.criterion)
            layer_best = cands[0].criterion
            self.criterion_history_.append(layer_best)
            if self.layers_ and not layer_best < best * (1.0 - self.tol):
                self.stop_reason_ = "criterion_worsened"
                break
            best = layer_best
            survivors = cands[: self.n_survivors]
            self.layers_.append(survivors)
            Zt = np.stack([nr(Zt) for nr in survivors], axis=1)
            Zv = np.stack([nr(Zv) for nr in survivors], axis=1)
        self.n_layers_ = len(self.layers_)
        resid = np.sum((Zv[:, 0] - yv) ** 2)
        total = np.sum((yv - yv.mean()) ** 2)
        self.val_r2_ = float(1.0 - resid / total) if total > 0 else float("nan")
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Propagate through the accepted layers and return the best output neuron, shape ``(n_samples,)``."""
        if not self.layers_:
            raise DataError("GMDHRegressor is not fitted; call fit() first.")
        Z = check_2d(X)
        if Z.shape[1] != self.n_features_:
            raise DataError(f"Expected {self.n_features_} features, got {Z.shape[1]}.")
        for layer in self.layers_:
            Z = np.stack([nr(Z) for nr in layer], axis=1)
        return Z[:, 0]

    def score(self, X: Any, y: Any) -> float:
        """Coefficient of determination ``R^2``."""
        y_arr = to_numpy(y).astype(np.float64).ravel()
        resid = np.sum((self.predict(X) - y_arr) ** 2)
        total = np.sum((y_arr - y_arr.mean()) ** 2)
        return float(1.0 - resid / total) if total > 0 else 0.0


@register_model("gmdh")
class GMDHModel(ClassicalModel):
    """``ClassicalModel`` wrapper around :class:`GMDHRegressor`."""

    def __init__(self, seed: SeedLike = 0, **kwargs: Any) -> None:
        """Create the wrapper.

        Args:
            seed: Seed for the train/validation split.
            **kwargs: :class:`GMDHRegressor` arguments.
        """
        super().__init__()
        self.model = GMDHRegressor(seed=seed, **kwargs)
        self._is_fitted = False

    def fit(self, X: torch.Tensor, y: torch.Tensor | None = None) -> None:
        """Fit the network (targets are required)."""
        if y is None:
            raise DataError("GMDHModel.fit requires targets y.")
        super().fit(X, y)
