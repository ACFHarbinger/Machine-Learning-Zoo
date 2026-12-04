"""Non-negative Matrix Factorization with multiplicative updates.

Reference: "Algorithms for Non-negative Matrix Factorization", Advances in Neural Information Processing Systems 13
(NIPS 2000).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ....exceptions import ConfigurationError, DataError
from .._validation import as_float_matrix, check_n_features, check_positive, require_fitted

NMFLoss = Literal["frobenius", "kl"]

_EPS = 1e-12


def nmf_objective(
    V: NDArray[np.float64],
    W: NDArray[np.float64],
    H: NDArray[np.float64],
    loss: NMFLoss,
    l1_w: float = 0.0,
    l1_h: float = 0.0,
) -> float:
    """Evaluate the penalised NMF objective.

    ``frobenius``: ``0.5 * ||V - WH||_F^2``. ``kl``: the generalised Kullback-Leibler divergence
    ``sum(V log(V / WH) - V + WH)`` with ``0 log 0 = 0``. Both add ``l1_w * sum(W) + l1_h * sum(H)``.

    Args:
        V: Non-negative data matrix ``(n_samples, n_features)``.
        W: Non-negative codes ``(n_samples, n_components)``.
        H: Non-negative basis ``(n_components, n_features)``.
        loss: ``"frobenius"`` or ``"kl"``.
        l1_w: L1 penalty weight on ``W``.
        l1_h: L1 penalty weight on ``H``.

    Returns:
        The objective value.
    """
    WH = W @ H
    if loss == "frobenius":
        value = 0.5 * float(np.sum((V - WH) ** 2))
    else:
        WH = np.maximum(WH, _EPS)
        positive = V > 0
        value = float(np.sum(V[positive] * np.log(V[positive] / WH[positive])) - V.sum() + WH.sum())
    return value + l1_w * float(W.sum()) + l1_h * float(H.sum())


class NMFAlgorithm:
    """Non-negative Matrix Factorization ``V ~= W H`` with ``W, H >= 0``.

    The rows of ``V`` are samples: ``W`` (``n_samples x k``) holds the non-negative codes returned by
    :meth:`transform` and ``H`` (``k x n_features``, stored as :attr:`components_`) the non-negative parts.

    Multiplicative updates (each one is the exact minimiser of an auxiliary function, so the objective never
    increases):

    * Frobenius, ``0.5 ||V - WH||^2 + l1_w |W|_1 + l1_h |H|_1``:
      ``H <- H * (W^T V) / (W^T W H + l1_h)``, ``W <- W * (V H^T) / (W H H^T + l1_w)``.
    * Generalised KL, ``D(V || WH) + l1_w |W|_1 + l1_h |H|_1``:
      ``H <- H * (W^T (V / WH)) / (W^T 1 + l1_h)``, ``W <- W * ((V / WH) H^T) / (1 H^T + l1_w)``.

    Attributes:
        components_: The basis ``H`` of shape ``(n_components, n_features)``.
        embedding_: The codes ``W`` of the training data.
        objective_history_: Objective after initialisation and after every iteration.
        reconstruction_err_: Final objective value.
        n_iter_: Iterations run.
    """

    def __init__(
        self,
        n_components: int = 2,
        loss: NMFLoss = "frobenius",
        l1_w: float = 0.0,
        l1_h: float = 0.0,
        max_iter: int = 500,
        tol: float = 1e-6,
        init: Literal["random", "nndsvd"] = "random",
        random_state: int | None = None,
    ) -> None:
        """Initialise NMF.

        Args:
            n_components: Rank ``k`` of the factorisation.
            loss: ``"frobenius"`` (Euclidean) or ``"kl"`` (generalised Kullback-Leibler divergence).
            l1_w: Optional L1 (sparsity) penalty on the codes ``W``.
            l1_h: Optional L1 (sparsity) penalty on the basis ``H``.
            max_iter: Maximum number of update sweeps.
            tol: Stop when the relative objective decrease over one sweep falls below ``tol`` (``0`` disables).
            init: ``"random"`` (uniform, scaled to the data, as in the paper) or ``"nndsvd"`` (non-negative
                double SVD, deterministic and usually faster to converge).
            random_state: Seed for the random initialisation.

        Raises:
            ConfigurationError: On invalid hyperparameters.
        """
        if n_components < 1:
            raise ConfigurationError(f"n_components must be >= 1; got {n_components}.")
        if loss not in ("frobenius", "kl"):
            raise ConfigurationError(f"Unknown loss {loss!r}; use 'frobenius' or 'kl'.")
        if init not in ("random", "nndsvd"):
            raise ConfigurationError(f"Unknown init {init!r}; use 'random' or 'nndsvd'.")
        check_positive(l1_w, "l1_w", allow_zero=True)
        check_positive(l1_h, "l1_h", allow_zero=True)
        check_positive(tol, "tol", allow_zero=True)
        if max_iter < 1:
            raise ConfigurationError(f"max_iter must be >= 1; got {max_iter}.")
        self.n_components = n_components
        self.loss = loss
        self.l1_w = l1_w
        self.l1_h = l1_h
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.random_state = random_state

        self.components_: NDArray[np.float64] | None = None
        self.embedding_: NDArray[np.float64] | None = None
        self.objective_history_: list[float] = []
        self.reconstruction_err_: float = float("nan")
        self.n_iter_: int = 0

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _check_non_negative(V: NDArray[np.float64]) -> None:
        """Reject negative entries."""
        if np.any(V < 0):
            raise DataError("NMF needs a non-negative input matrix.")

    def _initialise(self, V: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return initial ``(W, H)``."""
        n, m = V.shape
        k = self.n_components
        if self.init == "nndsvd":
            return self._nndsvd(V)
        rng = np.random.default_rng(self.random_state)
        scale = np.sqrt(max(V.mean(), _EPS) / k)
        W = scale * rng.uniform(0.0, 1.0, size=(n, k)) + _EPS
        H = scale * rng.uniform(0.0, 1.0, size=(k, m)) + _EPS
        return W, H

    def _nndsvd(self, V: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Non-negative double SVD initialisation with zeros filled by the data mean."""
        k = self.n_components
        U, S, Vt = np.linalg.svd(V, full_matrices=False)
        n, m = V.shape
        W = np.zeros((n, k))
        H = np.zeros((k, m))
        r = min(k, S.size)
        W[:, 0] = np.sqrt(S[0]) * np.abs(U[:, 0])
        H[0, :] = np.sqrt(S[0]) * np.abs(Vt[0, :])
        for j in range(1, r):
            x, y = U[:, j], Vt[j, :]
            xp, xn = np.maximum(x, 0), np.maximum(-x, 0)
            yp, yn = np.maximum(y, 0), np.maximum(-y, 0)
            np_norm = np.linalg.norm(xp) * np.linalg.norm(yp)
            nn_norm = np.linalg.norm(xn) * np.linalg.norm(yn)
            if np_norm >= nn_norm:
                u, v, sigma = xp / max(np.linalg.norm(xp), _EPS), yp / max(np.linalg.norm(yp), _EPS), np_norm
            else:
                u, v, sigma = xn / max(np.linalg.norm(xn), _EPS), yn / max(np.linalg.norm(yn), _EPS), nn_norm
            W[:, j] = np.sqrt(S[j] * sigma) * u
            H[j, :] = np.sqrt(S[j] * sigma) * v
        fill = max(V.mean(), _EPS)
        W[W < _EPS] = fill / 100.0
        H[H < _EPS] = fill / 100.0
        return W, H

    def _update_h(
        self,
        V: NDArray[np.float64],
        W: NDArray[np.float64],
        H: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """One multiplicative update of ``H`` with ``W`` fixed."""
        if self.loss == "frobenius":
            return H * (W.T @ V) / (W.T @ W @ H + self.l1_h + _EPS)
        ratio = V / np.maximum(W @ H, _EPS)
        return H * (W.T @ ratio) / (W.sum(axis=0)[:, None] + self.l1_h + _EPS)

    def _update_w(
        self,
        V: NDArray[np.float64],
        W: NDArray[np.float64],
        H: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """One multiplicative update of ``W`` with ``H`` fixed."""
        if self.loss == "frobenius":
            return W * (V @ H.T) / (W @ (H @ H.T) + self.l1_w + _EPS)
        ratio = V / np.maximum(W @ H, _EPS)
        return W * (ratio @ H.T) / (H.sum(axis=1)[None, :] + self.l1_w + _EPS)

    # -------------------------------------------------------------- estimator
    def fit_transform(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Factorise ``X`` and return the codes ``W``.

        Args:
            X: Non-negative matrix of shape ``(n_samples, n_features)``.

        Returns:
            ``W`` of shape ``(n_samples, n_components)``.
        """
        V = as_float_matrix(X)
        self._check_non_negative(V)
        W, H = self._initialise(V)
        objective = nmf_objective(V, W, H, self.loss, self.l1_w, self.l1_h)
        history = [objective]
        it = 0
        for it in range(1, self.max_iter + 1):
            H = self._update_h(V, W, H)
            W = self._update_w(V, W, H)
            new_objective = nmf_objective(V, W, H, self.loss, self.l1_w, self.l1_h)
            history.append(new_objective)
            decrease = objective - new_objective
            objective = new_objective
            if self.tol > 0 and decrease <= self.tol * max(abs(history[0]), _EPS):
                break
        self.components_ = H
        self.embedding_ = W
        self.objective_history_ = history
        self.reconstruction_err_ = objective
        self.n_iter_ = it
        return W

    def fit(self, X: NDArray[Any]) -> NMFAlgorithm:
        """Factorise ``X``.

        Args:
            X: Non-negative matrix of shape ``(n_samples, n_features)``.

        Returns:
            The fitted estimator.
        """
        self.fit_transform(X)
        return self

    def transform(self, X: NDArray[Any], max_iter: int | None = None) -> NDArray[np.float64]:
        """Encode new samples: solve for ``W`` with the learned basis ``H`` fixed.

        Args:
            X: Non-negative matrix of shape ``(n_samples, n_features)``.
            max_iter: Update sweeps (defaults to the training ``max_iter``).

        Returns:
            Codes of shape ``(n_samples, n_components)``.
        """
        H = require_fitted(self.components_, "NMFAlgorithm")
        V = as_float_matrix(X)
        check_n_features(V, H.shape[1])
        self._check_non_negative(V)
        rng = np.random.default_rng(self.random_state)
        scale = np.sqrt(max(V.mean(), _EPS) / self.n_components)
        W = scale * rng.uniform(0.0, 1.0, size=(V.shape[0], self.n_components)) + _EPS
        previous = nmf_objective(V, W, H, self.loss, self.l1_w, self.l1_h)
        start = previous
        for _ in range(max_iter or self.max_iter):
            W = self._update_w(V, W, H)
            current = nmf_objective(V, W, H, self.loss, self.l1_w, self.l1_h)
            if self.tol > 0 and previous - current <= self.tol * max(abs(start), _EPS):
                break
            previous = current
        return W

    def inverse_transform(self, W: NDArray[Any]) -> NDArray[np.float64]:
        """Reconstruct data from codes: ``W H``.

        Args:
            W: Codes of shape ``(n_samples, n_components)``.

        Returns:
            Reconstruction of shape ``(n_samples, n_features)``.
        """
        H = require_fitted(self.components_, "NMFAlgorithm")
        return np.asarray(W, dtype=np.float64) @ H
