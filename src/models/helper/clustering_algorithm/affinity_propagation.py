"""Affinity Propagation: exemplar clustering by message passing.

Reference: "Clustering by Passing Messages Between Data Points", Science 315(5814):972-976, 2007,
DOI 10.1126/science.1136800.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ....exceptions import ConfigurationError, DataError
from .._validation import as_float_matrix, check_n_features, require_fitted

APAffinity = Literal["euclidean", "precomputed"]


def negative_squared_euclidean(X: NDArray[np.float64], Y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the similarity ``s(i, k) = -||x_i - y_k||^2`` used by the paper.

    Args:
        X: Matrix of shape ``(n, d)``.
        Y: Matrix of shape ``(m, d)``.

    Returns:
        Similarity matrix of shape ``(n, m)``.
    """
    sq_x = np.sum(X * X, axis=1)[:, None]
    sq_y = np.sum(Y * Y, axis=1)[None, :]
    return -np.maximum(sq_x + sq_y - 2.0 * X @ Y.T, 0.0)


class AffinityPropagationAlgorithm:
    """Affinity Propagation clustering.

    Every point sends *responsibilities* ``r(i, k)`` (how well ``k`` would serve as ``i``'s exemplar compared with
    other candidates) and receives *availabilities* ``a(i, k)`` (how appropriate it would be for ``i`` to pick
    ``k``, given the support ``k`` gets from other points):

    * ``r(i, k) <- s(i, k) - max_{k' != k} [a(i, k') + s(i, k')]``
    * ``a(i, k) <- min(0, r(k, k) + sum_{i' not in {i, k}} max(0, r(i', k)))`` for ``i != k``
    * ``a(k, k) <- sum_{i' != k} max(0, r(i', k))``

    Messages are damped, ``m <- damping * m_old + (1 - damping) * m_new``. A point ``k`` is an exemplar when
    ``a(k, k) + r(k, k) > 0``. The self-similarity ``s(k, k)`` (the *preference*) controls how many exemplars
    emerge; the paper's default is the median of the input similarities. As in the authors' reference code, tiny
    seeded noise breaks ties between equivalent solutions and each cluster's exemplar is refined to the member
    with the largest summed similarity to the rest of the cluster.

    Out of sample, :meth:`predict` assigns a new point to its most similar (nearest) exemplar.

    Attributes:
        labels_: Cluster label of each training sample (``-1`` everywhere if no exemplar emerged).
        cluster_centers_indices_: Training indices of the exemplars.
        cluster_centers_: Exemplar coordinates (only for ``affinity="euclidean"``).
        n_iter_: Number of message-passing iterations run.
        converged_: Whether the exemplar set was stable for ``convergence_iter`` iterations.
        preference_: The preference vector actually used.
    """

    def __init__(
        self,
        damping: float = 0.5,
        max_iter: int = 200,
        convergence_iter: int = 15,
        preference: float | ArrayLike | None = None,
        affinity: APAffinity = "euclidean",
        random_state: int | None = 0,
    ) -> None:
        """Initialise Affinity Propagation.

        Args:
            damping: Damping factor ``lambda`` in ``[0.5, 1)``; the paper uses 0.5 by default.
            max_iter: Maximum number of message-passing iterations.
            convergence_iter: Stop once the exemplar decisions have not changed for this many iterations.
            preference: Self-similarity ``s(k, k)``, scalar or per-point array. ``None`` uses the median of the
                off-diagonal similarities. Lower values give fewer clusters.
            affinity: ``"euclidean"`` uses ``-||x_i - x_k||^2``; ``"precomputed"`` treats the input as ``S``.
            random_state: Seed for the tie-breaking noise.

        Raises:
            ConfigurationError: On invalid hyperparameters.
        """
        if not 0.5 <= damping < 1.0:
            raise ConfigurationError(f"damping must be in [0.5, 1); got {damping}.")
        if max_iter < 1 or convergence_iter < 1:
            raise ConfigurationError("max_iter and convergence_iter must be >= 1.")
        if affinity not in ("euclidean", "precomputed"):
            raise ConfigurationError(f"Unknown affinity {affinity!r}; use 'euclidean' or 'precomputed'.")
        self.damping = damping
        self.max_iter = max_iter
        self.convergence_iter = convergence_iter
        self.preference = preference
        self.affinity = affinity
        self.random_state = random_state

        self.labels_: NDArray[np.int_] | None = None
        self.cluster_centers_indices_: NDArray[np.int_] | None = None
        self.cluster_centers_: NDArray[np.float64] | None = None
        self.affinity_matrix_: NDArray[np.float64] | None = None
        self.preference_: NDArray[np.float64] | None = None
        self.n_iter_: int = 0
        self.converged_: bool = False

    def _similarity(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Build the similarity matrix ``S`` (without preferences)."""
        if self.affinity == "precomputed":
            if X.shape[0] != X.shape[1]:
                raise DataError(f"Precomputed similarity must be square; got shape {X.shape}.")
            return X.copy()
        return negative_squared_euclidean(X, X)

    def fit(self, X: NDArray[Any]) -> AffinityPropagationAlgorithm:
        """Run message passing and extract exemplars.

        Args:
            X: Samples of shape ``(n_samples, n_features)``, or a similarity matrix for ``affinity="precomputed"``.

        Returns:
            The fitted estimator.
        """
        X_arr = as_float_matrix(X)
        S = self._similarity(X_arr)
        n = S.shape[0]
        self.affinity_matrix_ = S.copy()

        off_diag = ~np.eye(n, dtype=bool)
        if self.preference is None:
            pref = np.full(n, float(np.median(S[off_diag])) if n > 1 else 0.0)
        else:
            pref = np.broadcast_to(np.asarray(self.preference, dtype=np.float64), (n,)).copy()
        self.preference_ = pref

        if n == 1:
            self._finish(X_arr, S, np.array([0], dtype=np.int_), n_iter=0, converged=True)
            return self

        S = S.copy()
        S[np.diag_indices(n)] = pref
        # Remove degeneracies with tiny seeded noise, as in the authors' reference implementation.
        rng = np.random.default_rng(self.random_state)
        tiny = np.finfo(np.float64).tiny
        S += (np.finfo(np.float64).eps * S + tiny * 100.0) * rng.random((n, n))

        R = np.zeros((n, n))
        A = np.zeros((n, n))
        rows = np.arange(n)
        history = np.zeros((n, self.convergence_iter), dtype=bool)
        lam = self.damping
        converged = False
        it = 0
        for it in range(self.max_iter):
            # Responsibilities: r(i,k) = s(i,k) - max_{k' != k} [a(i,k') + s(i,k')].
            AS = A + S
            best = np.argmax(AS, axis=1)
            first = AS[rows, best]
            AS[rows, best] = -np.inf
            second = np.max(AS, axis=1)
            R_new = S - first[:, None]
            R_new[rows, best] = S[rows, best] - second
            R = lam * R + (1.0 - lam) * R_new

            # Availabilities.
            Rp = np.maximum(R, 0.0)
            Rp[rows, rows] = R[rows, rows]
            A_new = Rp.sum(axis=0)[None, :] - Rp
            self_avail = A_new[rows, rows].copy()
            A_new = np.minimum(A_new, 0.0)
            A_new[rows, rows] = self_avail
            A = lam * A + (1.0 - lam) * A_new

            exemplar_mask = (A[rows, rows] + R[rows, rows]) > 0
            history[:, it % self.convergence_iter] = exemplar_mask
            if it + 1 >= self.convergence_iter:
                stable = history.sum(axis=1)
                decided = np.all((stable == self.convergence_iter) | (stable == 0))
                if decided and exemplar_mask.any():
                    converged = True
                    break

        exemplars = np.flatnonzero((A[rows, rows] + R[rows, rows]) > 0)
        if not converged:
            warnings.warn(
                f"Affinity Propagation did not converge in {self.max_iter} iterations; the exemplars may be "
                "degenerate (oscillating messages). Increase damping (e.g. 0.9) or max_iter.",
                RuntimeWarning,
                stacklevel=2,
            )
        if exemplars.size == 0:
            warnings.warn(
                "Affinity Propagation found no exemplars; all labels are -1. Raise the preference or max_iter.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            exemplars = self._refine(S, exemplars)
        self._finish(X_arr, S, exemplars, n_iter=it + 1, converged=converged)
        return self

    @staticmethod
    def _assign(S: NDArray[np.float64], exemplars: NDArray[np.int_]) -> NDArray[np.int_]:
        """Assign each point to its most similar exemplar (exemplars label themselves)."""
        labels = np.argmax(S[:, exemplars], axis=1).astype(np.int_)
        labels[exemplars] = np.arange(exemplars.size)
        return labels

    def _refine(self, S: NDArray[np.float64], exemplars: NDArray[np.int_]) -> NDArray[np.int_]:
        """Move each exemplar to the member maximising the summed within-cluster similarity."""
        labels = self._assign(S, exemplars)
        refined = exemplars.copy()
        for k in range(exemplars.size):
            members = np.flatnonzero(labels == k)
            scores = S[np.ix_(members, members)].sum(axis=0)
            refined[k] = members[int(np.argmax(scores))]
        return np.unique(refined)

    def _finish(
        self,
        X: NDArray[np.float64],
        S: NDArray[np.float64],
        exemplars: NDArray[np.int_],
        n_iter: int,
        converged: bool,
    ) -> None:
        """Store labels, exemplars and convergence information."""
        n = S.shape[0]
        if exemplars.size == 0:
            self.labels_ = np.full(n, -1, dtype=np.int_)
        else:
            self.labels_ = self._assign(S, exemplars)
        self.cluster_centers_indices_ = exemplars.astype(np.int_)
        self.cluster_centers_ = X[exemplars].copy() if self.affinity == "euclidean" else None
        self.n_iter_ = n_iter
        self.converged_ = converged

    @property
    def n_clusters_(self) -> int:
        """Number of exemplars found."""
        return int(require_fitted(self.cluster_centers_indices_, "AffinityPropagationAlgorithm").size)

    def predict(self, X: NDArray[Any]) -> NDArray[np.int_]:
        """Assign new points to their nearest exemplar.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            Integer labels of shape ``(n_samples,)`` (``-1`` if no exemplar was found).

        Raises:
            DataError: If the model is not fitted or was fitted on a precomputed similarity.
        """
        require_fitted(self.labels_, "AffinityPropagationAlgorithm")
        if self.affinity == "precomputed" or self.cluster_centers_ is None:
            raise DataError("predict() needs exemplar coordinates; it is unavailable with affinity='precomputed'.")
        X_arr = as_float_matrix(X)
        check_n_features(X_arr, self.cluster_centers_.shape[1])
        if self.cluster_centers_.shape[0] == 0:
            return np.full(X_arr.shape[0], -1, dtype=np.int_)
        return np.argmax(negative_squared_euclidean(X_arr, self.cluster_centers_), axis=1).astype(np.int_)

    def fit_predict(self, X: NDArray[Any]) -> NDArray[np.int_]:
        """Fit and return the training labels.

        Args:
            X: Samples (or a precomputed similarity matrix).

        Returns:
            Integer labels of shape ``(n_samples,)``.
        """
        self.fit(X)
        return require_fitted(self.labels_, "AffinityPropagationAlgorithm")
