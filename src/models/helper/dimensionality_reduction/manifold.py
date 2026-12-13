"""Manifold learning: Isomap and Locally Linear Embedding (LLE).

References:
    * Isomap: "A Global Geometric Framework for Nonlinear Dimensionality Reduction", Science 290(5500):2319-2323,
      2000, DOI 10.1126/science.290.5500.2319. The out-of-sample mapping is the landmark-MDS triangulation formula
      ("Global versus local methods in nonlinear dimensionality reduction", NIPS 15, 2002).
    * LLE: "Nonlinear Dimensionality Reduction by Locally Linear Embedding", Science 290(5500):2323-2326, 2000,
      DOI 10.1126/science.290.5500.2323. The regularised local Gram matrix and the out-of-sample mapping follow
      "Think Globally, Fit Locally: Unsupervised Learning of Low Dimensional Manifolds", JMLR 4:119-155, 2003.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import scipy.linalg
import scipy.sparse
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial import cKDTree

from ....exceptions import ConfigurationError, DataError
from .._validation import (
    as_float_matrix,
    check_n_features,
    check_positive,
    require_fitted,
)

NeighborhoodMode = Literal["knn", "epsilon"]


class IsomapAlgorithm:
    """Isomap (K-Isomap or epsilon-Isomap).

    1. Build a neighbourhood graph: connect each point to its ``n_neighbors`` nearest neighbours (``"knn"``) or to
       every point within ``radius`` (``"epsilon"``), with Euclidean edge lengths.
    2. Estimate geodesic distances ``D_G`` by all-pairs shortest paths (Dijkstra via
       ``scipy.sparse.csgraph.shortest_path``).
    3. Classical MDS: ``tau(D_G) = -H S H / 2`` with ``S = D_G^2`` (element-wise) and centring ``H``; the
       embedding is ``Y = V_d Lambda_d^{1/2}`` from the top ``d`` eigenpairs.

    Out of sample, the geodesic distance from a new point ``x`` to training point ``j`` is
    ``min_{i in kNN(x)} (||x - x_i|| + D_G(i, j))`` and the point is placed with the MDS triangulation formula
    ``y_k = (mean_col(S) - delta_x) . v_k / (2 sqrt(lambda_k))`` where ``delta_x`` holds the squared geodesic
    distances. Applied to a training point this reproduces its embedding exactly.

    Attributes:
        embedding_: Training embedding of shape ``(n_samples, n_components)``.
        dist_matrix_: Geodesic distance matrix ``D_G`` of shape ``(n_samples, n_samples)``.
        eigenvalues_: Top ``n_components`` eigenvalues of ``tau(D_G)``.
    """

    def __init__(
        self,
        n_components: int = 2,
        n_neighbors: int = 10,
        neighborhood: NeighborhoodMode = "knn",
        radius: float = 1.0,
    ) -> None:
        """Initialise Isomap.

        Args:
            n_components: Embedding dimension ``d``.
            n_neighbors: Neighbours ``K`` per point for the K-Isomap graph and for the out-of-sample mapping.
            neighborhood: ``"knn"`` (K-Isomap) or ``"epsilon"`` (epsilon-Isomap with ``radius``).
            radius: Neighbourhood radius for ``"epsilon"``.

        Raises:
            ConfigurationError: On invalid hyperparameters.
        """
        if n_components < 1:
            raise ConfigurationError(f"n_components must be >= 1; got {n_components}.")
        if n_neighbors < 1:
            raise ConfigurationError(f"n_neighbors must be >= 1; got {n_neighbors}.")
        if neighborhood not in ("knn", "epsilon"):
            raise ConfigurationError(
                f"Unknown neighborhood {neighborhood!r}; use 'knn' or 'epsilon'."
            )
        check_positive(radius, "radius")
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.neighborhood = neighborhood
        self.radius = radius

        self.embedding_: NDArray[np.float64] | None = None
        self.dist_matrix_: NDArray[np.float64] | None = None
        self.eigenvalues_: NDArray[np.float64] | None = None
        self._X_fit: NDArray[np.float64] | None = None
        self._tree: cKDTree | None = None
        self._vectors: NDArray[np.float64] | None = None
        self._sq_mean: NDArray[np.float64] | None = None

    def _graph(self, X: NDArray[np.float64], tree: cKDTree) -> scipy.sparse.csr_matrix:
        """Build the symmetric neighbourhood graph with Euclidean edge lengths."""
        n = X.shape[0]
        if self.neighborhood == "epsilon":
            G = tree.sparse_distance_matrix(
                tree, self.radius, output_type="coo_matrix"
            ).tocsr()
            G.setdiag(0.0)
            G.eliminate_zeros()
            return G
        k = min(self.n_neighbors, n - 1)
        dist, idx = tree.query(X, k=k + 1)
        rows = np.repeat(np.arange(n), k)
        G = scipy.sparse.csr_matrix(
            (dist[:, 1:].reshape(-1), (rows, idx[:, 1:].reshape(-1))), shape=(n, n)
        )
        return G.maximum(G.T).tocsr()

    def fit(self, X: NDArray[Any]) -> IsomapAlgorithm:
        """Compute geodesic distances and the classical-MDS embedding.

        Args:
            X: Data of shape ``(n_samples, n_features)``.

        Returns:
            The fitted estimator.

        Raises:
            DataError: If the neighbourhood graph is disconnected or there are too few samples.
        """
        X_arr = as_float_matrix(X, min_samples=self.n_components + 1)
        n = X_arr.shape[0]
        tree = cKDTree(X_arr)
        graph = self._graph(X_arr, tree)
        n_parts, _ = connected_components(graph, directed=False)
        if n_parts > 1:
            raise DataError(
                f"The neighbourhood graph has {n_parts} connected components; geodesic distances are undefined. "
                "Increase n_neighbors (or radius)."
            )
        D = shortest_path(graph, method="D", directed=False)
        if not np.isfinite(D).all():
            finite = D[np.isfinite(D)]
            fill = float(finite.max() * 2.0) if finite.size else 1.0
            D = np.where(np.isfinite(D), D, fill)
        S = D**2
        row_mean = S.mean(axis=1)
        B = -0.5 * (S - row_mean[:, None] - row_mean[None, :] + row_mean.mean())
        eigvals, eigvecs = scipy.linalg.eigh(
            B, subset_by_index=[n - self.n_components, n - 1]
        )
        eigvals, eigvecs = eigvals[::-1], eigvecs[:, ::-1]
        if np.any(eigvals <= 0):
            raise DataError(
                "tau(D_G) has fewer positive eigenvalues than n_components; lower n_components."
            )
        # Fix the sign of every axis so results are reproducible across LAPACK builds.
        signs = np.sign(
            eigvecs[np.argmax(np.abs(eigvecs), axis=0), np.arange(eigvecs.shape[1])]
        )
        eigvecs = eigvecs * signs[None, :]
        self.embedding_ = eigvecs * np.sqrt(eigvals)[None, :]
        self.eigenvalues_ = eigvals
        self.dist_matrix_ = D
        self._vectors = eigvecs
        self._sq_mean = row_mean
        self._X_fit = X_arr
        self._tree = tree
        return self

    def geodesic_to_training(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Approximate geodesic distances from new points to every training point.

        Args:
            X: New samples of shape ``(n_samples, n_features)``.

        Returns:
            Distances of shape ``(n_samples, n_train)``.
        """
        D = require_fitted(self.dist_matrix_, "IsomapAlgorithm")
        tree = require_fitted(self._tree, "IsomapAlgorithm")
        X_fit = require_fitted(self._X_fit, "IsomapAlgorithm")
        X_arr = as_float_matrix(X)
        check_n_features(X_arr, X_fit.shape[1])
        k = min(self.n_neighbors, X_fit.shape[0])
        dist, idx = tree.query(X_arr, k=k)
        dist = np.asarray(dist).reshape(X_arr.shape[0], k)
        idx = np.asarray(idx).reshape(X_arr.shape[0], k)
        out = np.full((X_arr.shape[0], D.shape[0]), np.inf)
        for j in range(k):
            np.minimum(out, dist[:, j : j + 1] + D[idx[:, j]], out=out)
        return out

    def transform(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Embed new points with the out-of-sample MDS formula.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            Embedding of shape ``(n_samples, n_components)``.
        """
        vectors = require_fitted(self._vectors, "IsomapAlgorithm")
        eigvals = require_fitted(self.eigenvalues_, "IsomapAlgorithm")
        sq_mean = require_fitted(self._sq_mean, "IsomapAlgorithm")
        delta = self.geodesic_to_training(X) ** 2
        return 0.5 * ((sq_mean[None, :] - delta) @ vectors) / np.sqrt(eigvals)[None, :]

    def fit_transform(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Fit and return the training embedding.

        Args:
            X: Data of shape ``(n_samples, n_features)``.

        Returns:
            Embedding of shape ``(n_samples, n_components)``.
        """
        self.fit(X)
        return require_fitted(self.embedding_, "IsomapAlgorithm")

    def reconstruction_error(self) -> float:
        """Isomap residual variance ``1 - R^2(D_G, D_Y)`` between geodesic and embedding distances.

        Returns:
            The residual variance used in the paper to choose the dimensionality.
        """
        D = require_fitted(self.dist_matrix_, "IsomapAlgorithm")
        Y = require_fitted(self.embedding_, "IsomapAlgorithm")
        sq = np.sum(Y * Y, axis=1)
        DY = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * Y @ Y.T, 0.0))
        iu = np.triu_indices(D.shape[0], k=1)
        r = np.corrcoef(D[iu], DY[iu])[0, 1]
        return float(1.0 - r**2)


def lle_weights(
    X: NDArray[np.float64],
    neighbours: NDArray[np.float64],
    reg: float,
) -> NDArray[np.float64]:
    """Solve for the reconstruction weights of each point from its neighbours.

    For point ``x_i`` with neighbours ``eta_j`` the weights minimise ``|x_i - sum_j w_j eta_j|^2`` subject to
    ``sum_j w_j = 1``. With ``Z = eta - x_i`` and local Gram matrix ``C = Z Z^T`` the solution is ``C w = 1``
    rescaled to sum to one. ``C`` is singular when ``K > D``, so ``reg * trace(C)`` is added to its diagonal.

    Args:
        X: Points of shape ``(n, D)``.
        neighbours: Neighbour coordinates of shape ``(n, K, D)``.
        reg: Relative Tikhonov regulariser.

    Returns:
        Weights of shape ``(n, K)``; every row sums to one.
    """
    Z = neighbours - X[:, None, :]
    C = np.einsum("nkd,nld->nkl", Z, Z)
    k = C.shape[1]
    trace = np.trace(C, axis1=1, axis2=2)
    ridge = np.where(trace > 0, reg * trace, reg)
    C = C + ridge[:, None, None] * np.eye(k)[None, :, :]
    w = np.linalg.solve(C, np.ones((C.shape[0], k, 1)))[..., 0]
    return w / w.sum(axis=1, keepdims=True)


class LLEAlgorithm:
    """Locally Linear Embedding (LLE).

    1. Find the ``K = n_neighbors`` nearest neighbours of every point.
    2. Compute the weights ``W`` that best reconstruct each point from its neighbours (rows sum to one; see
       :func:`lle_weights`).
    3. Find the embedding ``Y`` minimising ``sum_i |y_i - sum_j W_ij y_j|^2 = tr(Y^T M Y)`` with
       ``M = (I - W)^T (I - W)``, subject to centred, unit-covariance outputs: the bottom ``d + 1`` eigenvectors of
       ``M``, discarding the constant one (eigenvalue 0). As in the paper (``(1/N) sum y y^T = I``) the
       eigenvectors are scaled by ``sqrt(N)``.

    Out of sample, a new point is reconstructed from its ``K`` nearest training points with the same weight rule and
    mapped to the same weighted combination of their embeddings.

    Attributes:
        embedding_: Training embedding of shape ``(n_samples, n_components)``.
        eigenvalues_: The ``n_components`` eigenvalues of ``M`` that were kept (the reconstruction cost per axis).
        reconstruction_weights_: Dense weight matrix ``W`` of shape ``(n_samples, n_samples)``.
    """

    def __init__(
        self, n_components: int = 2, n_neighbors: int = 10, reg: float = 1e-3
    ) -> None:
        """Initialise LLE.

        Args:
            n_components: Embedding dimension ``d``.
            n_neighbors: Neighbours ``K`` per point.
            reg: Regulariser added to the local Gram matrix, relative to its trace (needed when ``K > D``).

        Raises:
            ConfigurationError: On invalid hyperparameters.
        """
        if n_components < 1:
            raise ConfigurationError(f"n_components must be >= 1; got {n_components}.")
        if n_neighbors < 1:
            raise ConfigurationError(f"n_neighbors must be >= 1; got {n_neighbors}.")
        check_positive(reg, "reg")
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.reg = reg

        self.embedding_: NDArray[np.float64] | None = None
        self.eigenvalues_: NDArray[np.float64] | None = None
        self.reconstruction_weights_: NDArray[np.float64] | None = None
        self._X_fit: NDArray[np.float64] | None = None
        self._tree: cKDTree | None = None

    def fit(self, X: NDArray[Any]) -> LLEAlgorithm:
        """Compute reconstruction weights and the embedding.

        Args:
            X: Data of shape ``(n_samples, n_features)``.

        Returns:
            The fitted estimator.

        Raises:
            DataError: If there are too few samples for the requested neighbours and dimension.
        """
        X_arr = as_float_matrix(X, min_samples=2)
        n = X_arr.shape[0]
        k = self.n_neighbors
        if k >= n:
            raise DataError(
                f"n_neighbors={k} must be smaller than the number of samples {n}."
            )
        if self.n_components + 1 > n:
            raise DataError(
                f"n_components={self.n_components} needs at least {self.n_components + 1} samples."
            )
        tree = cKDTree(X_arr)
        _, idx = tree.query(X_arr, k=k + 1)
        idx = idx[:, 1:]
        w = lle_weights(X_arr, X_arr[idx], self.reg)
        W = np.zeros((n, n))
        W[np.repeat(np.arange(n), k), idx.reshape(-1)] = w.reshape(-1)
        IW = np.eye(n) - W
        M = IW.T @ IW
        eigvals, eigvecs = scipy.linalg.eigh(M, subset_by_index=[0, self.n_components])
        eigvals, eigvecs = eigvals[1:], eigvecs[:, 1:]
        signs = np.sign(
            eigvecs[np.argmax(np.abs(eigvecs), axis=0), np.arange(eigvecs.shape[1])]
        )
        self.embedding_ = eigvecs * signs[None, :] * np.sqrt(n)
        self.eigenvalues_ = eigvals
        self.reconstruction_weights_ = W
        self._X_fit = X_arr
        self._tree = tree
        return self

    def transform(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Embed new points as the weighted combination of their training neighbours' embeddings.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            Embedding of shape ``(n_samples, n_components)``.
        """
        Y = require_fitted(self.embedding_, "LLEAlgorithm")
        tree = require_fitted(self._tree, "LLEAlgorithm")
        X_fit = require_fitted(self._X_fit, "LLEAlgorithm")
        X_arr = as_float_matrix(X)
        check_n_features(X_arr, X_fit.shape[1])
        _, idx = tree.query(X_arr, k=self.n_neighbors)
        idx = np.asarray(idx).reshape(X_arr.shape[0], self.n_neighbors)
        w = lle_weights(X_arr, X_fit[idx], self.reg)
        return np.einsum("nk,nkd->nd", w, Y[idx])

    def fit_transform(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Fit and return the training embedding.

        Args:
            X: Data of shape ``(n_samples, n_features)``.

        Returns:
            Embedding of shape ``(n_samples, n_components)``.
        """
        self.fit(X)
        return require_fitted(self.embedding_, "LLEAlgorithm")
