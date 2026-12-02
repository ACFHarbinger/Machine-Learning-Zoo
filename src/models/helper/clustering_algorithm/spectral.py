"""Spectral clustering with the symmetric normalised graph Laplacian.

Reference: "A Tutorial on Spectral Clustering", Statistics and Computing 17(4), 2007, arXiv:0711.0189
(the normalised algorithm with ``L_sym`` and row normalisation, section 4).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ....exceptions import ConfigurationError, DataError
from .._validation import as_float_matrix, check_n_features, check_positive, require_fitted
from .kmeans import KMeansAlgorithm

AffinityKind = Literal["nearest_neighbors", "rbf", "precomputed"]
EigenSolver = Literal["auto", "dense", "arpack"]

_DENSE_LIMIT = 2000


class SpectralClusteringAlgorithm:
    """Normalised spectral clustering (``L_sym`` variant with row normalisation).

    The algorithm builds a similarity graph ``W`` over the samples, forms the symmetric normalised Laplacian
    ``L_sym = I - D^{-1/2} W D^{-1/2}``, takes the eigenvectors of its ``k`` smallest eigenvalues as the columns of
    ``U``, normalises every row of ``U`` to unit length and clusters the rows with k-means. Because the grouping is
    decided on the graph, non-convex clusters such as concentric circles or interleaved moons are separated.

    Spectral clustering is transductive. :meth:`predict` on new points returns the label of the nearest training
    point (Euclidean), which is exact for the training set itself.

    Attributes:
        labels_: Cluster label of each training sample.
        embedding_: Row-normalised spectral embedding ``T`` of shape ``(n_samples, n_clusters)``.
        eigenvalues_: The ``n_clusters`` smallest eigenvalues of ``L_sym`` in ascending order.
        affinity_matrix_: The similarity graph ``W`` (sparse for ``nearest_neighbors``, dense otherwise).
    """

    def __init__(
        self,
        n_clusters: int = 8,
        affinity: AffinityKind = "nearest_neighbors",
        n_neighbors: int = 10,
        mutual: bool = False,
        gamma: float = 1.0,
        eigen_solver: EigenSolver = "auto",
        n_init: int = 10,
        random_state: int | None = None,
    ) -> None:
        """Initialise spectral clustering.

        Args:
            n_clusters: Number of clusters ``k`` (also the number of eigenvectors kept).
            affinity: ``"nearest_neighbors"`` builds a kNN connectivity graph; ``"rbf"`` a fully connected Gaussian
                graph ``exp(-gamma * ||x_i - x_j||^2)``; ``"precomputed"`` treats the input to :meth:`fit` as ``W``.
            n_neighbors: Neighbours per point for the kNN graph.
            mutual: Use the mutual kNN graph (edge only if each point is among the other's neighbours) instead of
                the symmetric "either" kNN graph.
            gamma: RBF kernel width for ``affinity="rbf"``.
            eigen_solver: ``"dense"`` (LAPACK), ``"arpack"`` (sparse Lanczos) or ``"auto"`` (dense up to 2000
                samples).
            n_init: Number of k-means restarts on the spectral embedding.
            random_state: Seed for the eigen solver start vector and k-means.

        Raises:
            ConfigurationError: On invalid hyperparameters.
        """
        if n_clusters < 1:
            raise ConfigurationError(f"n_clusters must be >= 1; got {n_clusters}.")
        if affinity not in ("nearest_neighbors", "rbf", "precomputed"):
            raise ConfigurationError(f"Unknown affinity {affinity!r}; use 'nearest_neighbors', 'rbf' or 'precomputed'.")
        if eigen_solver not in ("auto", "dense", "arpack"):
            raise ConfigurationError(f"Unknown eigen_solver {eigen_solver!r}; use 'auto', 'dense' or 'arpack'.")
        if n_neighbors < 1:
            raise ConfigurationError(f"n_neighbors must be >= 1; got {n_neighbors}.")
        check_positive(gamma, "gamma")
        self.n_clusters = n_clusters
        self.affinity = affinity
        self.n_neighbors = n_neighbors
        self.mutual = mutual
        self.gamma = gamma
        self.eigen_solver = eigen_solver
        self.n_init = n_init
        self.random_state = random_state

        self.labels_: NDArray[np.int_] | None = None
        self.embedding_: NDArray[np.float64] | None = None
        self.eigenvalues_: NDArray[np.float64] | None = None
        self.affinity_matrix_: NDArray[np.float64] | scipy.sparse.csr_matrix | None = None
        self._X_fit: NDArray[np.float64] | None = None
        self._tree: cKDTree | None = None

    # ------------------------------------------------------------------ graph
    def _build_affinity(self, X: NDArray[np.float64]) -> NDArray[np.float64] | scipy.sparse.csr_matrix:
        """Build the similarity graph ``W`` from the samples."""
        n = X.shape[0]
        if self.affinity == "precomputed":
            if X.shape[0] != X.shape[1]:
                raise DataError(f"Precomputed affinity must be square; got shape {X.shape}.")
            if np.any(X < 0):
                raise DataError("Precomputed affinity must be non-negative.")
            W = 0.5 * (X + X.T)
            np.fill_diagonal(W, 0.0)
            return W
        if self.affinity == "rbf":
            sq = np.sum(X * X, axis=1)
            d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * X @ X.T, 0.0)
            W = np.exp(-self.gamma * d2)
            np.fill_diagonal(W, 0.0)
            return W
        k = min(self.n_neighbors, n - 1)
        if k < 1:
            raise DataError("The kNN graph needs at least 2 samples.")
        _, idx = cKDTree(X).query(X, k=k + 1)
        rows = np.repeat(np.arange(n), k)
        cols = idx[:, 1:].reshape(-1)
        A = scipy.sparse.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
        W_sp = A.minimum(A.T) if self.mutual else A.maximum(A.T)
        W_sp = scipy.sparse.csr_matrix(W_sp)
        W_sp.setdiag(0.0)
        W_sp.eliminate_zeros()
        return W_sp

    def _spectral_embedding(
        self, W: NDArray[np.float64] | scipy.sparse.csr_matrix
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the ``k`` smallest eigenpairs of ``L_sym`` as ``(eigenvalues, eigenvectors)``."""
        n = W.shape[0]
        k = self.n_clusters
        if k > n:
            raise DataError(f"n_clusters={k} exceeds the number of samples {n}.")
        degree = np.asarray(W.sum(axis=1)).reshape(-1)
        inv_sqrt = np.zeros_like(degree)
        positive = degree > 0
        inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])

        solver = self.eigen_solver
        if solver == "auto":
            solver = "dense" if n <= _DENSE_LIMIT or k >= n - 1 else "arpack"

        # The k smallest eigenvalues of L_sym are 1 - (the k largest eigenvalues of D^-1/2 W D^-1/2).
        if solver == "dense":
            M = W.toarray() if scipy.sparse.issparse(W) else np.array(W, dtype=np.float64)
            M = inv_sqrt[:, None] * M * inv_sqrt[None, :]
            mu, vecs = scipy.linalg.eigh(M, subset_by_index=[n - k, n - 1])
        else:
            D = scipy.sparse.diags(inv_sqrt)
            W_sp = scipy.sparse.csr_matrix(W)
            M_sp = D @ W_sp @ D
            v0 = np.random.default_rng(self.random_state).uniform(-1.0, 1.0, size=n)
            mu, vecs = scipy.sparse.linalg.eigsh(M_sp, k=k, which="LA", v0=v0)
            order = np.argsort(mu)
            mu, vecs = mu[order], vecs[:, order]
        lam = 1.0 - mu[::-1]
        return lam, np.ascontiguousarray(vecs[:, ::-1])

    # -------------------------------------------------------------- estimator
    def fit(self, X: NDArray[Any]) -> SpectralClusteringAlgorithm:
        """Fit spectral clustering.

        Args:
            X: Samples of shape ``(n_samples, n_features)`` or, for ``affinity="precomputed"``, a symmetric
                non-negative affinity matrix of shape ``(n_samples, n_samples)``.

        Returns:
            The fitted estimator.
        """
        X_arr = as_float_matrix(X, min_samples=2)
        W = self._build_affinity(X_arr)
        eigenvalues, U = self._spectral_embedding(W)
        norms = np.linalg.norm(U, axis=1, keepdims=True)
        T = U / np.maximum(norms, np.finfo(np.float64).tiny)

        kmeans = KMeansAlgorithm(n_clusters=self.n_clusters, n_init=self.n_init, random_state=self.random_state)
        self.labels_ = np.asarray(kmeans.fit_predict(T), dtype=np.int_)
        self.embedding_ = T
        self.eigenvalues_ = eigenvalues
        self.affinity_matrix_ = W
        if self.affinity != "precomputed":
            self._X_fit = X_arr
            self._tree = cKDTree(X_arr)
        return self

    def predict(self, X: NDArray[Any]) -> NDArray[np.int_]:
        """Label new points with the cluster of their nearest training sample.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            Integer cluster labels of shape ``(n_samples,)``.

        Raises:
            DataError: If the model is not fitted, or was fitted on a precomputed affinity.
        """
        labels = require_fitted(self.labels_, "SpectralClusteringAlgorithm")
        if self._tree is None or self._X_fit is None:
            raise DataError("predict() needs the training samples; it is unavailable with affinity='precomputed'.")
        X_arr = as_float_matrix(X)
        check_n_features(X_arr, self._X_fit.shape[1])
        _, nearest = self._tree.query(X_arr, k=1)
        return labels[np.asarray(nearest, dtype=np.int_)]

    def fit_predict(self, X: NDArray[Any]) -> NDArray[np.int_]:
        """Fit and return the training labels.

        Args:
            X: Samples (or a precomputed affinity matrix).

        Returns:
            Integer cluster labels of shape ``(n_samples,)``.
        """
        self.fit(X)
        return require_fitted(self.labels_, "SpectralClusteringAlgorithm")
