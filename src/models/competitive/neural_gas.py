"""Growing Neural Gas: incremental vector quantisation that learns the data's topology.

Reference: "A Growing Neural Gas Network Learns Topologies", Advances in Neural Information Processing Systems 7
(NIPS 1994), pp. 625-632, 1995.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ...exceptions import ConfigurationError
from ..helper._validation import as_float_matrix, check_n_features, check_positive, require_fitted


class GrowingNeuralGas:
    """Growing Neural Gas (GNG).

    For each input signal ``xi``:

    1. find the nearest unit ``s1`` and the second-nearest ``s2``;
    2. age every edge emanating from ``s1`` by one and add ``||w_s1 - xi||^2`` to the error of ``s1``;
    3. move ``s1`` by ``eps_b (xi - w_s1)`` and its topological neighbours by ``eps_n (xi - w_n)``;
    4. create (or refresh to age 0) the edge ``s1 - s2`` (competitive Hebbian learning);
    5. remove edges older than ``a_max`` and then units left without edges;
    6. every ``lambda_`` signals insert a unit ``r`` halfway between the unit ``q`` with the largest error and its
       neighbour ``f`` with the largest error, replace edge ``q - f`` by ``q - r`` and ``r - f``, multiply the errors
       of ``q`` and ``f`` by ``alpha`` and give ``r`` the new error of ``q``;
    7. multiply every error by ``d``.

    Insertion stops once ``max_nodes`` units exist; adaptation continues. Defaults are the values used for the
    paper's simulations (``lambda_=100, eps_b=0.2, eps_n=0.006, alpha=0.5, a_max=50, d=0.995``).

    :meth:`predict` returns the connected-component label of the nearest unit, so disconnected parts of the
    learned graph act as clusters. :meth:`transform` returns the index of the nearest unit (vector quantisation).

    Attributes:
        nodes_: Unit positions of shape ``(n_nodes, n_features)``.
        edges_: Undirected edges as unit-index pairs of shape ``(n_edges, 2)`` with ``i < j``.
        ages_: Age of every edge, shape ``(n_edges,)``.
        errors_: Accumulated local error of every unit, shape ``(n_nodes,)``.
        component_labels_: Connected-component label of every unit.
        n_components_: Number of connected components of the graph.
        n_signals_: Number of input signals processed so far.
    """

    def __init__(
        self,
        max_nodes: int = 100,
        eps_b: float = 0.2,
        eps_n: float = 0.006,
        a_max: int = 50,
        lambda_: int = 100,
        alpha: float = 0.5,
        d: float = 0.995,
        n_epochs: int = 1,
        random_state: int | None = None,
    ) -> None:
        """Initialise Growing Neural Gas.

        Args:
            max_nodes: Maximum number of units (stops insertion).
            eps_b: Learning rate ``epsilon_b`` of the winner.
            eps_n: Learning rate ``epsilon_n`` of the winner's topological neighbours.
            a_max: Maximum edge age; older edges are removed.
            lambda_: Insert a unit every ``lambda_`` input signals.
            alpha: Error reduction factor for ``q`` and ``f`` on insertion.
            d: Global error decay factor applied after every signal.
            n_epochs: Passes over the data in :meth:`fit` (each in a fresh random order).
            random_state: Seed for the two initial units and the presentation order.

        Raises:
            ConfigurationError: On invalid hyperparameters.
        """
        if max_nodes < 2:
            raise ConfigurationError(f"max_nodes must be >= 2; got {max_nodes}.")
        if a_max < 1 or lambda_ < 1 or n_epochs < 1:
            raise ConfigurationError("a_max, lambda_ and n_epochs must be >= 1.")
        for name, value in (("eps_b", eps_b), ("eps_n", eps_n), ("alpha", alpha), ("d", d)):
            check_positive(value, name)
            if value > 1.0:
                raise ConfigurationError(f"{name} must be in (0, 1]; got {value}.")
        self.max_nodes = max_nodes
        self.eps_b = eps_b
        self.eps_n = eps_n
        self.a_max = a_max
        self.lambda_ = lambda_
        self.alpha = alpha
        self.d = d
        self.n_epochs = n_epochs
        self.random_state = random_state
        self._reset()

    def _reset(self) -> None:
        """Drop the learned graph."""
        self._W: NDArray[np.float64] | None = None
        self._active = np.zeros(self.max_nodes, dtype=bool)
        self._E = np.zeros(self.max_nodes)
        self._age = np.full((self.max_nodes, self.max_nodes), -1, dtype=np.int64)
        self._rng = np.random.default_rng(self.random_state)
        self.n_signals_ = 0
        self.nodes_: NDArray[np.float64] | None = None
        self.edges_: NDArray[np.int_] | None = None
        self.ages_: NDArray[np.int_] | None = None
        self.errors_: NDArray[np.float64] | None = None
        self.component_labels_: NDArray[np.int_] | None = None
        self.n_components_ = 0

    # --------------------------------------------------------------- learning
    def _initialise(self, X: NDArray[np.float64]) -> None:
        """Start with two units placed on random input signals."""
        self._W = np.zeros((self.max_nodes, X.shape[1]))
        picks = self._rng.choice(X.shape[0], size=2, replace=X.shape[0] < 2)
        self._W[:2] = X[picks]
        self._active[:2] = True

    def _step(self, W: NDArray[np.float64], x: NDArray[np.float64]) -> None:
        """Adapt the unit positions ``W`` (updated in place) to one input signal (steps 2-9 of the paper)."""
        active = self._active
        age = self._age

        diff = W - x
        dist2 = np.einsum("ij,ij->i", diff, diff)
        dist2[~active] = np.inf
        s1 = int(np.argmin(dist2))
        err_s1 = dist2[s1]
        dist2[s1] = np.inf
        s2 = int(np.argmin(dist2))

        neighbours = np.flatnonzero(age[s1] >= 0)
        age[s1, neighbours] += 1
        age[neighbours, s1] += 1
        self._E[s1] += err_s1
        W[s1] -= self.eps_b * diff[s1]
        W[neighbours] -= self.eps_n * diff[neighbours]

        age[s1, s2] = 0
        age[s2, s1] = 0

        stale = neighbours[age[s1, neighbours] > self.a_max]
        if stale.size:
            age[s1, stale] = -1
            age[stale, s1] = -1
            isolated = stale[~np.any(age[stale] >= 0, axis=1)]
            if isolated.size:
                active[isolated] = False
                self._E[isolated] = 0.0

        self.n_signals_ += 1
        if self.n_signals_ % self.lambda_ == 0 and int(active.sum()) < self.max_nodes:
            self._insert(W)
        self._E *= self.d

    def _insert(self, W: NDArray[np.float64]) -> None:
        """Insert a unit between the highest-error unit and its highest-error neighbour."""
        errors = np.where(self._active, self._E, -np.inf)
        q = int(np.argmax(errors))
        neighbours = np.flatnonzero(self._age[q] >= 0)
        if neighbours.size == 0:
            return
        f = int(neighbours[np.argmax(self._E[neighbours])])
        r = int(np.flatnonzero(~self._active)[0])
        W[r] = 0.5 * (W[q] + W[f])
        self._active[r] = True
        self._age[r, :] = -1
        self._age[:, r] = -1
        self._age[q, f] = self._age[f, q] = -1
        self._age[q, r] = self._age[r, q] = 0
        self._age[f, r] = self._age[r, f] = 0
        self._E[q] *= self.alpha
        self._E[f] *= self.alpha
        self._E[r] = self._E[q]

    def _finalise(self) -> None:
        """Export the compact graph (nodes, edges, ages, errors, components)."""
        W = require_fitted(self._W, "GrowingNeuralGas")
        idx = np.flatnonzero(self._active)
        sub_age = self._age[np.ix_(idx, idx)]
        ii, jj = np.nonzero(np.triu(sub_age >= 0, k=1))
        self.nodes_ = W[idx].copy()
        self.edges_ = np.stack([ii, jj], axis=1).astype(np.int_)
        self.ages_ = sub_age[ii, jj].astype(np.int_)
        self.errors_ = self._E[idx].copy()
        n = idx.size
        graph = coo_matrix((np.ones(ii.size), (ii, jj)), shape=(n, n))
        self.n_components_, labels = connected_components(graph, directed=False)
        self.component_labels_ = labels.astype(np.int_)

    def partial_fit(self, X: NDArray[Any]) -> GrowingNeuralGas:
        """Present the rows of ``X`` in order as input signals, continuing from the current graph.

        Args:
            X: Signals of shape ``(n_samples, n_features)``.

        Returns:
            The updated estimator.
        """
        X_arr = as_float_matrix(X)
        if self._W is None:
            self._initialise(X_arr)
        W = require_fitted(self._W, "GrowingNeuralGas")
        check_n_features(X_arr, W.shape[1])
        for x in X_arr:
            self._step(W, x)
        self._finalise()
        return self

    def fit(self, X: NDArray[Any]) -> GrowingNeuralGas:
        """Grow a network from scratch with ``n_epochs`` randomly ordered passes over ``X``.

        Args:
            X: Signals of shape ``(n_samples, n_features)``.

        Returns:
            The fitted estimator.
        """
        self._reset()
        X_arr = as_float_matrix(X)
        self._initialise(X_arr)
        for _ in range(self.n_epochs):
            self.partial_fit(X_arr[self._rng.permutation(X_arr.shape[0])])
        return self

    # -------------------------------------------------------------- inference
    @property
    def n_nodes_(self) -> int:
        """Number of units in the network."""
        return int(self._active.sum())

    def _nearest(self, X: NDArray[Any]) -> tuple[NDArray[np.int_], NDArray[np.float64]]:
        """Return the nearest unit and the Euclidean distance to it for every row of ``X``."""
        nodes = require_fitted(self.nodes_, "GrowingNeuralGas")
        X_arr = as_float_matrix(X)
        check_n_features(X_arr, nodes.shape[1])
        sq = np.sum(X_arr * X_arr, axis=1)[:, None] + np.sum(nodes * nodes, axis=1)[None, :] - 2.0 * X_arr @ nodes.T
        nearest = np.argmin(sq, axis=1).astype(np.int_)
        dist = np.sqrt(np.maximum(sq[np.arange(X_arr.shape[0]), nearest], 0.0))
        return nearest, dist

    def transform(self, X: NDArray[Any]) -> NDArray[np.int_]:
        """Return the index of the nearest unit (the vector-quantisation code) of every sample.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            Unit indices into :attr:`nodes_`, shape ``(n_samples,)``.
        """
        return self._nearest(X)[0]

    def predict(self, X: NDArray[Any]) -> NDArray[np.int_]:
        """Return the connected-component label of the nearest unit.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            Component labels of shape ``(n_samples,)``.
        """
        labels = require_fitted(self.component_labels_, "GrowingNeuralGas")
        return labels[self._nearest(X)[0]]

    def fit_predict(self, X: NDArray[Any]) -> NDArray[np.int_]:
        """Fit and return the component label of every training sample.

        Args:
            X: Signals of shape ``(n_samples, n_features)``.

        Returns:
            Component labels of shape ``(n_samples,)``.
        """
        return self.fit(X).predict(X)

    def quantization_error(self, X: NDArray[Any]) -> float:
        """Mean Euclidean distance from each sample to its nearest unit.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            The mean quantisation error.
        """
        return float(np.mean(self._nearest(X)[1]))

    def adjacency(self) -> NDArray[np.bool_]:
        """Return the boolean adjacency matrix of the learned graph.

        Returns:
            Symmetric matrix of shape ``(n_nodes, n_nodes)``.

        Raises:
            DataError: If the model is not fitted.
        """
        edges = require_fitted(self.edges_, "GrowingNeuralGas")
        n = require_fitted(self.nodes_, "GrowingNeuralGas").shape[0]
        adj = np.zeros((n, n), dtype=bool)
        adj[edges[:, 0], edges[:, 1]] = True
        adj[edges[:, 1], edges[:, 0]] = True
        return adj
