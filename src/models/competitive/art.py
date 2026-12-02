"""Fuzzy ART and Fuzzy ARTMAP: incremental, stable-plastic category learning.

References:
    * "Fuzzy ART: Fast stable learning and categorization of analog patterns by an adaptive resonance system",
      Neural Networks 4(6):759-771, 1991, DOI 10.1016/0893-6080(91)90056-B (complement coding, fuzzy-AND choice,
      vigilance test, fast learning / fast-commit slow-recode).
    * "Fuzzy ARTMAP: A neural network architecture for incremental supervised learning of analog multidimensional
      maps", IEEE Transactions on Neural Networks 3(5):698-713, 1992, DOI 10.1109/72.159059 (map field and match
      tracking). The classifier here is the usual simplified form in which ART_b reduces to the class labels.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...exceptions import ConfigurationError, DataError
from ..helper._validation import as_float_matrix, check_n_features, check_positive, require_fitted

_RANGE_TOL = 1e-9


class FuzzyART:
    """Fuzzy ART with complement coding, fuzzy-AND choice, vigilance test and on-demand categories.

    For an input ``a`` in ``[0, 1]^M`` the network works on ``I = (a, 1 - a)`` (complement coding, so ``|I| = M``).
    Each committed category ``j`` holds a weight vector ``w_j``; uncommitted categories hold ``w = 1``.

    * Choice: ``T_j = |I ^ w_j| / (alpha + |w_j|)`` where ``^`` is the fuzzy AND (element-wise minimum) and ``|.|``
      the L1 norm. An uncommitted node competes with ``T_u = |I| / (alpha + dim(I))``.
    * Search: categories are tried in order of decreasing ``T_j`` (ties to the lowest index). Category ``J`` resonates
      if it passes the vigilance test ``|I ^ w_J| / |I| >= rho``; otherwise it is reset and the search continues.
      When the search reaches an uncommitted node, a new category is committed.
    * Learning: ``w_J <- beta * (I ^ w_J) + (1 - beta) * w_J``. New categories use fast commitment ``w = I``
      (the paper's fast-commit / slow-recode option), so ``beta = 1`` is plain fast learning.

    Weights therefore never increase element-wise, and with complement coding and fast learning the category boxes
    only grow, which gives stable learning: a second pass over the same data creates no new categories.

    :meth:`predict` labels a sample with the committed category of highest choice value, without learning.

    Attributes:
        weights_: Committed category weights, shape ``(n_categories, dim(I))``.
        n_categories_: Number of committed categories.
        labels_: Category of each training sample under the final weights (set by :meth:`fit`).
        n_rejected_: Samples left unlearned because ``max_categories`` was reached.
    """

    def __init__(
        self,
        rho: float = 0.75,
        alpha: float = 0.001,
        beta: float = 1.0,
        complement_coding: bool = True,
        max_categories: int | None = None,
        n_epochs: int = 1,
        normalize: bool = False,
        shuffle: bool = False,
        random_state: int | None = None,
    ) -> None:
        """Initialise Fuzzy ART.

        Args:
            rho: Vigilance ``rho`` in ``[0, 1]``. Higher values give more, smaller categories. With complement
                coding a category box ``R_j`` obeys ``|R_j| <= M (1 - rho)``.
            alpha: Choice parameter ``alpha > 0``; small values prefer the category that best fits the input.
            beta: Learning rate ``beta`` in ``(0, 1]``; ``1`` is fast learning.
            complement_coding: Present ``(a, 1 - a)`` instead of ``a`` (recommended; prevents category
                proliferation).
            max_categories: Upper bound on committed categories. Samples that would need a new category beyond it
                are left unlearned.
            n_epochs: Passes over the data in :meth:`fit`.
            normalize: Min-max scale features to ``[0, 1]`` using the range seen in the first :meth:`fit` or
                :meth:`partial_fit` call (later inputs are clipped). If ``False`` inputs must already be in
                ``[0, 1]``.
            shuffle: Shuffle the presentation order in every :meth:`fit` epoch.
            random_state: Seed for shuffling.

        Raises:
            ConfigurationError: On invalid hyperparameters.
        """
        if not 0.0 <= rho <= 1.0:
            raise ConfigurationError(f"rho (vigilance) must be in [0, 1]; got {rho}.")
        check_positive(alpha, "alpha")
        if not 0.0 < beta <= 1.0:
            raise ConfigurationError(f"beta (learning rate) must be in (0, 1]; got {beta}.")
        if max_categories is not None and max_categories < 1:
            raise ConfigurationError(f"max_categories must be >= 1 or None; got {max_categories}.")
        if n_epochs < 1:
            raise ConfigurationError(f"n_epochs must be >= 1; got {n_epochs}.")
        self.rho = rho
        self.alpha = alpha
        self.beta = beta
        self.complement_coding = complement_coding
        self.max_categories = max_categories
        self.n_epochs = n_epochs
        self.normalize = normalize
        self.shuffle = shuffle
        self.random_state = random_state
        self._reset()

    def _reset(self) -> None:
        """Forget all categories and scaling information."""
        self._W = np.empty((0, 0))
        self._norms = np.empty(0)
        self.n_categories_ = 0
        self.n_features_in_: int | None = None
        self.data_min_: NDArray[np.float64] | None = None
        self.data_range_: NDArray[np.float64] | None = None
        self.labels_: NDArray[np.int_] | None = None
        self.n_rejected_ = 0
        self._rng = np.random.default_rng(self.random_state)

    @property
    def weights_(self) -> NDArray[np.float64]:
        """Committed category weights of shape ``(n_categories, dim(I))``."""
        return self._W[: self.n_categories_].copy()

    # ----------------------------------------------------------------- inputs
    def _prepare(self, X: NDArray[Any], first_call: bool) -> NDArray[np.float64]:
        """Validate, optionally scale and complement-code the inputs."""
        X_arr = as_float_matrix(X)
        if first_call:
            self.n_features_in_ = X_arr.shape[1]
            if self.normalize:
                self.data_min_ = X_arr.min(axis=0)
                span = X_arr.max(axis=0) - self.data_min_
                self.data_range_ = np.where(span > 0, span, 1.0)
        check_n_features(X_arr, require_fitted(self.n_features_in_, type(self).__name__))
        if self.normalize:
            lo = require_fitted(self.data_min_, type(self).__name__)
            span = require_fitted(self.data_range_, type(self).__name__)
            X_arr = np.clip((X_arr - lo) / span, 0.0, 1.0)
        elif X_arr.min() < -_RANGE_TOL or X_arr.max() > 1.0 + _RANGE_TOL:
            raise DataError("Fuzzy ART inputs must lie in [0, 1]; scale them first or pass normalize=True.")
        X_arr = np.clip(X_arr, 0.0, 1.0)
        return self.complement_code(X_arr) if self.complement_coding else X_arr

    @staticmethod
    def complement_code(X: NDArray[Any]) -> NDArray[np.float64]:
        """Complement-code inputs in ``[0, 1]^M``: ``I = (a, 1 - a)``, so every row has ``|I| = M``.

        Args:
            X: Inputs of shape ``(n_samples, M)`` with entries in ``[0, 1]``.

        Returns:
            Coded inputs of shape ``(n_samples, 2 M)``.
        """
        X_arr = np.asarray(X, dtype=np.float64)
        return np.hstack([X_arr, 1.0 - X_arr])

    # --------------------------------------------------------------- learning
    def _commit(self, I: NDArray[np.float64]) -> int:
        """Commit a new category with fast commitment ``w = I``; return its index."""
        n = self.n_categories_
        if self._W.shape[0] == n:
            capacity = max(8, 2 * n)
            grown = np.ones((capacity, I.size))
            if n > 0:
                grown[:n] = self._W[:n]
            self._W = grown
            norms = np.zeros(capacity)
            norms[:n] = self._norms[:n]
            self._norms = norms
        self._W[n] = I
        self._norms[n] = I.sum()
        self.n_categories_ = n + 1
        return n

    def _learn(self, J: int, I: NDArray[np.float64]) -> None:
        """Apply the learning rule to category ``J``."""
        self._W[J] = self.beta * np.minimum(I, self._W[J]) + (1.0 - self.beta) * self._W[J]
        self._norms[J] = float(self._W[J].sum())

    def _ranked_candidates(self, I: NDArray[np.float64]) -> tuple[NDArray[np.int_], NDArray[np.float64]]:
        """Return the committed categories that out-compete an uncommitted node, best first, with match values.

        Categories with ``T_j`` below ``T_u`` are never reached by the search, because the uncommitted node wins the
        competition before them and is always accepted.
        """
        n = self.n_categories_
        if n == 0:
            return np.empty(0, dtype=np.int_), np.empty(0)
        size_i = float(I.sum())
        inter_norm = np.minimum(self._W[:n], I).sum(axis=1)
        choice = inter_norm / (self.alpha + self._norms[:n])
        match = inter_norm / size_i if size_i > 0 else np.ones(n)
        t_uncommitted = size_i / (self.alpha + I.size)
        order = np.argsort(-choice, kind="stable")
        order = order[choice[order] >= t_uncommitted]
        return order.astype(np.int_), match

    def _present(self, I: NDArray[np.float64]) -> int:
        """Run search, resonance and learning for one coded input; return the resonating category or ``-1``."""
        order, match = self._ranked_candidates(I)
        for J in order:
            if match[J] >= self.rho:
                self._learn(int(J), I)
                return int(J)
        if self.max_categories is not None and self.n_categories_ >= self.max_categories:
            self.n_rejected_ += 1
            return -1
        return self._commit(I)

    def partial_fit(self, X: NDArray[Any]) -> FuzzyART:
        """Learn from a batch of samples in order, keeping all existing categories (one pass).

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            The updated estimator.
        """
        coded = self._prepare(X, first_call=self.n_features_in_ is None)
        rejected_before = self.n_rejected_
        for row in coded:
            self._present(row)
        self._warn_rejected(rejected_before)
        return self

    def _warn_rejected(self, rejected_before: int) -> None:
        """Warn when samples were dropped because ``max_categories`` was reached."""
        if self.n_rejected_ > rejected_before:
            warnings.warn(
                f"Fuzzy ART reached max_categories={self.max_categories}; "
                f"{self.n_rejected_ - rejected_before} samples were not learned.",
                RuntimeWarning,
                stacklevel=3,
            )

    def fit(self, X: NDArray[Any]) -> FuzzyART:
        """Learn categories from scratch with ``n_epochs`` passes over ``X``.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            The fitted estimator.
        """
        self._reset()
        X_arr = as_float_matrix(X)
        for _ in range(self.n_epochs):
            order = self._rng.permutation(X_arr.shape[0]) if self.shuffle else np.arange(X_arr.shape[0])
            self.partial_fit(X_arr[order])
        self.labels_ = self.predict(X_arr)
        return self

    # -------------------------------------------------------------- inference
    def choice_values(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Return the choice function ``T_j`` of every committed category.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            Array of shape ``(n_samples, n_categories)``.

        Raises:
            DataError: If no category has been learned yet.
        """
        if self.n_categories_ == 0:
            raise DataError(f"{type(self).__name__} is not fitted yet; call fit() first.")
        coded = self._prepare(X, first_call=False)
        W = self._W[: self.n_categories_]
        inter = np.minimum(coded[:, None, :], W[None, :, :]).sum(axis=2)
        return inter / (self.alpha + self._norms[: self.n_categories_][None, :])

    def predict(self, X: NDArray[Any]) -> NDArray[np.int_]:
        """Label samples with their highest-choice category (no learning, no vigilance reset).

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            Integer category indices of shape ``(n_samples,)``.
        """
        return np.argmax(self.choice_values(X), axis=1).astype(np.int_)

    def fit_predict(self, X: NDArray[Any]) -> NDArray[np.int_]:
        """Fit and return the category of each training sample.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            Integer category indices of shape ``(n_samples,)``.
        """
        self.fit(X)
        return require_fitted(self.labels_, type(self).__name__)


class FuzzyARTMAP(FuzzyART):
    """Fuzzy ARTMAP classifier: a Fuzzy ART module (ART_a) plus a map field from categories to class labels.

    Training presents ``(a, y)`` pairs. ART_a starts every input at the baseline vigilance ``rho`` and searches as in
    Fuzzy ART. When the resonating category ``J`` is already mapped to a different class (a map-field mismatch),
    *match tracking* raises the ART_a vigilance to ``|I ^ w_J| / |I| + epsilon`` and the search continues, so only
    categories that match the input strictly better can be chosen next. If the search reaches an uncommitted node, a
    new category is committed with ``w = I`` and mapped to ``y``. A correct resonance updates ``w_J`` with the Fuzzy
    ART learning rule.

    In prediction, the class of the committed category with the highest choice value is returned.

    Attributes:
        category_labels_: Class index (into :attr:`classes_`) of every committed category.
        classes_: Sorted unique class labels seen during training.
    """

    def __init__(
        self,
        rho: float = 0.0,
        alpha: float = 0.001,
        beta: float = 1.0,
        epsilon: float = 0.001,
        complement_coding: bool = True,
        max_categories: int | None = None,
        n_epochs: int = 1,
        normalize: bool = False,
        shuffle: bool = False,
        random_state: int | None = None,
    ) -> None:
        """Initialise Fuzzy ARTMAP.

        Args:
            rho: Baseline ART_a vigilance ``rho_a_bar`` (the paper's default ``0`` gives the most compressed code).
            alpha: Choice parameter ``alpha > 0``.
            beta: ART_a learning rate in ``(0, 1]`` (``1`` is fast learning).
            epsilon: Match-tracking increment added to the match value on a map-field mismatch.
            complement_coding: Complement-code the inputs.
            max_categories: Upper bound on ART_a categories.
            n_epochs: Training passes in :meth:`fit`.
            normalize: Min-max scale features to ``[0, 1]`` with the range of the first training batch.
            shuffle: Shuffle the presentation order in every :meth:`fit` epoch.
            random_state: Seed for shuffling.

        Raises:
            ConfigurationError: On invalid hyperparameters.
        """
        super().__init__(
            rho=rho,
            alpha=alpha,
            beta=beta,
            complement_coding=complement_coding,
            max_categories=max_categories,
            n_epochs=n_epochs,
            normalize=normalize,
            shuffle=shuffle,
            random_state=random_state,
        )
        check_positive(epsilon, "epsilon")
        self.epsilon = epsilon

    def _reset(self) -> None:
        """Forget categories, map field and classes."""
        super()._reset()
        self.category_labels_: NDArray[np.int_] = np.empty(0, dtype=np.int_)
        self.classes_: NDArray[Any] | None = None
        self.n_match_tracking_ = 0

    def _map(self, J: int, label: int) -> None:
        """Map category ``J`` to class index ``label`` in the map field."""
        if self.category_labels_.size <= J:
            grown = np.full(max(8, 2 * (J + 1)), -1, dtype=np.int_)
            grown[: self.category_labels_.size] = self.category_labels_
            self.category_labels_ = grown
        self.category_labels_[J] = label

    def _present_supervised(self, I: NDArray[np.float64], label: int) -> int:
        """Search with match tracking for one coded input and its class index; return the category or ``-1``."""
        order, match = self._ranked_candidates(I)
        rho_a = self.rho
        for J in order:
            j = int(J)
            if match[j] < rho_a:
                continue  # ART_a reset.
            if self.category_labels_[j] == label:
                self._learn(j, I)
                return j
            rho_a = float(match[j]) + self.epsilon  # Match tracking.
            self.n_match_tracking_ += 1
        if self.max_categories is not None and self.n_categories_ >= self.max_categories:
            self.n_rejected_ += 1
            return -1
        j = self._commit(I)
        self._map(j, label)
        return j

    def _encode_labels(self, y: NDArray[Any], first_call: bool) -> NDArray[np.int_]:
        """Map raw labels to class indices, extending :attr:`classes_` with unseen labels."""
        y_arr = np.asarray(y).reshape(-1)
        if first_call or self.classes_ is None:
            self.classes_ = np.unique(y_arr)
        else:
            unseen = np.setdiff1d(np.unique(y_arr), self.classes_)
            if unseen.size:
                # Re-index the map field so class indices stay sorted.
                old_classes = self.classes_
                self.classes_ = np.union1d(old_classes, unseen)
                n = self.n_categories_
                remapped = np.searchsorted(self.classes_, old_classes[self.category_labels_[:n]])
                self.category_labels_[:n] = remapped
        return np.searchsorted(self.classes_, y_arr).astype(np.int_)

    def partial_fit(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> FuzzyARTMAP:
        """Learn from labelled samples in order, keeping existing categories (one pass).

        Args:
            X: Samples of shape ``(n_samples, n_features)``.
            y: Class labels of shape ``(n_samples,)``.

        Returns:
            The updated estimator.

        Raises:
            DataError: If ``y`` is missing or its length does not match ``X``.
        """
        if y is None:
            raise DataError("FuzzyARTMAP is supervised; partial_fit needs labels y.")
        first_call = self.n_features_in_ is None
        coded = self._prepare(X, first_call=first_call)
        if np.asarray(y).reshape(-1).shape[0] != coded.shape[0]:
            raise DataError(f"X has {coded.shape[0]} samples but y has {np.asarray(y).size} labels.")
        labels = self._encode_labels(y, first_call)
        rejected_before = self.n_rejected_
        for row, label in zip(coded, labels):
            self._present_supervised(row, int(label))
        self._warn_rejected(rejected_before)
        return self

    def fit(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> FuzzyARTMAP:
        """Train from scratch with ``n_epochs`` passes over ``(X, y)``.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.
            y: Class labels of shape ``(n_samples,)``.

        Returns:
            The fitted estimator.

        Raises:
            DataError: If ``y`` is missing or its length does not match ``X``.
        """
        if y is None:
            raise DataError("FuzzyARTMAP is supervised; fit needs labels y.")
        X_arr = as_float_matrix(X)
        y_arr = np.asarray(y).reshape(-1)
        if y_arr.shape[0] != X_arr.shape[0]:
            raise DataError(f"X has {X_arr.shape[0]} samples but y has {y_arr.shape[0]} labels.")
        self._reset()
        for _ in range(self.n_epochs):
            order = self._rng.permutation(X_arr.shape[0]) if self.shuffle else np.arange(X_arr.shape[0])
            self.partial_fit(X_arr[order], y_arr[order])
        self.labels_ = super().predict(X_arr)
        return self

    def predict(self, X: NDArray[Any]) -> NDArray[Any]:
        """Predict the class label of the highest-choice ART_a category.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            Predicted labels of shape ``(n_samples,)``, drawn from :attr:`classes_`.
        """
        classes = require_fitted(self.classes_, "FuzzyARTMAP")
        categories = super().predict(X)
        return classes[self.category_labels_[categories]]

    def predict_category(self, X: NDArray[Any]) -> NDArray[np.int_]:
        """Return the winning ART_a category of every sample.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.

        Returns:
            Category indices of shape ``(n_samples,)``.
        """
        return super().predict(X)

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        """Classification accuracy on ``(X, y)``.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.
            y: True labels of shape ``(n_samples,)``.

        Returns:
            Fraction of correctly classified samples.
        """
        return float(np.mean(self.predict(X) == np.asarray(y).reshape(-1)))

    def fit_predict(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[Any]:
        """Fit on ``(X, y)`` and return the predicted training labels.

        Args:
            X: Samples of shape ``(n_samples, n_features)``.
            y: Class labels of shape ``(n_samples,)``.

        Returns:
            Predicted labels of shape ``(n_samples,)``.
        """
        return self.fit(X, y).predict(X)
