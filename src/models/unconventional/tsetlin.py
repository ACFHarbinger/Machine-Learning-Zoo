"""Multiclass Tsetlin Machine.

Teams of integer-state Tsetlin automata decide, for every literal (a boolean feature ``x_k`` or its
negation ``NOT x_k``), whether it is *included* in a conjunctive clause. Half of each class's clauses vote
for the class (positive polarity) and half against it (negative polarity); the summed vote is clipped to
``[-T, T]``. Learning is driven by stochastic Type I feedback (recognise frequent patterns, controlled by
the specificity ``s``) and Type II feedback (reject false positives). No gradients and no floating-point
weights are involved: the whole model is the integer automaton state tensor.

Reference:
    The Tsetlin Machine - A Game Theoretic Bandit Driven Approach to Optimal Pattern Recognition with
    Propositional Logic (2018), arXiv:1804.01508.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from ...exceptions import ConfigurationError, DataError
from ...utils.registry import register_model
from ..mac.base import ClassicalModel
from ._utils import SeedLike, as_generator, check_2d, to_numpy

__all__ = ["Booleanizer", "TsetlinMachine", "TsetlinMachineModel", "booleanize"]


class Booleanizer:
    """Turn real-valued features into bits with fixed thresholds or a thermometer code.

    With ``n_bits = 1`` every feature becomes one bit ``x > threshold`` (default threshold: the training
    median). With ``n_bits = b > 1`` each feature becomes a thermometer code of ``b`` bits
    ``x > q_1, ..., x > q_b`` at the ``1/(b+1), ..., b/(b+1)`` training quantiles, so neighbouring values share
    most bits. Output column ``f * n_bits + j`` holds bit ``j`` of feature ``f``.

    Attributes:
        thresholds_: Array of shape ``(n_features, n_bits)`` with the fitted thresholds.
    """

    def __init__(self, n_bits: int = 1, thresholds: float | Sequence[float] | np.ndarray | None = None) -> None:
        """Create a booleanizer.

        Args:
            n_bits: Number of thermometer bits per feature (1 = single threshold).
            thresholds: Optional fixed thresholds: a scalar, one value per feature, or an array of shape
                ``(n_features, n_bits)``. ``None`` fits quantile thresholds on the data.

        Raises:
            ConfigurationError: If ``n_bits < 1``.
        """
        if n_bits < 1:
            raise ConfigurationError(f"n_bits must be >= 1, got {n_bits}.")
        self.n_bits = int(n_bits)
        self.thresholds = thresholds
        self.thresholds_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> Booleanizer:
        """Fit the thresholds.

        Args:
            X: Real-valued data of shape ``(n_samples, n_features)``.

        Returns:
            ``self``.

        Raises:
            DataError: If explicit thresholds do not match the number of features.
        """
        X = check_2d(X)
        n_features = X.shape[1]
        if self.thresholds is None:
            qs = np.arange(1, self.n_bits + 1) / (self.n_bits + 1)
            self.thresholds_ = np.quantile(X, qs, axis=0).T.reshape(n_features, self.n_bits)
            return self
        thr = np.asarray(self.thresholds, dtype=np.float64)
        if thr.ndim == 0:
            thr = np.full((n_features, self.n_bits), float(thr))
        elif thr.ndim == 1:
            if thr.shape[0] != n_features:
                raise DataError(f"Expected {n_features} thresholds, got {thr.shape[0]}.")
            thr = np.repeat(thr[:, None], self.n_bits, axis=1)
        elif thr.shape != (n_features, self.n_bits):
            raise DataError(f"thresholds must have shape {(n_features, self.n_bits)}, got {thr.shape}.")
        self.thresholds_ = np.sort(thr, axis=1)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Booleanize ``X``.

        Args:
            X: Real-valued data of shape ``(n_samples, n_features)``.

        Returns:
            ``uint8`` array of shape ``(n_samples, n_features * n_bits)``.

        Raises:
            DataError: If called before :meth:`fit` or with the wrong number of features.
        """
        if self.thresholds_ is None:
            raise DataError("Booleanizer is not fitted; call fit() first.")
        X = check_2d(X)
        if X.shape[1] != self.thresholds_.shape[0]:
            raise DataError(f"Expected {self.thresholds_.shape[0]} features, got {X.shape[1]}.")
        bits = X[:, :, None] > self.thresholds_[None, :, :]
        return bits.reshape(X.shape[0], -1).astype(np.uint8)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit the thresholds and booleanize ``X``.

        Args:
            X: Real-valued data of shape ``(n_samples, n_features)``.

        Returns:
            ``uint8`` array of shape ``(n_samples, n_features * n_bits)``.
        """
        return self.fit(X).transform(X)


def booleanize(
    X: np.ndarray,
    thresholds: float | Sequence[float] | np.ndarray | None = None,
    n_bits: int = 1,
) -> np.ndarray:
    """Booleanize real features with thresholds or a thermometer code (see :class:`Booleanizer`).

    Args:
        X: Real-valued data of shape ``(n_samples, n_features)``.
        thresholds: Fixed thresholds (scalar, per feature, or ``(n_features, n_bits)``); ``None`` uses
            training quantiles of ``X`` itself.
        n_bits: Thermometer bits per feature.

    Returns:
        ``uint8`` array of shape ``(n_samples, n_features * n_bits)``.
    """
    return Booleanizer(n_bits=n_bits, thresholds=thresholds).fit_transform(X)


class TsetlinMachine:
    """Multiclass Tsetlin Machine with vectorised Type I / Type II feedback.

    The automaton state tensor ``ta_state_`` has shape ``(n_classes, n_clauses, 2 * n_features)``; entry
    ``[c, j, k]`` is the state of the automaton deciding literal ``k`` of clause ``j`` of class ``c``,
    where literals ``0..F-1`` are ``x_0..x_{F-1}`` and literals ``F..2F-1`` are their negations. States
    ``1..N`` mean *exclude*, ``N+1..2N`` mean *include* (``N = n_states``). Even-indexed clauses have
    positive polarity, odd-indexed clauses negative polarity.

    Training follows the multiclass scheme of the reference: for each sample the target class is updated
    towards output 1 and one randomly drawn other class towards output 0. A clause of a class receives
    feedback with probability ``(T - clip(v)) / 2T`` (target) or ``(T + clip(v)) / 2T`` (other class),
    where ``v`` is that class's vote sum; positive clauses of the target class and negative clauses of the
    other class get Type I feedback, the rest Type II. During learning an empty clause outputs 1; at
    inference it outputs 0.

    Attributes:
        classes_: Sorted class labels.
        n_features_: Number of boolean input features (after booleanization).
        ta_state_: Integer automaton states, shape ``(n_classes, n_clauses, 2 * n_features_)``.
        polarity_: ``+1`` / ``-1`` per clause, shape ``(n_clauses,)``.
    """

    def __init__(
        self,
        n_clauses: int = 20,
        T: int = 15,
        s: float = 3.9,
        n_states: int = 100,
        n_epochs: int = 50,
        boost_true_positive_feedback: bool = False,
        booleanizer: Booleanizer | None = None,
        seed: SeedLike = None,
    ) -> None:
        """Create a Tsetlin Machine.

        Args:
            n_clauses: Clauses per class (even; half positive, half negative polarity).
            T: Vote-sum clipping threshold; also sets the feedback probability.
            s: Specificity (> 1). Larger ``s`` makes clauses include more literals.
            n_states: Number of states per action ``N``; each automaton has ``2N`` states.
            n_epochs: Training epochs used by :meth:`fit`.
            boost_true_positive_feedback: If True, Type I feedback includes true literals with probability 1
                instead of ``(s - 1) / s``.
            booleanizer: Optional :class:`Booleanizer` applied to inputs; without it inputs must be 0/1.
            seed: Integer seed or ``np.random.Generator``; the global RNG is never used.

        Raises:
            ConfigurationError: On invalid hyperparameters.
        """
        if n_clauses < 2 or n_clauses % 2:
            raise ConfigurationError(f"n_clauses must be an even number >= 2, got {n_clauses}.")
        if T < 1:
            raise ConfigurationError(f"T must be >= 1, got {T}.")
        if s <= 1.0:
            raise ConfigurationError(f"s must be > 1, got {s}.")
        if n_states < 1:
            raise ConfigurationError(f"n_states must be >= 1, got {n_states}.")
        self.n_clauses = int(n_clauses)
        self.T = int(T)
        self.s = float(s)
        self.n_states = int(n_states)
        self.n_epochs = int(n_epochs)
        self.boost_true_positive_feedback = bool(boost_true_positive_feedback)
        self.booleanizer = booleanizer
        self.seed = seed
        self._rng = as_generator(seed)
        self.classes_: np.ndarray | None = None
        self.n_features_: int | None = None
        self.ta_state_: np.ndarray | None = None
        self.polarity_ = np.where(np.arange(self.n_clauses) % 2 == 0, 1, -1).astype(np.int32)

    # ------------------------------------------------------------------ input handling
    def _literals(self, X: np.ndarray, fit_booleanizer: bool = False) -> np.ndarray:
        """Return the boolean literal matrix ``[X, 1 - X]`` of shape ``(n, 2F)``."""
        if self.booleanizer is not None:
            if fit_booleanizer or self.booleanizer.thresholds_ is None:
                self.booleanizer.fit(X)
            bits = self.booleanizer.transform(X)
        else:
            arr = to_numpy(X)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim != 2:
                raise DataError(f"X must be 2-D, got shape {arr.shape}.")
            if not np.isin(arr, (0, 1)).all():
                raise DataError("TsetlinMachine expects boolean (0/1) inputs; pass a Booleanizer for real data.")
            bits = arr.astype(np.uint8)
        if self.n_features_ is not None and bits.shape[1] != self.n_features_:
            raise DataError(f"Expected {self.n_features_} boolean features, got {bits.shape[1]}.")
        b = bits.astype(bool)
        return np.concatenate([b, ~b], axis=1)

    def _init_state(self, n_features: int, classes: np.ndarray) -> None:
        """Initialise the automata at the exclude/include boundary (states N or N + 1)."""
        self.classes_ = to_numpy(classes)
        if self.classes_.shape[0] < 2:
            raise DataError("TsetlinMachine needs at least two classes.")
        self.n_features_ = int(n_features)
        shape = (self.classes_.shape[0], self.n_clauses, 2 * self.n_features_)
        self.ta_state_ = self.n_states + self._rng.integers(0, 2, size=shape).astype(np.int32)

    def _encode_labels(self, y: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        y = to_numpy(y).ravel()
        idx = np.searchsorted(self.classes_, y)
        idx = np.clip(idx, 0, self.classes_.shape[0] - 1)
        if not np.array_equal(self.classes_[idx], y):
            raise DataError("y contains labels that were not seen in `classes`.")
        return idx

    # ------------------------------------------------------------------ training
    def fit(self, X: np.ndarray, y: np.ndarray) -> TsetlinMachine:
        """Train from scratch for ``n_epochs`` epochs.

        Args:
            X: Boolean (or booleanizable) data of shape ``(n_samples, n_features)``.
            y: Class labels of shape ``(n_samples,)``.

        Returns:
            ``self``.
        """
        self.n_features_ = None
        self.ta_state_ = None
        lits = self._literals(X, fit_booleanizer=True)
        self._init_state(lits.shape[1] // 2, np.unique(to_numpy(y).ravel()))
        yi = self._encode_labels(y)
        for _ in range(self.n_epochs):
            self._epoch(lits, yi)
        return self

    def partial_fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        classes: np.ndarray | Sequence[Any] | None = None,
    ) -> TsetlinMachine:
        """Run one training pass over ``(X, y)`` without resetting the automata.

        Args:
            X: Boolean (or booleanizable) data of shape ``(n_samples, n_features)``.
            y: Class labels of shape ``(n_samples,)``.
            classes: All class labels; required on the first call if ``y`` does not contain every class.

        Returns:
            ``self``.
        """
        first = self.ta_state_ is None
        lits = self._literals(X, fit_booleanizer=first)
        if first:
            labels = np.unique(to_numpy(y).ravel()) if classes is None else np.unique(to_numpy(classes))
            self._init_state(lits.shape[1] // 2, labels)
        self._epoch(lits, self._encode_labels(y))
        return self

    def _epoch(self, lits: np.ndarray, yi: np.ndarray) -> None:
        """One online pass in random order; target and one negative class are updated together."""
        assert self.ta_state_ is not None
        rng = self._rng
        n = lits.shape[0]
        n_classes, m, n_lit = self.ta_state_.shape
        order = rng.permutation(n)
        # Draw a negative class != target uniformly: offset in 1..C-1.
        neg = (yi[order] + rng.integers(1, n_classes, size=n)) % n_classes
        p_include = 1.0 if self.boost_true_positive_feedback else (self.s - 1.0) / self.s
        p_exclude = 1.0 / self.s
        T = float(self.T)
        two_n = 2 * self.n_states
        pol = self.polarity_[None, :]
        # +1 for the target (y = 1), -1 for the negative class (y = 0).
        direction = np.array([[1], [-1]], dtype=np.int32)
        type_one_sign = direction * pol  # (2, m): > 0 -> Type I, < 0 -> Type II
        state = self.ta_state_
        for t, i in enumerate(order):
            cls = np.array([yi[i], neg[t]])
            lit = lits[i]
            st = state[cls]  # (2, m, 2F) copy
            include = st > self.n_states
            # Training-mode clause output: every included literal is true (empty clause -> 1).
            out = ~np.any(include & ~lit, axis=2)  # (2, m)
            votes = np.clip((out * pol).sum(axis=1), -T, T)  # (2,)
            p_fb = (T - direction[:, 0] * votes) / (2.0 * T)  # (2,)
            selected = rng.random((2, m)) < p_fb[:, None]
            t1 = (selected & (type_one_sign > 0))[:, :, None]
            t2 = (selected & (type_one_sign < 0))[:, :, None]
            r = rng.random((2, m, n_lit))
            fire_true = out[:, :, None] & lit  # clause fired and literal true
            inc = t1 & fire_true & (r < p_include)
            dec = t1 & ~fire_true & (r < p_exclude)
            # Type II: clause fired on a false literal that is excluded -> push towards include.
            inc |= t2 & out[:, :, None] & ~lit & ~include
            st += inc
            st -= dec
            np.clip(st, 1, two_n, out=st)
            state[cls] = st

    # ------------------------------------------------------------------ inference
    def _check_fitted(self) -> None:
        if self.ta_state_ is None or self.classes_ is None:
            raise DataError("TsetlinMachine is not fitted; call fit() or partial_fit() first.")

    def include_mask(self) -> np.ndarray:
        """Return the boolean include decisions, shape ``(n_classes, n_clauses, 2 * n_features)``."""
        self._check_fitted()
        assert self.ta_state_ is not None
        return self.ta_state_ > self.n_states

    def clause_outputs(self, X: np.ndarray) -> np.ndarray:
        """Evaluate every clause (inference semantics: empty clauses output 0).

        Args:
            X: Boolean (or booleanizable) data of shape ``(n_samples, n_features)``.

        Returns:
            Boolean array of shape ``(n_samples, n_classes, n_clauses)``.
        """
        self._check_fitted()
        lits = self._literals(X)
        inc = self.include_mask()
        n_classes, m, n_lit = inc.shape
        inc_f = inc.reshape(n_classes * m, n_lit).astype(np.float32)
        violations = (~lits).astype(np.float32) @ inc_f.T  # (n, C*m): included literals that are false
        nonempty = inc_f.sum(axis=1) > 0
        out = (violations == 0) & nonempty[None, :]
        return out.reshape(lits.shape[0], n_classes, m)

    def class_sums(self, X: np.ndarray) -> np.ndarray:
        """Clipped vote sums per class, shape ``(n_samples, n_classes)``."""
        out = self.clause_outputs(X)
        return np.clip((out * self.polarity_).sum(axis=2), -self.T, self.T)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels (argmax of the clipped vote sums).

        Args:
            X: Boolean (or booleanizable) data of shape ``(n_samples, n_features)``.

        Returns:
            Array of class labels, shape ``(n_samples,)``.
        """
        sums = self.class_sums(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(sums, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Classification accuracy on ``(X, y)``."""
        return float(np.mean(self.predict(X) == to_numpy(y).ravel()))

    # ------------------------------------------------------------------ interpretability
    def clause_literals(self, class_index: int, clause_index: int) -> list[int]:
        """Indices of the literals included in one clause (``k < F``: ``x_k``; ``k >= F``: ``NOT x_{k-F}``)."""
        return [int(k) for k in np.flatnonzero(self.include_mask()[class_index, clause_index])]

    def clauses_as_text(
        self,
        class_index: int | None = None,
        feature_names: Sequence[str] | None = None,
        with_polarity: bool = False,
    ) -> list[str] | dict[Any, list[str]]:
        """Render clauses as propositional formulas such as ``'x0 AND NOT x1'``.

        Args:
            class_index: Index into ``classes_``; ``None`` renders every class.
            feature_names: Optional names for the boolean features (default ``x0, x1, ...``).
            with_polarity: Prefix each clause with ``'+ '`` or ``'- '``.

        Returns:
            A list of clause strings for one class, or a dict ``{class_label: [clause strings]}``.
            Empty clauses render as ``'(empty)'``.
        """
        self._check_fitted()
        assert self.n_features_ is not None and self.classes_ is not None
        n_f = self.n_features_
        names = list(feature_names) if feature_names is not None else [f"x{k}" for k in range(n_f)]
        if len(names) != n_f:
            raise DataError(f"Expected {n_f} feature names, got {len(names)}.")

        def render(c: int) -> list[str]:
            texts = []
            for j in range(self.n_clauses):
                parts = [names[k] if k < n_f else f"NOT {names[k - n_f]}" for k in self.clause_literals(c, j)]
                body = " AND ".join(parts) if parts else "(empty)"
                if with_polarity:
                    body = ("+ " if self.polarity_[j] > 0 else "- ") + body
                texts.append(body)
            return texts

        if class_index is not None:
            return render(int(class_index))
        return {label.item() if hasattr(label, "item") else label: render(c) for c, label in enumerate(self.classes_)}


@register_model("tsetlin_machine")
class TsetlinMachineModel(ClassicalModel):
    """``ClassicalModel`` wrapper around :class:`TsetlinMachine` (real inputs are thermometer-encoded)."""

    def __init__(
        self,
        n_clauses: int = 20,
        T: int = 15,
        s: float = 3.9,
        n_states: int = 100,
        n_epochs: int = 50,
        n_bits: int | None = 4,
        seed: SeedLike = 0,
        **kwargs: Any,
    ) -> None:
        """Create the wrapper.

        Args:
            n_clauses: Clauses per class.
            T: Vote-sum clipping threshold.
            s: Specificity.
            n_states: States per action.
            n_epochs: Training epochs.
            n_bits: Thermometer bits per input feature; ``None`` means inputs are already 0/1.
            seed: Integer seed or generator.
            **kwargs: Extra :class:`TsetlinMachine` arguments.
        """
        super().__init__()
        booleanizer = Booleanizer(n_bits=n_bits) if n_bits is not None else None
        self.model = TsetlinMachine(
            n_clauses=n_clauses, T=T, s=s, n_states=n_states, n_epochs=n_epochs, booleanizer=booleanizer, seed=seed,
            **kwargs,
        )
        self._is_fitted = False

    def fit(self, X: torch.Tensor, y: torch.Tensor | None = None) -> None:
        """Fit the Tsetlin Machine (labels are required)."""
        if y is None:
            raise DataError("TsetlinMachineModel.fit requires labels y.")
        super().fit(X, y)
