"""
Split conformal prediction: absolute-residual regression intervals, conformalized quantile regression (CQR),
adaptive prediction sets (APS) for classification, and adaptive conformal inference (ACI) under distribution shift.

From "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification" (2021,
arXiv:2107.07511):

- Recipe (Section 1): hold out ``n`` calibration points, compute a conformal score ``s_i`` on each, take
  ``q_hat = Quantile(s_1..s_n; ceil((n + 1)(1 - alpha)) / n)`` (the "higher" empirical quantile), and return
  ``{y : s(x, y) <= q_hat}``. For exchangeable data this has marginal coverage ``>= 1 - alpha`` (Theorem 1), and at
  most ``1 - alpha + 1 / (n + 1)`` when scores are continuous.
- Regression with residuals ``|y - f(x)|`` (the split-conformal baseline, Section 2.3 and Section 5).
- Conformalized quantile regression (Section 2.2): score ``max(t_lo(x) - y, y - t_hi(x))`` and interval
  ``[t_lo(x) - q_hat, t_hi(x) + q_hat]``.
- Adaptive prediction sets (Section 2.1): score = total softmax mass of the classes ranked at or above the true class;
  the randomized variant subtracts ``U * p_y`` with ``U ~ Uniform(0, 1)`` so that coverage is exact rather than
  conservative.
- Adaptive conformal inference (ACI) for non-exchangeable, drifting data streams, from "Adaptive Conformal Inference
  Under Distribution Shift" (2021, arXiv:2106.00170), which the Gentle Introduction cites for conformal prediction
  under distribution shift: an online update of the working level ``alpha_t`` gives long-run coverage ``1 - alpha``.

Wrappers accept any model with ``fit``/``predict`` (regression) or ``fit``/``predict_proba`` (classification),
including the zoo's ``ClassicalModel`` subclasses (whose ``fit`` returns ``None``, which expose the sklearn estimator
as ``.model`` and predict through ``forward``). Use ``prefit=True`` to calibrate an already trained model.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ...exceptions import ConfigurationError, DataError, TrainingError
from ...utils.registry import register_model

__all__ = [
    "AdaptiveConformalRegressor",
    "AdaptivePredictionSets",
    "ConformalConfig",
    "ConformalizedQuantileRegressor",
    "SplitConformalRegressor",
    "conformal_quantile",
]


@dataclass
class ConformalConfig:
    """Conformal-wrapper settings.

    Attributes:
        alpha: Target miscoverage (coverage ``1 - alpha``).
        calib_size: Fraction of the data passed to ``fit`` that is held out for calibration.
        seed: Seed for the train/calibration split (and for APS randomisation).
    """

    alpha: float = 0.1
    calib_size: float = 0.5
    seed: int | None = 0


def conformal_quantile(scores: ArrayLike, alpha: float) -> float:
    """Finite-sample conformal quantile ``Quantile(scores; ceil((n + 1)(1 - alpha)) / n)``.

    Args:
        scores: Calibration scores (n,).
        alpha: Miscoverage level in (0, 1).

    Returns:
        ``q_hat``; ``inf`` when ``n`` is too small for the requested level (``ceil((n + 1)(1 - alpha)) > n``).

    Raises:
        ConfigurationError: If ``alpha`` is outside (0, 1).
        DataError: If ``scores`` is empty.
    """
    if not 0.0 < alpha < 1.0:
        raise ConfigurationError(f"alpha must be in (0, 1), got {alpha}")
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = s.shape[0]
    if n == 0:
        raise DataError("no calibration scores")
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return float("inf")
    return float(np.sort(s)[rank - 1])


# ---------------------------------------------------------------------------------------------------- model adapters
def _to_numpy(x: Any) -> NDArray[Any]:
    if hasattr(x, "detach"):
        return np.asarray(x.detach().cpu().numpy())
    return np.asarray(x)


def _fit_model(model: Any, x: NDArray[Any], y: NDArray[Any]) -> None:
    if not hasattr(model, "fit"):
        raise ConfigurationError(f"{type(model).__name__} has no fit(); pass prefit=True for a trained model")
    model.fit(x, y)


def _predict(model: Any, x: NDArray[Any]) -> NDArray[np.float64]:
    """Point predictions from an object with ``predict`` or a torch module (e.g. ``ClassicalModel.forward``)."""
    if hasattr(model, "predict"):
        out = _to_numpy(model.predict(x))
    elif callable(model):
        import torch

        with torch.no_grad():
            out = _to_numpy(model(torch.as_tensor(np.asarray(x), dtype=torch.float32)))
    else:
        raise ConfigurationError(f"{type(model).__name__} has neither predict() nor __call__")
    out = out.astype(np.float64)
    if out.ndim == 2 and out.shape[1] == 1:
        out = out[:, 0]
    return out


def _predict_proba(model: Any, x: NDArray[Any]) -> NDArray[np.float64]:
    """Class probabilities from ``predict_proba`` or the wrapped estimator of a ``ClassicalModel``."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(x)
    elif hasattr(model, "model") and hasattr(model.model, "predict_proba"):
        probs = model.model.predict_proba(x)
    else:
        raise ConfigurationError(f"{type(model).__name__} exposes no predict_proba()")
    return _to_numpy(probs).astype(np.float64)


class _SplitBase:
    """Train/calibration split shared by the wrappers."""

    def __init__(self, alpha: float, calib_size: float, seed: int | None, prefit: bool) -> None:
        if not 0.0 < alpha < 1.0:
            raise ConfigurationError(f"alpha must be in (0, 1), got {alpha}")
        if not 0.0 < calib_size < 1.0:
            raise ConfigurationError(f"calib_size must be in (0, 1), got {calib_size}")
        self.alpha = alpha
        self.calib_size = calib_size
        self.seed = seed
        self.prefit = prefit
        self.q_hat_: float | None = None

    def _split(self, x: NDArray[Any], y: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
        n = x.shape[0]
        if y.shape[0] != n:
            raise DataError(f"x has {n} rows but y has {y.shape[0]}")
        n_cal = round(self.calib_size * n)
        if n_cal < 1 or n_cal >= n:
            raise DataError(f"cannot split {n} points with calib_size={self.calib_size}")
        perm = np.random.default_rng(self.seed).permutation(n)
        cal, tr = perm[:n_cal], perm[n_cal:]
        return x[tr], y[tr], x[cal], y[cal]

    def fit(self, x: ArrayLike | Any, y: ArrayLike | Any) -> Any:
        """Fit the underlying model(s) on one part of the data and calibrate on the rest.

        With ``prefit=True`` all of ``(x, y)`` is used for calibration and the model is not refitted.

        Args:
            x: Inputs (N, D).
            y: Targets / labels (N,).

        Returns:
            ``self``.
        """
        xs, ys = _to_numpy(x), _to_numpy(y).reshape(-1)
        if self.prefit:
            return self.calibrate(xs, ys)
        x_tr, y_tr, x_cal, y_cal = self._split(xs, ys)
        self._fit_models(x_tr, y_tr)
        return self.calibrate(x_cal, y_cal)

    def _fit_models(self, x: NDArray[Any], y: NDArray[Any]) -> None:
        raise NotImplementedError

    def calibrate(self, x: ArrayLike | Any, y: ArrayLike | Any) -> Any:
        """Compute ``q_hat`` from held-out calibration data (implemented by subclasses)."""
        raise NotImplementedError

    def _check(self) -> float:
        if self.q_hat_ is None:
            raise TrainingError("call fit() or calibrate() first")
        return self.q_hat_


@register_model("split_conformal")
class SplitConformalRegressor(_SplitBase):
    """Split-conformal intervals ``f(x) +/- q_hat`` from absolute residuals around any point regressor."""

    def __init__(
        self,
        model: Any,
        alpha: float = 0.1,
        calib_size: float = 0.5,
        seed: int | None = 0,
        prefit: bool = False,
    ) -> None:
        """Initialize the wrapper.

        Args:
            model: Point regressor with ``fit``/``predict`` (or a ``ClassicalModel``).
            alpha: Miscoverage level.
            calib_size: Calibration fraction used by :meth:`fit`.
            seed: Split seed.
            prefit: ``model`` is already trained; :meth:`fit` only calibrates.
        """
        super().__init__(alpha, calib_size, seed, prefit)
        self.model = model

    def _fit_models(self, x: NDArray[Any], y: NDArray[Any]) -> None:
        _fit_model(self.model, x, y)

    def calibrate(self, x: ArrayLike | Any, y: ArrayLike | Any) -> SplitConformalRegressor:
        """Set ``q_hat`` from absolute calibration residuals."""
        xs, ys = _to_numpy(x), _to_numpy(y).reshape(-1).astype(np.float64)
        self.scores_ = np.abs(ys - _predict(self.model, xs))
        self.q_hat_ = conformal_quantile(self.scores_, self.alpha)
        return self

    def predict(self, x: ArrayLike | Any) -> NDArray[np.float64]:
        """Point predictions of the wrapped model."""
        return _predict(self.model, _to_numpy(x))

    def predict_interval(self, x: ArrayLike | Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(lower, upper)`` with marginal coverage ``>= 1 - alpha``."""
        q = self._check()
        pred = self.predict(x)
        return pred - q, pred + q


@register_model("cqr")
class ConformalizedQuantileRegressor(_SplitBase):
    """Conformalized quantile regression with a lower and an upper quantile model."""

    def __init__(
        self,
        lower_model: Any | None = None,
        upper_model: Any | None = None,
        alpha: float = 0.1,
        calib_size: float = 0.5,
        seed: int | None = 0,
        prefit: bool = False,
    ) -> None:
        """Initialize the wrapper.

        Args:
            lower_model: Regressor of the ``alpha / 2`` conditional quantile. Defaults to scikit-learn's
                ``GradientBoostingRegressor(loss="quantile", alpha=alpha / 2)``.
            upper_model: Regressor of the ``1 - alpha / 2`` conditional quantile (same default with
                ``alpha=1 - alpha / 2``).
            alpha: Miscoverage level.
            calib_size: Calibration fraction used by :meth:`fit`.
            seed: Split seed (also the default models' ``random_state``).
            prefit: The quantile models are already trained.

        Raises:
            ConfigurationError: If ``prefit`` is set without both models.
        """
        super().__init__(alpha, calib_size, seed, prefit)
        if lower_model is None or upper_model is None:
            if prefit:
                raise ConfigurationError("prefit=True needs both lower_model and upper_model")
            from sklearn.ensemble import GradientBoostingRegressor

            base = GradientBoostingRegressor(loss="quantile", n_estimators=100, max_depth=3, random_state=seed)
            if lower_model is None:
                lower_model = copy.deepcopy(base).set_params(alpha=alpha / 2.0)
            if upper_model is None:
                upper_model = copy.deepcopy(base).set_params(alpha=1.0 - alpha / 2.0)
        self.lower_model = lower_model
        self.upper_model = upper_model

    def _fit_models(self, x: NDArray[Any], y: NDArray[Any]) -> None:
        _fit_model(self.lower_model, x, y)
        _fit_model(self.upper_model, x, y)

    def predict_quantiles(self, x: ArrayLike | Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Uncalibrated quantile-model outputs ``(t_lo(x), t_hi(x))``."""
        xs = _to_numpy(x)
        return _predict(self.lower_model, xs), _predict(self.upper_model, xs)

    def calibrate(self, x: ArrayLike | Any, y: ArrayLike | Any) -> ConformalizedQuantileRegressor:
        """Set ``q_hat`` from CQR scores ``max(t_lo - y, y - t_hi)``."""
        ys = _to_numpy(y).reshape(-1).astype(np.float64)
        lo, hi = self.predict_quantiles(x)
        self.scores_ = np.maximum(lo - ys, ys - hi)
        self.q_hat_ = conformal_quantile(self.scores_, self.alpha)
        return self

    def predict(self, x: ArrayLike | Any) -> NDArray[np.float64]:
        """Interval midpoints."""
        lo, hi = self.predict_interval(x)
        return 0.5 * (lo + hi)

    def predict_interval(self, x: ArrayLike | Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(t_lo(x) - q_hat, t_hi(x) + q_hat)``."""
        q = self._check()
        lo, hi = self.predict_quantiles(x)
        return lo - q, hi + q


@register_model("aps_classifier")
class AdaptivePredictionSets(_SplitBase):
    """Adaptive prediction sets around any probabilistic classifier."""

    def __init__(
        self,
        model: Any,
        alpha: float = 0.1,
        calib_size: float = 0.5,
        seed: int | None = 0,
        prefit: bool = False,
        randomized: bool = True,
    ) -> None:
        """Initialize the wrapper.

        Args:
            model: Classifier with ``fit``/``predict_proba`` (or a ``ClassicalModel`` wrapping one).
            alpha: Miscoverage level.
            calib_size: Calibration fraction used by :meth:`fit`.
            seed: Split seed and seed of the randomisation variables ``U``.
            prefit: ``model`` is already trained.
            randomized: Use the randomized score (exact coverage) instead of the conservative one.
        """
        super().__init__(alpha, calib_size, seed, prefit)
        self.model = model
        self.randomized = randomized
        self._rng = np.random.default_rng(None if seed is None else seed + 1)

    def _fit_models(self, x: NDArray[Any], y: NDArray[Any]) -> None:
        _fit_model(self.model, x, y)

    def _class_scores(self, probs: NDArray[np.float64]) -> NDArray[np.float64]:
        """APS score of every candidate class, shape (N, K)."""
        order = np.argsort(-probs, axis=1, kind="stable")
        sorted_p = np.take_along_axis(probs, order, axis=1)
        cum = np.cumsum(sorted_p, axis=1)
        scores = np.empty_like(probs)
        np.put_along_axis(scores, order, cum, axis=1)
        if self.randomized:
            u = self._rng.uniform(size=(probs.shape[0], 1))
            scores = scores - u * probs
        return scores

    def _labels_to_index(self, y: NDArray[Any]) -> NDArray[np.intp]:
        classes = getattr(self.model, "classes_", None)
        if classes is None and hasattr(self.model, "model"):
            classes = getattr(self.model.model, "classes_", None)
        if classes is None:
            return y.astype(np.intp)
        classes = np.asarray(classes)
        idx = np.searchsorted(classes, y)
        if np.any(idx >= classes.shape[0]) or np.any(classes[np.minimum(idx, classes.shape[0] - 1)] != y):
            raise DataError("calibration labels contain classes unseen by the model")
        self.classes_ = classes
        return idx.astype(np.intp)

    def calibrate(self, x: ArrayLike | Any, y: ArrayLike | Any) -> AdaptivePredictionSets:
        """Set ``q_hat`` from the APS scores of the true labels."""
        probs = _predict_proba(self.model, _to_numpy(x))
        idx = self._labels_to_index(_to_numpy(y).reshape(-1))
        self.scores_ = np.take_along_axis(self._class_scores(probs), idx[:, None], axis=1)[:, 0]
        self.q_hat_ = conformal_quantile(self.scores_, self.alpha)
        return self

    def predict_proba(self, x: ArrayLike | Any) -> NDArray[np.float64]:
        """Probabilities of the wrapped classifier."""
        return _predict_proba(self.model, _to_numpy(x))

    def predict(self, x: ArrayLike | Any) -> NDArray[Any]:
        """Top-1 labels of the wrapped classifier."""
        top = self.predict_proba(x).argmax(axis=1)
        classes = getattr(self, "classes_", None)
        return top if classes is None else classes[top]

    def predict_set(self, x: ArrayLike | Any) -> NDArray[np.bool_]:
        """Prediction sets as a boolean membership matrix (N, K) in class-index order."""
        q = self._check()
        return self._class_scores(self.predict_proba(x)) <= q


@register_model("aci_regressor")
class AdaptiveConformalRegressor(SplitConformalRegressor):
    """Adaptive conformal inference (ACI) for regression under distribution shift.

    From "Adaptive Conformal Inference Under Distribution Shift" (NeurIPS 2021, arXiv:2106.00170), Section 2: the
    data arrive one at a time and need not be exchangeable. At step ``t`` the interval is
    ``f(x_t) +/- Q_t(1 - alpha_t)``, where ``Q_t`` is the conformal quantile of the stored residual scores (the
    calibration scores plus, by default, every score observed online, optionally restricted to the last ``window``).
    After ``y_t`` is revealed, ``err_t = 1{y_t not in C_t}`` and the working level is updated by
    ``alpha_{t+1} = alpha_t + gamma (alpha - err_t)`` (eq. 2). ``alpha_t <= 0`` gives the whole real line and
    ``alpha_t >= 1`` the empty set, so ``alpha_t`` stays in ``[-gamma, 1 + gamma]`` and, for any data sequence,
    ``|mean_t err_t - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T)`` (Proposition 4.1).

    The model is fitted once (as in :class:`SplitConformalRegressor`); only ``alpha_t`` and the score buffer adapt.
    """

    def __init__(
        self,
        model: Any,
        alpha: float = 0.1,
        gamma: float = 0.005,
        window: int | None = None,
        calib_size: float = 0.5,
        seed: int | None = 0,
        prefit: bool = False,
    ) -> None:
        """Initialize the wrapper.

        Args:
            model: Point regressor with ``fit``/``predict`` (or a ``ClassicalModel``).
            alpha: Target long-run miscoverage.
            gamma: Step size of the ``alpha_t`` update (the paper's experiments use 0.005).
            window: Keep only the most recent ``window`` scores for ``Q_t``; ``None`` keeps all.
            calib_size: Calibration fraction used by :meth:`fit`.
            seed: Split seed.
            prefit: ``model`` is already trained; :meth:`fit` only calibrates.

        Raises:
            ConfigurationError: If ``gamma <= 0`` or ``window < 1``.
        """
        super().__init__(model, alpha=alpha, calib_size=calib_size, seed=seed, prefit=prefit)
        if gamma <= 0.0:
            raise ConfigurationError(f"gamma must be positive, got {gamma}")
        if window is not None and window < 1:
            raise ConfigurationError(f"window must be >= 1, got {window}")
        self.gamma = gamma
        self.window = window
        self.alpha_t_ = alpha
        self.alpha_history_: list[float] = []
        self.errors_: list[bool] = []

    def calibrate(self, x: ArrayLike | Any, y: ArrayLike | Any) -> AdaptiveConformalRegressor:
        """Initialise the score buffer from calibration data and reset ``alpha_t`` to ``alpha``."""
        super().calibrate(x, y)
        self._buffer: list[float] = self.scores_.tolist()
        self._trim()
        self.alpha_t_ = self.alpha
        self.alpha_history_ = []
        self.errors_ = []
        return self

    def _trim(self) -> None:
        if self.window is not None and len(self._buffer) > self.window:
            del self._buffer[: len(self._buffer) - self.window]

    def current_q_hat(self) -> float:
        """``Q_t(1 - alpha_t)``: ``+inf`` for ``alpha_t <= 0``, ``-inf`` (empty set) for ``alpha_t >= 1``."""
        self._check()
        if self.alpha_t_ <= 0.0:
            return float("inf")
        if self.alpha_t_ >= 1.0:
            return -float("inf")
        return conformal_quantile(np.asarray(self._buffer), self.alpha_t_)

    def predict_interval(self, x: ArrayLike | Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(lower, upper)`` at the current working level ``alpha_t`` (no update)."""
        q = self.current_q_hat()
        pred = self.predict(x)
        return pred - q, pred + q

    def update(self, x: ArrayLike | Any, y: ArrayLike | Any) -> NDArray[np.bool_]:
        """Reveal labels one row at a time: score each row's interval, then update ``alpha_t`` and the buffer.

        Args:
            x: Inputs (N, D), processed in order.
            y: Targets (N,).

        Returns:
            Miscoverage indicators ``err_t`` (N,) of the intervals issued before each label was revealed.
        """
        xs, ys = _to_numpy(x), _to_numpy(y).reshape(-1).astype(np.float64)
        if xs.shape[0] != ys.shape[0]:
            raise DataError(f"x has {xs.shape[0]} rows but y has {ys.shape[0]}")
        pred = self.predict(xs)
        errs = np.empty(ys.shape[0], dtype=bool)
        for i in range(ys.shape[0]):
            q = self.current_q_hat()
            score = abs(ys[i] - pred[i])
            err = not score <= q
            errs[i] = err
            self.alpha_history_.append(self.alpha_t_)
            self.errors_.append(err)
            self.alpha_t_ = self.alpha_t_ + self.gamma * (self.alpha - float(err))
            self._buffer.append(float(score))
            self._trim()
        return errs

    def run_online(
        self, x: ArrayLike | Any, y: ArrayLike | Any
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        """Issue an interval for each row, then reveal its label (the ACI protocol).

        Args:
            x: Inputs (N, D) in time order.
            y: Targets (N,).

        Returns:
            ``(lower, upper, err)``, each of length N.
        """
        xs, ys = _to_numpy(x), _to_numpy(y).reshape(-1).astype(np.float64)
        pred = self.predict(xs)
        lower = np.empty(ys.shape[0])
        upper = np.empty(ys.shape[0])
        errs = np.empty(ys.shape[0], dtype=bool)
        for i in range(ys.shape[0]):
            q = self.current_q_hat()
            lower[i], upper[i] = pred[i] - q, pred[i] + q
            errs[i] = self.update(xs[i : i + 1], ys[i : i + 1])[0]
        return lower, upper, errs
