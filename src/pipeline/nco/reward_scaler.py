"""Reward / advantage scaling: running statistics (Welford or EMA) and per-batch normalisation.

Adapted from WSmart-Route ``logic/src/pipeline/learning/common/reward_scaler.py`` and ``reward_scaler_batch.py``.

Attributes:
    RewardScaler: Scaling with running mean/variance.
    BatchRewardScaler: Per-batch standardisation.

Example:
    >>> scaler = RewardScaler(scale="norm")
    >>> scaled = scaler(advantage)  # updates the running statistics, then scales
"""

from __future__ import annotations

from typing import Any, Literal

import torch

from ...exceptions import ConfigurationError


class RewardScaler:
    """Reward/advantage scaler with running statistics.

    Running moments use Welford's online algorithm (``running_momentum == 0``) or an exponential moving average.

    Attributes:
        scale: ``"norm"`` (zero mean, unit variance), ``"scale"`` (divide by the std) or ``"none"``.
        running_momentum: EMA momentum (0 = cumulative Welford statistics).
        eps: Numerical floor.
    """

    def __init__(
        self,
        scale: Literal["norm", "scale", "none"] = "norm",
        running_momentum: float = 0.0,
        eps: float = 1e-8,
    ) -> None:
        """Initialise.

        Args:
            scale: Scaling mode.
            running_momentum: EMA momentum.
            eps: Numerical floor.

        Raises:
            ConfigurationError: For an unknown mode.
        """
        if scale not in ("norm", "scale", "none"):
            raise ConfigurationError(f"Unknown scale mode: {scale}")
        self.scale = scale
        self.running_momentum = running_momentum
        self.eps = eps
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._ema_mean: torch.Tensor | None = None
        self._ema_var: torch.Tensor | None = None

    @property
    def mean(self) -> float:
        """Running mean.

        Returns:
            The mean.
        """
        return self._mean

    @property
    def variance(self) -> float:
        """Running (population) variance; 1 before two samples.

        Returns:
            The variance.
        """
        if self._count < 2:
            return 1.0
        return self._m2 / self._count

    @property
    def std(self) -> float:
        """Running standard deviation (at least ``eps``).

        Returns:
            The standard deviation.
        """
        return max(self.variance**0.5, self.eps)

    def update(self, scores: torch.Tensor) -> None:
        """Update the running statistics.

        Args:
            scores: Scores of any shape.
        """
        if self.running_momentum > 0:
            self._update_ema(scores)
        else:
            self._update_welford(scores)

    def _update_welford(self, scores: torch.Tensor) -> None:
        """Batched Welford update (parallel-variance merge).

        Args:
            scores: Scores.
        """
        flat = scores.detach().float().reshape(-1)
        n_b = flat.numel()
        if n_b == 0:
            return
        mu_b = flat.mean().item()
        m2_b = (flat.var(correction=0) * n_b).item()
        if self._count == 0:
            self._count, self._mean, self._m2 = n_b, mu_b, m2_b
            return
        n_a = self._count
        n = n_a + n_b
        delta = mu_b - self._mean
        self._mean += delta * (n_b / n)
        self._m2 += m2_b + (delta**2) * (n_a * n_b / n)
        self._count = n

    def _update_ema(self, scores: torch.Tensor) -> None:
        """Exponential moving average update.

        Args:
            scores: Scores.
        """
        flat = scores.detach().float().reshape(-1)
        batch_mean = flat.mean()
        batch_var = flat.var()
        if self._ema_mean is None or self._ema_var is None:
            self._ema_mean, self._ema_var = batch_mean, batch_var
        else:
            alpha = self.running_momentum
            self._ema_mean = alpha * batch_mean + (1 - alpha) * self._ema_mean
            self._ema_var = alpha * batch_var + (1 - alpha) * self._ema_var
        self._mean = self._ema_mean.item()
        self._m2 = self._ema_var.item() * max(self._count, 1)

    def __call__(self, scores: torch.Tensor, update: bool = True) -> torch.Tensor:
        """Scale ``scores`` (after updating the statistics when ``update``).

        Args:
            scores: Scores.
            update: Update the running statistics first.

        Returns:
            Scaled scores.
        """
        if update:
            self.update(scores)
        if self.scale == "none":
            return scores
        if self.scale == "norm":
            return (scores - self.mean) / (self.std + self.eps)
        return scores / (self.std + self.eps)

    def reset(self) -> None:
        """Forget the running statistics."""
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._ema_mean = None
        self._ema_var = None

    def state_dict(self) -> dict[str, Any]:
        """Checkpoint state.

        Returns:
            The state.
        """
        return {
            "count": self._count,
            "mean": self._mean,
            "m2": self._m2,
            "scale": self.scale,
            "running_momentum": self.running_momentum,
            "eps": self.eps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the running statistics.

        Args:
            state: Output of :meth:`state_dict`.
        """
        self._count = state.get("count", 0)
        self._mean = state.get("mean", 0.0)
        self._m2 = state.get("m2", 0.0)


class BatchRewardScaler:
    """Per-batch standardisation (no running statistics).

    Attributes:
        eps: Below this standard deviation the batch is treated as constant (zeros are returned).
    """

    def __init__(self, eps: float = 1e-8) -> None:
        """Initialise.

        Args:
            eps: Constant-batch threshold.
        """
        self.eps = eps

    def __call__(self, scores: torch.Tensor, update: bool = True) -> torch.Tensor:
        """Standardise with the batch's population statistics.

        Args:
            scores: Scores.
            update: Ignored (for call compatibility with :class:`RewardScaler`).

        Returns:
            Standardised scores (zeros for a constant batch).
        """
        std = scores.std(correction=0)
        if std < self.eps:
            return torch.zeros_like(scores)
        return (scores - scores.mean()) / std


__all__ = ["BatchRewardScaler", "RewardScaler"]
