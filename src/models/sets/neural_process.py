"""
Conditional Neural Process (CNP).

A CNP maps a context set ``{(x_i, y_i)}`` to a predictive distribution at target inputs:

* encoder ``r_i = h(x_i, y_i)`` applied to every context pair,
* permutation-invariant aggregation ``r = mean_i r_i`` (padded context points are excluded),
* decoder ``(mu, log sigma) = g(r, x_t)`` per target, with ``sigma = 0.1 + 0.9 softplus(log sigma)``
  (the bounded variance used by the reference implementation).

Training maximises the Gaussian log-likelihood of target ``y`` given random context subsets.

Reference:
    Conditional Neural Processes, 2018, arXiv:1807.01613 (ICML 2018).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from ...utils.registry import register_model
from ..base import BaseModel
from .deep_sets import masked_pool

__all__ = ["CNP", "gaussian_nll"]


def _mlp(in_dim: int, sizes: Sequence[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = in_dim
    for i, size in enumerate(sizes):
        layers.append(nn.Linear(dim, size))
        if i < len(sizes) - 1:
            layers.append(nn.ReLU())
        dim = size
    return nn.Sequential(*layers)


@register_model("cnp")
class CNP(BaseModel):
    """Conditional Neural Process with mean aggregation and a Gaussian decoder.

    Attributes:
        x_dim: Input dimensionality.
        y_dim: Output dimensionality.
        min_std: Lower bound of the predictive standard deviation.
        output_type: Interface attribute; ``forward`` always returns ``(mean, std)``.
    """

    def __init__(
        self,
        x_dim: int = 1,
        y_dim: int = 1,
        encoder_sizes: Sequence[int] = (128, 128, 128, 128),
        decoder_sizes: Sequence[int] = (128, 128),
        min_std: float = 0.1,
        output_type: str = "prediction",
    ) -> None:
        """Initialise the model.

        Args:
            x_dim: Input dimensionality.
            y_dim: Output dimensionality.
            encoder_sizes: Layer sizes of the context encoder ``h``; the last one is the size of ``r``.
            decoder_sizes: Hidden layer sizes of the decoder ``g`` (a final ``2 * y_dim`` layer is added).
            min_std: Lower bound of the predictive standard deviation.
            output_type: Interface attribute.
        """
        super().__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.min_std = min_std
        self.output_type = output_type
        self.encoder = _mlp(x_dim + y_dim, list(encoder_sizes))
        self.decoder = _mlp(encoder_sizes[-1] + x_dim, [*decoder_sizes, 2 * y_dim])

    def encode(self, x_ctx: torch.Tensor, y_ctx: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Aggregate the context set into one representation.

        Args:
            x_ctx: Context inputs ``(B, Nc, x_dim)``.
            y_ctx: Context outputs ``(B, Nc, y_dim)``.
            mask: Optional boolean mask ``(B, Nc)``; ``True`` marks real context points.

        Returns:
            Representation ``r`` of shape ``(B, r_dim)``.
        """
        r_i = self.encoder(torch.cat([x_ctx, y_ctx], dim=-1))
        return masked_pool(r_i, mask, "mean")

    def forward(  # type: ignore[override]
        self,
        x_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
        x_tgt: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict a Gaussian at every target input.

        Args:
            x_ctx: Context inputs ``(B, Nc, x_dim)``.
            y_ctx: Context outputs ``(B, Nc, y_dim)``.
            x_tgt: Target inputs ``(B, Nt, x_dim)``.
            mask: Optional boolean context mask ``(B, Nc)``; ``True`` marks real context points.

        Returns:
            ``(mean, std)``, each of shape ``(B, Nt, y_dim)``.
        """
        r = self.encode(x_ctx, y_ctx, mask)
        r_t = r.unsqueeze(1).expand(-1, x_tgt.size(1), -1)
        out = self.decoder(torch.cat([r_t, x_tgt], dim=-1))
        mean, raw = out[..., : self.y_dim], out[..., self.y_dim :]
        std = self.min_std + (1.0 - self.min_std) * F.softplus(raw)
        return mean, std

    def nll(
        self,
        x_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
        x_tgt: torch.Tensor,
        y_tgt: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean Gaussian negative log-likelihood of ``y_tgt`` per target point and output dim.

        Args:
            x_ctx: Context inputs ``(B, Nc, x_dim)``.
            y_ctx: Context outputs ``(B, Nc, y_dim)``.
            x_tgt: Target inputs ``(B, Nt, x_dim)``.
            y_tgt: Target outputs ``(B, Nt, y_dim)``.
            mask: Optional boolean context mask.

        Returns:
            Scalar loss.
        """
        mean, std = self.forward(x_ctx, y_ctx, x_tgt, mask)
        return gaussian_nll(y_tgt, mean, std)


def gaussian_nll(y: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Mean elementwise Gaussian negative log-likelihood.

    Args:
        y: Observations.
        mean: Predictive means (same shape as ``y``).
        std: Predictive standard deviations (same shape as ``y``).

    Returns:
        Scalar mean NLL.
    """
    return (0.5 * ((y - mean) / std) ** 2 + std.log() + 0.5 * math.log(2 * math.pi)).mean()
