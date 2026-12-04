"""Noise-Conditional Score Network (NCSN) with annealed Langevin dynamics.

Implements "Generative Modeling by Estimating Gradients of the Data Distribution" (2019,
arXiv:1907.05600). A single network ``s_theta(x, sigma_i)`` estimates the score of the data
distribution perturbed by isotropic Gaussian noise at each level of a geometric sequence
``sigma_1 > sigma_2 > ... > sigma_L``. It is trained with the multi-level denoising score
matching objective (Eq. 5-6)

    l(theta; sigma) = 1/2 E || s_theta(x~, sigma) + (x~ - x) / sigma^2 ||^2,   x~ = x + sigma z,
    L(theta) = 1/L sum_i lambda(sigma_i) l(theta; sigma_i),   lambda(sigma) = sigma^2,

and sampled with annealed Langevin dynamics (Algorithm 1): for each level the step size is
``alpha_i = eps * sigma_i^2 / sigma_L^2`` and ``T`` updates ``x <- x + alpha_i / 2 * s + sqrt(alpha_i) z``
are run before moving to the next, smaller noise level.

The paper conditions a RefineNet on the noise level through conditional instance normalisation
with one set of parameters per level; for vector data this module keeps that discrete conditioning
with a learned per-level embedding concatenated to the input of a small MLP. The loss
(:func:`dsm_loss`) and the sampler (:func:`annealed_langevin_dynamics`) are free functions.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
from torch import nn

from ...exceptions import ConfigurationError
from ...utils.registry import register_model

__all__ = [
    "NCSN",
    "NCSNConfig",
    "annealed_langevin_dynamics",
    "dsm_loss",
    "geometric_sigmas",
]

ScoreFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def geometric_sigmas(sigma_begin: float = 1.0, sigma_end: float = 0.01, num_levels: int = 10) -> torch.Tensor:
    """Geometric noise schedule ``sigma_1 > ... > sigma_L`` (paper defaults: 1.0, 0.01, L = 10).

    Args:
        sigma_begin: Largest noise level ``sigma_1``.
        sigma_end: Smallest noise level ``sigma_L``.
        num_levels: Number of levels ``L``.

    Returns:
        1-D tensor of ``num_levels`` decreasing noise levels.

    Raises:
        ConfigurationError: If the levels are not positive and decreasing.
    """
    if not sigma_begin > sigma_end > 0 or num_levels < 1:
        raise ConfigurationError("Need sigma_begin > sigma_end > 0 and num_levels >= 1.")
    return torch.exp(torch.linspace(math.log(sigma_begin), math.log(sigma_end), num_levels))


@dataclass
class NCSNConfig:
    """Hyper-parameters of :class:`NCSN`.

    Attributes:
        data_dim: Dimensionality of a data point.
        hidden_dim: Width of the score MLP.
        num_layers: Number of hidden layers.
        sigma_begin: Largest noise level.
        sigma_end: Smallest noise level.
        num_levels: Number of noise levels.
        embed_dim: Width of the per-level embedding.
    """

    data_dim: int = 2
    hidden_dim: int = 128
    num_layers: int = 3
    sigma_begin: float = 1.0
    sigma_end: float = 0.01
    num_levels: int = 10
    embed_dim: int = 16


@register_model("ncsn")
class NCSN(nn.Module):
    """Noise-conditional score network ``s_theta(x, i)`` over a fixed geometric noise schedule."""

    sigmas: torch.Tensor

    def __init__(
        self,
        data_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 3,
        sigma_begin: float = 1.0,
        sigma_end: float = 0.01,
        num_levels: int = 10,
        embed_dim: int = 16,
    ) -> None:
        """Build the network and register the noise schedule as a buffer.

        Args:
            data_dim: Dimensionality of a data point.
            hidden_dim: Width of the score MLP.
            num_layers: Number of hidden layers.
            sigma_begin: Largest noise level ``sigma_1``.
            sigma_end: Smallest noise level ``sigma_L``.
            num_levels: Number of noise levels ``L``.
            embed_dim: Width of the learned per-level embedding.

        Raises:
            ConfigurationError: On non-positive sizes or an invalid schedule.
        """
        super().__init__()
        if data_dim < 1 or hidden_dim < 1 or num_layers < 1 or embed_dim < 1:
            raise ConfigurationError("data_dim, hidden_dim, num_layers and embed_dim must be positive.")
        self.data_dim = data_dim
        self.register_buffer("sigmas", geometric_sigmas(sigma_begin, sigma_end, num_levels))
        self.level_embed = nn.Embedding(num_levels, embed_dim)
        layers: list[nn.Module] = []
        last = data_dim + embed_dim
        for _ in range(num_layers):
            layers += [nn.Linear(last, hidden_dim), nn.Softplus()]
            last = hidden_dim
        layers.append(nn.Linear(last, data_dim))
        self.net = nn.Sequential(*layers)

    @classmethod
    def from_config(cls, cfg: NCSNConfig) -> NCSN:
        """Construct the model from an :class:`NCSNConfig`."""
        return cls(
            data_dim=cfg.data_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            sigma_begin=cfg.sigma_begin,
            sigma_end=cfg.sigma_end,
            num_levels=cfg.num_levels,
            embed_dim=cfg.embed_dim,
        )

    @property
    def num_levels(self) -> int:
        """Number of noise levels ``L``."""
        return int(self.sigmas.numel())

    def forward(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        """Estimate the score of the data perturbed at the given noise level.

        Args:
            x: Points of shape ``(B, data_dim)``.
            level: Integer noise-level indices of shape ``(B,)`` (``0`` is the largest sigma).

        Returns:
            Score estimate of shape ``(B, data_dim)``.
        """
        level = level.reshape(-1).long()
        if level.numel() == 1:
            level = level.expand(x.shape[0])
        h = torch.cat([x, self.level_embed(level).to(x.dtype)], dim=-1)
        return cast(torch.Tensor, self.net(h))

    def loss(self, x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Multi-level denoising score matching loss (see :func:`dsm_loss`)."""
        return dsm_loss(self, x, self.sigmas, generator=generator)

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        n_steps_each: int = 100,
        step_lr: float = 2e-5,
        init_low: float = -1.0,
        init_high: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw samples with annealed Langevin dynamics from a uniform initialisation.

        Args:
            num_samples: Number of samples.
            n_steps_each: Langevin steps ``T`` per noise level.
            step_lr: Base step size ``eps``.
            init_low: Lower bound of the uniform initial distribution.
            init_high: Upper bound of the uniform initial distribution.
            generator: Optional RNG.

        Returns:
            Samples of shape ``(num_samples, data_dim)``.
        """
        device = self.sigmas.device
        u = torch.rand(num_samples, self.data_dim, generator=generator, device=device)
        x_init = init_low + (init_high - init_low) * u
        return annealed_langevin_dynamics(
            self, x_init, self.sigmas, n_steps_each=n_steps_each, step_lr=step_lr, generator=generator
        )


def dsm_loss(
    score_net: ScoreFn | nn.Module,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    levels: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Multi-level denoising score matching loss with ``lambda(sigma) = sigma^2`` (Eq. 5-6).

    Each sample in the batch gets one noise level drawn uniformly, as in the paper's training
    procedure; the weighted per-sample loss is ``1/2 || sigma s_theta(x~, i) + (x~ - x) / sigma ||^2``.

    Args:
        score_net: Callable ``(x~, level) -> score``.
        x: Clean data of shape ``(B, D)``.
        sigmas: Noise schedule of shape ``(L,)``.
        levels: Optional level indices of shape ``(B,)``; drawn uniformly when omitted.
        generator: Optional RNG for the levels and the noise.

    Returns:
        Scalar loss averaged over the batch.
    """
    if levels is None:
        levels = torch.randint(0, sigmas.numel(), (x.shape[0],), generator=generator, device=x.device)
    used = sigmas.to(x.device, x.dtype)[levels].reshape(-1, *([1] * (x.dim() - 1)))
    noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    x_tilde = x + used * noise
    target = -noise / used  # = -(x~ - x) / sigma^2
    score = score_net(x_tilde, levels)
    per_sample = 0.5 * ((score - target) ** 2).flatten(1).sum(dim=1) * used.flatten() ** 2
    return per_sample.mean()


@torch.no_grad()
def annealed_langevin_dynamics(
    score_net: ScoreFn | nn.Module,
    x_init: torch.Tensor,
    sigmas: torch.Tensor,
    n_steps_each: int = 100,
    step_lr: float = 2e-5,
    generator: torch.Generator | None = None,
    return_trajectory: bool = False,
) -> torch.Tensor:
    """Annealed Langevin dynamics (Algorithm 1 of arXiv:1907.05600).

    Args:
        score_net: Callable ``(x, level) -> score`` with integer level indices.
        x_init: Initial points of shape ``(B, D)``.
        sigmas: Decreasing noise schedule of shape ``(L,)``.
        n_steps_each: Langevin steps ``T`` per level (paper: 100).
        step_lr: Base step size ``eps`` (paper: 2e-5).
        generator: Optional RNG for the Langevin noise.
        return_trajectory: If true, return the state after each level stacked as ``(L, B, D)``.

    Returns:
        Final samples of shape ``(B, D)``, or the per-level trajectory.

    Raises:
        ConfigurationError: If ``n_steps_each`` or ``step_lr`` is not positive.
    """
    if n_steps_each < 1 or step_lr <= 0:
        raise ConfigurationError("n_steps_each and step_lr must be positive.")
    x = x_init.clone()
    sigma_last = float(sigmas[-1])
    states: list[torch.Tensor] = []
    for i in range(sigmas.numel()):
        alpha = step_lr * (float(sigmas[i]) / sigma_last) ** 2
        level = torch.full((x.shape[0],), i, dtype=torch.long, device=x.device)
        for _ in range(n_steps_each):
            z = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
            x = x + 0.5 * alpha * score_net(x, level) + math.sqrt(alpha) * z
        if return_trajectory:
            states.append(x.clone())
    return torch.stack(states) if return_trajectory else x
