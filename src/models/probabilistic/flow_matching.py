"""Flow Matching with the optimal-transport (straight-line) conditional path.

Implements conditional Flow Matching from "Flow Matching for Generative Modeling" (2022,
arXiv:2210.02747). A time-conditioned velocity field ``v_theta(x_t, t)`` is regressed, without
simulating the ODE, onto the conditional target velocity of the optimal-transport path

    x_t = (1 - (1 - sigma_min) t) x_0 + t x_1,        u_t = x_1 - (1 - sigma_min) x_0,

where ``x_0 ~ N(0, I)`` is prior noise and ``x_1`` is a data sample (Eq. 20-23 of the paper). With
``sigma_min = 0`` this is the rectified-flow objective ``||v_theta(x_t, t) - (x_1 - x_0)||^2``.
Sampling integrates ``dx/dt = v_theta(x, t)`` from ``t = 0`` (noise) to ``t = 1`` (data) with a
fixed-step Euler or classical fourth-order Runge-Kutta solver.

The training loss (:func:`flow_matching_loss`) and the sampler (:func:`sample_ode`) are free
functions so either can be tested or reused with another velocity network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch import nn

from ...exceptions import ConfigurationError
from ...utils.registry import register_model

__all__ = [
    "FlowMatching",
    "FlowMatchingConfig",
    "flow_matching_loss",
    "sample_ode",
    "time_embedding",
]

ODEMethod = Literal["euler", "rk4"]


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of a scalar time/noise variable.

    Args:
        t: Times of shape ``(B,)`` or ``(B, 1)``.
        dim: Embedding width (an even number).

    Returns:
        Tensor of shape ``(B, dim)`` holding ``[sin(w t), cos(w t)]`` for geometric frequencies ``w``.
    """
    t = t.reshape(-1, 1).float()
    half = dim // 2
    # Geometric frequencies from 1 to 100 cycles per unit time.
    freqs = torch.exp(torch.linspace(0.0, math.log(100.0), half, device=t.device, dtype=t.dtype))
    args = 2.0 * math.pi * t * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, num_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for _ in range(num_layers):
        layers += [nn.Linear(last, hidden_dim), nn.SiLU()]
        last = hidden_dim
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


@dataclass
class FlowMatchingConfig:
    """Hyper-parameters of :class:`FlowMatching`.

    Attributes:
        data_dim: Dimensionality of a data point.
        hidden_dim: Width of the velocity MLP.
        num_layers: Number of hidden layers of the velocity MLP.
        time_embed_dim: Width of the sinusoidal time embedding.
        sigma_min: Terminal standard deviation of the OT path (0 gives rectified flow).
    """

    data_dim: int = 2
    hidden_dim: int = 128
    num_layers: int = 3
    time_embed_dim: int = 16
    sigma_min: float = 0.0


@register_model("conditional_flow_matching")
class FlowMatching(nn.Module):
    """Time-conditioned MLP velocity field ``v_theta(x, t)`` for conditional Flow Matching."""

    def __init__(
        self,
        data_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 3,
        time_embed_dim: int = 16,
        sigma_min: float = 0.0,
    ) -> None:
        """Build the velocity network.

        Args:
            data_dim: Dimensionality of a data point.
            hidden_dim: Width of the velocity MLP.
            num_layers: Number of hidden layers of the velocity MLP.
            time_embed_dim: Width of the sinusoidal time embedding (must be even and >= 2).
            sigma_min: Terminal standard deviation of the OT path, in ``[0, 1)``.

        Raises:
            ConfigurationError: On a non-positive size, an odd ``time_embed_dim`` or a bad ``sigma_min``.
        """
        super().__init__()
        if data_dim < 1 or hidden_dim < 1 or num_layers < 1:
            raise ConfigurationError("data_dim, hidden_dim and num_layers must be positive.")
        if time_embed_dim < 2 or time_embed_dim % 2:
            raise ConfigurationError("time_embed_dim must be an even number >= 2.")
        if not 0.0 <= sigma_min < 1.0:
            raise ConfigurationError("sigma_min must lie in [0, 1).")
        self.data_dim = data_dim
        self.time_embed_dim = time_embed_dim
        self.sigma_min = sigma_min
        self.net = _mlp(data_dim + time_embed_dim, hidden_dim, data_dim, num_layers)

    @classmethod
    def from_config(cls, cfg: FlowMatchingConfig) -> FlowMatching:
        """Construct the model from a :class:`FlowMatchingConfig`."""
        return cls(
            data_dim=cfg.data_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            time_embed_dim=cfg.time_embed_dim,
            sigma_min=cfg.sigma_min,
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Evaluate the velocity field.

        Args:
            x: Points of shape ``(B, data_dim)``.
            t: Times in ``[0, 1]`` of shape ``(B,)``, ``(B, 1)`` or a scalar tensor.

        Returns:
            Velocity of shape ``(B, data_dim)``.
        """
        if t.dim() == 0 or t.numel() == 1:
            t = t.reshape(1).expand(x.shape[0])
        emb = time_embedding(t, self.time_embed_dim).to(x.dtype)
        return cast(torch.Tensor, self.net(torch.cat([x, emb], dim=-1)))

    def loss(self, x1: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Conditional Flow Matching loss on a data batch (see :func:`flow_matching_loss`)."""
        return flow_matching_loss(self, x1, sigma_min=self.sigma_min, generator=generator)

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        num_steps: int = 100,
        method: ODEMethod = "euler",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw samples by integrating the learned ODE from prior noise.

        Args:
            num_samples: Number of samples.
            num_steps: Number of fixed integration steps on ``[0, 1]``.
            method: ``"euler"`` or ``"rk4"``.
            generator: Optional RNG for the prior noise.

        Returns:
            Samples of shape ``(num_samples, data_dim)``.
        """
        device = next(self.parameters()).device
        x0 = torch.randn(num_samples, self.data_dim, generator=generator, device=device)
        return sample_ode(self, x0, num_steps=num_steps, method=method)


def flow_matching_loss(
    velocity: nn.Module,
    x1: torch.Tensor,
    x0: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    sigma_min: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Conditional Flow Matching loss with the optimal-transport path (arXiv:2210.02747, Eq. 23).

    Args:
        velocity: Module mapping ``(x_t, t)`` to a velocity of the same shape as ``x_t``.
        x1: Data batch of shape ``(B, D)``.
        x0: Optional prior noise of shape ``(B, D)``; drawn from ``N(0, I)`` when omitted.
        t: Optional times of shape ``(B,)``; drawn from ``U[0, 1]`` when omitted.
        sigma_min: Terminal standard deviation of the conditional path.
        generator: Optional RNG used for ``x0`` and ``t``.

    Returns:
        Scalar mean squared error between ``v_theta(x_t, t)`` and ``u_t = x1 - (1 - sigma_min) x0``.
    """
    if x0 is None:
        x0 = torch.randn(x1.shape, generator=generator, device=x1.device, dtype=x1.dtype)
    if t is None:
        t = torch.rand(x1.shape[0], generator=generator, device=x1.device, dtype=x1.dtype)
    tb = t.reshape(-1, *([1] * (x1.dim() - 1)))
    xt = (1.0 - (1.0 - sigma_min) * tb) * x0 + tb * x1
    target = x1 - (1.0 - sigma_min) * x0
    pred = velocity(xt, t)
    return ((pred - target) ** 2).mean()


@torch.no_grad()
def sample_ode(
    velocity: nn.Module,
    x0: torch.Tensor,
    num_steps: int = 100,
    method: ODEMethod = "euler",
    t0: float = 0.0,
    t1: float = 1.0,
) -> torch.Tensor:
    """Integrate ``dx/dt = v(x, t)`` with a fixed-step solver.

    Args:
        velocity: Module mapping ``(x, t)`` to ``dx/dt``.
        x0: Initial state at time ``t0`` of shape ``(B, D)``.
        num_steps: Number of steps.
        method: ``"euler"`` (first order) or ``"rk4"`` (classical fourth order).
        t0: Start time.
        t1: End time.

    Returns:
        State at ``t1`` with the shape of ``x0``.

    Raises:
        ConfigurationError: If ``num_steps`` is not positive or ``method`` is unknown.
    """
    if num_steps < 1:
        raise ConfigurationError("num_steps must be positive.")
    if method not in ("euler", "rk4"):
        raise ConfigurationError(f"Unknown ODE method '{method}'; use 'euler' or 'rk4'.")
    h = (t1 - t0) / num_steps
    x = x0.clone()
    n = x.shape[0]

    def f(state: torch.Tensor, time: float) -> torch.Tensor:
        return cast(torch.Tensor, velocity(state, torch.full((n,), time, device=state.device, dtype=state.dtype)))

    for i in range(num_steps):
        t = t0 + i * h
        if method == "euler":
            x = x + h * f(x, t)
        else:
            k1 = f(x, t)
            k2 = f(x + 0.5 * h * k1, t + 0.5 * h)
            k3 = f(x + 0.5 * h * k2, t + 0.5 * h)
            k4 = f(x + h * k3, t + h)
            x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x
