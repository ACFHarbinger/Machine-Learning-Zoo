"""Joint Energy-based Model (JEM): a classifier reinterpreted as an energy-based model.

Implements "Your Classifier is Secretly an Energy Based Model and You Should Treat it Like One"
(2019, arXiv:1912.03263). The logits ``f(x)`` of a standard classifier define

    p(x, y) = exp(f(x)[y]) / Z,    E(x) = -logsumexp_y f(x)[y],    p(y | x) = softmax(f(x))[y].

Training maximises ``log p(y | x) + log p(x)``: cross-entropy on labelled data plus the
contrastive-divergence estimate of the ``log p(x)`` gradient, ``dE(x)/dtheta - dE(x')/dtheta``, where
``x'`` is drawn by Stochastic Gradient Langevin Dynamics (Eq. 3 and Algorithm 1)

    x_{t+1} = x_t + alpha * d logsumexp f(x_t) / dx_t + sigma * eps,   eps ~ N(0, I).

SGLD chains are persistent: they start from a replay buffer that is re-initialised from uniform
noise with probability ``reinit_freq`` (paper defaults: buffer 10000, reinit 0.05, alpha 1,
sigma 0.01, 20 steps). The loss (:func:`jem_loss`), the sampler (:func:`sgld_sample`) and the
:class:`ReplayBuffer` are separate so each can be tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from ...exceptions import ConfigurationError
from ...utils.registry import register_model

__all__ = ["JEM", "JEMConfig", "ReplayBuffer", "jem_loss", "sgld_sample"]


@dataclass
class JEMConfig:
    """Hyper-parameters of :class:`JEM`.

    Attributes:
        input_dim: Dimensionality of an input.
        num_classes: Number of classes (logits).
        hidden_dim: Width of the classifier MLP.
        num_layers: Number of hidden layers.
    """

    input_dim: int = 2
    num_classes: int = 2
    hidden_dim: int = 128
    num_layers: int = 2


@register_model("jem")
class JEM(nn.Module):
    """MLP classifier whose logits also define the energy ``E(x) = -logsumexp f(x)``."""

    def __init__(self, input_dim: int = 2, num_classes: int = 2, hidden_dim: int = 128, num_layers: int = 2) -> None:
        """Build the classifier.

        Args:
            input_dim: Dimensionality of an input.
            num_classes: Number of classes.
            hidden_dim: Width of the MLP.
            num_layers: Number of hidden layers.

        Raises:
            ConfigurationError: On non-positive sizes or fewer than two classes.
        """
        super().__init__()
        if input_dim < 1 or hidden_dim < 1 or num_layers < 1 or num_classes < 2:
            raise ConfigurationError("Sizes must be positive and num_classes >= 2.")
        self.input_dim = input_dim
        self.num_classes = num_classes
        layers: list[nn.Module] = []
        last = input_dim
        for _ in range(num_layers):
            # Smooth activations give useful input-gradients for SGLD.
            layers += [nn.Linear(last, hidden_dim), nn.SiLU()]
            last = hidden_dim
        layers.append(nn.Linear(last, num_classes))
        self.net = nn.Sequential(*layers)

    @classmethod
    def from_config(cls, cfg: JEMConfig) -> JEM:
        """Construct the model from a :class:`JEMConfig`."""
        return cls(cfg.input_dim, cfg.num_classes, cfg.hidden_dim, cfg.num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits ``f(x)`` of shape ``(B, num_classes)``."""
        return cast(torch.Tensor, self.net(x))

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        """Return the energy ``E(x) = -logsumexp f(x)`` of shape ``(B,)``."""
        return -torch.logsumexp(self.forward(x), dim=-1)


class ReplayBuffer:
    """Persistent SGLD chain store with uniform-noise re-initialisation."""

    def __init__(
        self,
        size: int,
        sample_shape: tuple[int, ...],
        low: float = -1.0,
        high: float = 1.0,
        reinit_freq: float = 0.05,
        generator: torch.Generator | None = None,
    ) -> None:
        """Fill the buffer with uniform noise on ``[low, high]``.

        Args:
            size: Number of stored chains (paper: 10000).
            sample_shape: Shape of one sample.
            low: Lower bound of the uniform initialisation.
            high: Upper bound of the uniform initialisation.
            reinit_freq: Probability of replacing a drawn chain by fresh noise (paper: 0.05).
            generator: Optional RNG used by every draw from the buffer.

        Raises:
            ConfigurationError: On a non-positive size, empty range or a frequency outside ``[0, 1]``.
        """
        if size < 1 or not high > low or not 0.0 <= reinit_freq <= 1.0:
            raise ConfigurationError("Need size >= 1, high > low and reinit_freq in [0, 1].")
        self.size = size
        self.sample_shape = tuple(sample_shape)
        self.low = low
        self.high = high
        self.reinit_freq = reinit_freq
        self.generator = generator
        self.buffer = self.uniform(size)

    def uniform(self, n: int) -> torch.Tensor:
        """Draw ``n`` samples from the uniform initial distribution."""
        u = torch.rand((n, *self.sample_shape), generator=self.generator)
        return self.low + (self.high - self.low) * u

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw chain starts: buffer entries, each re-initialised with probability ``reinit_freq``.

        Args:
            batch_size: Number of chains.

        Returns:
            ``(x, indices, reinit_mask)``: starting points ``(batch_size, *sample_shape)``, the buffer
            indices they came from and a boolean mask of the entries replaced by fresh noise.
        """
        idx = torch.randint(0, self.size, (batch_size,), generator=self.generator)
        x = self.buffer[idx].clone()
        reinit = torch.rand(batch_size, generator=self.generator) < self.reinit_freq
        if reinit.any():
            x[reinit] = self.uniform(int(reinit.sum()))
        return x, idx, reinit

    def update(self, indices: torch.Tensor, samples: torch.Tensor) -> None:
        """Write evolved chains back to their buffer slots."""
        self.buffer[indices] = samples.detach().to(self.buffer.device, self.buffer.dtype)


def sgld_sample(
    model: JEM,
    x_init: torch.Tensor,
    n_steps: int = 20,
    step_size: float = 1.0,
    noise_std: float = 0.01,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Run SGLD on ``log p(x) = -E(x) + const`` (Eq. 3 of arXiv:1912.03263).

    The model's parameter gradients are left untouched.

    Args:
        model: Energy model exposing ``energy(x)``.
        x_init: Chain starts of shape ``(B, ...)``.
        n_steps: Number of SGLD steps (paper: 20).
        step_size: Gradient step ``alpha`` (paper: 1).
        noise_std: Noise standard deviation ``sigma`` (paper: 0.01).
        generator: Optional RNG for the Langevin noise.

    Returns:
        Detached samples with the shape of ``x_init``.
    """
    was_training = model.training
    model.eval()
    x = x_init.detach().clone()
    for _ in range(n_steps):
        x.requires_grad_(True)
        grad = torch.autograd.grad((-model.energy(x)).sum(), x)[0]
        noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        x = (x + step_size * grad + noise_std * noise).detach()
    model.train(was_training)
    return x


def jem_loss(
    model: JEM,
    x: torch.Tensor,
    y: torch.Tensor,
    buffer: ReplayBuffer,
    n_steps: int = 20,
    step_size: float = 1.0,
    noise_std: float = 0.01,
    gen_weight: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """JEM objective: cross-entropy plus the SGLD contrastive-divergence term for ``log p(x)``.

    Draws chain starts from ``buffer``, evolves them with :func:`sgld_sample`, writes them back and
    returns ``CE(f(x), y) + gen_weight * (mean E(x) - mean E(x'))``.

    Args:
        model: The JEM classifier.
        x: Labelled inputs of shape ``(B, ...)``.
        y: Integer labels of shape ``(B,)``.
        buffer: Persistent SGLD replay buffer.
        n_steps: SGLD steps per update.
        step_size: SGLD gradient step.
        noise_std: SGLD noise standard deviation.
        gen_weight: Weight of the generative term.
        generator: Optional RNG for the SGLD noise.

    Returns:
        ``(loss, parts)`` where ``parts`` holds ``ce``, ``gen``, ``energy_data``, ``energy_sample``
        and the SGLD samples ``x_sample``.
    """
    x_start, idx, _ = buffer.sample(x.shape[0])
    x_sample = sgld_sample(
        model,
        x_start.to(x.device, x.dtype),
        n_steps=n_steps,
        step_size=step_size,
        noise_std=noise_std,
        generator=generator,
    )
    buffer.update(idx, x_sample)
    ce = F.cross_entropy(model(x), y)
    e_data = model.energy(x).mean()
    e_sample = model.energy(x_sample).mean()
    gen = e_data - e_sample
    loss = ce + gen_weight * gen
    return loss, {
        "ce": ce.detach(),
        "gen": gen.detach(),
        "energy_data": e_data.detach(),
        "energy_sample": e_sample.detach(),
        "x_sample": x_sample,
    }
