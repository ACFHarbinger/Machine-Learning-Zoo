"""Hypernetwork that generates positive reward/cost weights from performance metrics and a cyclic time index.

Adapted from WSmart-Route ``logic/src/models/meta/hypernet/hypernetwork.py``. Vocabulary change: upstream
``n_days`` / ``day`` (day of the year) is ``period`` / ``time_index`` here; the network itself is unchanged.

Difference from upstream: upstream built its normalization layers as
``Normalization(hidden_dim, normalization, learn_affine)``, which passes ``learn_affine`` into the third
positional parameter, ``eps_alpha``, so the layers ran with ``eps=1.0`` (True) and the default affine setting.
The port passes ``learn_affine=`` by keyword and keeps the default epsilon (1e-5).

Attributes:
    HyperNetwork: MLP over ``[metrics, time embedding]`` with a Softplus output (registered as
        ``"nco_hypernetwork"``).

Example:
    >>> net = HyperNetwork(input_dim=6, output_dim=3)
    >>> weights = net(torch.rand(4, 6), torch.tensor([0, 5, 400, 7]))
    >>> weights.shape
    torch.Size([4, 3])
"""

from __future__ import annotations

import torch
from torch import nn

from ...registry import register_model
from ..subnets.modules import ActivationFunction, Normalization


@register_model("nco_hypernetwork")
class HyperNetwork(nn.Module):
    """Adaptive weight generator.

    Projects a metric vector and a learned embedding of the cyclic time index (``time_index % period``) to
    ``output_dim`` positive weights, used to scale the components of a composite reward.

    Attributes:
        input_dim: Metric vector size.
        output_dim: Number of generated weights.
        period: Cycle length of the time index (upstream: 365 days).
        time_embedding: Embedding of the time index.
        layers: Fusion MLP.
        activation: Softplus keeping the weights positive.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        period: int = 365,
        embed_dim: int = 16,
        hidden_dim: int = 64,
        normalization: str = "layer",
        activation: str = "relu",
        learn_affine: bool = True,
        bias: bool = True,
    ) -> None:
        """Build the hypernetwork.

        Args:
            input_dim: Metric vector size.
            output_dim: Number of weights to generate.
            period: Cycle length of the time index.
            embed_dim: Time embedding size.
            hidden_dim: Width of the fusion layers.
            normalization: Normalization type (``"layer"``, ``"batch"``, ...).
            activation: Activation name (``"relu"``, ``"silu"``, ...).
            learn_affine: Learn the normalization gain and bias.
            bias: Bias terms in the linear layers.
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.period = period
        self.time_embedding = nn.Embedding(period, embed_dim)

        combined_dim = input_dim + embed_dim
        self.layers = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim, bias=bias),
            Normalization(hidden_dim, normalization, learn_affine=learn_affine),
            ActivationFunction(activation),
            nn.Linear(hidden_dim, hidden_dim, bias=bias),
            Normalization(hidden_dim, normalization, learn_affine=learn_affine),
            ActivationFunction(activation),
            nn.Linear(hidden_dim, output_dim, bias=bias),
        )
        self.activation = nn.Softplus()
        self.init_weights()

    def init_weights(self) -> None:
        """Xavier-uniform weights and zero biases for every linear layer."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, metrics: torch.Tensor, time_index: torch.Tensor) -> torch.Tensor:
        """Generate the weights.

        Args:
            metrics: ``[B, input_dim]``.
            time_index: ``[B]`` long (wrapped modulo :attr:`period`).

        Returns:
            Positive weights ``[B, output_dim]``.
        """
        time_embed = self.time_embedding(time_index % self.period)
        combined = torch.cat([metrics, time_embed], dim=1)
        return self.activation(self.layers(combined))


__all__ = ["HyperNetwork"]
