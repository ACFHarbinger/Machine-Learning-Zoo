"""Residual MLP layer of the MLP encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/mlp/mlp_layer.py``.

Attributes:
    MLPLayer: ``x + act(norm(U x))``.

Example:
    >>> MLPLayer(32, NormalizationConfig(norm_type="layer"))(torch.randn(2, 5, 32)).shape
    torch.Size([2, 5, 32])
"""

from __future__ import annotations

import torch
from torch import nn

from ...modules import ActivationConfig, ActivationFunction, Normalization, NormalizationConfig


class MLPLayer(nn.Module):
    """Linear -> normalization -> activation -> residual.

    Attributes:
        hidden_dim: Width.
        U: Linear map.
        norm: Normalization.
        activation: Activation.
    """

    def __init__(
        self, hidden_dim: int, norm_config: NormalizationConfig, activation_config: ActivationConfig | None = None
    ) -> None:
        """Build the layer.

        Args:
            hidden_dim: Width.
            norm_config: Normalization configuration.
            activation_config: Activation (default ReLU).
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.U = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.norm = Normalization(
            hidden_dim,
            norm_config.norm_type,
            norm_config.epsilon,
            norm_config.learn_affine,
            norm_config.track_stats,
            norm_config.momentum,
            norm_config.n_groups,
            norm_config.k_lrnorm,
        )
        if activation_config is None:
            activation_config = ActivationConfig(name="relu")
        self.activation = ActivationFunction(activation_config=activation_config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer.

        Args:
            x: ``[B, N, H]``.

        Returns:
            ``[B, N, H]``.
        """
        batch_size, num_nodes, hidden_dim = x.shape
        out = self.U(x)
        out = self.norm(out.reshape(batch_size * num_nodes, hidden_dim)).view(batch_size, num_nodes, hidden_dim)
        return x + self.activation(out)


__all__ = ["MLPLayer"]
