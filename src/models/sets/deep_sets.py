"""
Deep Sets: sum-decomposition models for sets.

A function on sets is permutation invariant when it can be written as ``rho(sum_i phi(x_i))``.
``DeepSets`` implements that invariant model, with an optional stack of permutation-equivariant
layers before the pooling (the paper's equivariant layer ``sigma(x Lambda - 1 pool(x) Gamma)``).

Variable set sizes are handled with a boolean mask of shape ``(B, N)`` where ``True`` marks a real
element and ``False`` a padded one. Padded elements never reach the pooled representation, so the
output does not depend on what the padding contains.

Reference:
    Deep Sets, 2017, arXiv:1703.06114 (NeurIPS 2017).
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from ...exceptions import ConfigurationError
from ...utils.registry import register_model
from ..base import BaseModel

__all__ = ["DeepSets", "PermEquivariant", "masked_pool"]

_POOLS = ("sum", "mean", "max")


def masked_pool(x: torch.Tensor, mask: torch.Tensor | None, pool: str = "sum", keepdim: bool = False) -> torch.Tensor:
    """Pool a batch of sets over the element axis, ignoring padded elements.

    Args:
        x: Element features of shape ``(B, N, D)``.
        mask: Optional boolean mask of shape ``(B, N)``; ``True`` marks real elements.
        pool: One of ``"sum"``, ``"mean"`` or ``"max"``.
        keepdim: Keep the element axis (size 1) in the result.

    Returns:
        Pooled tensor of shape ``(B, D)`` (or ``(B, 1, D)`` with ``keepdim``).

    Raises:
        ConfigurationError: If ``pool`` is not a known pooling mode.
    """
    if pool not in _POOLS:
        raise ConfigurationError(f"Unknown set pooling '{pool}'; choose one of {_POOLS}.")
    if mask is None:
        if pool == "sum":
            return x.sum(dim=1, keepdim=keepdim)
        if pool == "mean":
            return x.mean(dim=1, keepdim=keepdim)
        return x.max(dim=1, keepdim=keepdim).values
    m = mask.unsqueeze(-1).to(dtype=torch.bool)
    if pool == "max":
        filled = x.masked_fill(~m, torch.finfo(x.dtype).min)
        return filled.max(dim=1, keepdim=keepdim).values
    zeroed = x.masked_fill(~m, 0.0)
    total = zeroed.sum(dim=1, keepdim=keepdim)
    if pool == "sum":
        return total
    count = m.to(x.dtype).sum(dim=1, keepdim=keepdim).clamp_min(1.0)
    return total / count


class PermEquivariant(nn.Module):
    """Permutation-equivariant layer ``f(x)_i = Lambda x_i - Gamma pool(x)``.

    The pooled term is shared by every element, so permuting the inputs permutes the outputs in the
    same way. ``pool="max"`` matches the paper's max-pool variant; ``"sum"`` and ``"mean"`` give the
    other variants. The non-linearity is applied by the caller (``DeepSets``) so the layer can be used
    as a plain linear map.

    Attributes:
        pool: Pooling used for the shared term.
    """

    def __init__(self, in_dim: int, out_dim: int, pool: str = "max") -> None:
        """Initialise the layer.

        Args:
            in_dim: Input feature size per element.
            out_dim: Output feature size per element.
            pool: Pooling for the shared term: ``"sum"``, ``"mean"`` or ``"max"``.

        Raises:
            ConfigurationError: If ``pool`` is unknown.
        """
        super().__init__()
        if pool not in _POOLS:
            raise ConfigurationError(f"Unknown set pooling '{pool}'; choose one of {_POOLS}.")
        self.pool = pool
        self.lam = nn.Linear(in_dim, out_dim)
        self.gamma = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the layer.

        Args:
            x: Element features of shape ``(B, N, in_dim)``.
            mask: Optional boolean mask ``(B, N)``; ``True`` marks real elements.

        Returns:
            Tensor of shape ``(B, N, out_dim)``.
        """
        pooled = masked_pool(x, mask, self.pool, keepdim=True)
        return cast(torch.Tensor, self.lam(x) - self.gamma(pooled))


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, n_layers: int, activation: type[nn.Module]) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = in_dim
    for _ in range(max(n_layers - 1, 0)):
        layers += [nn.Linear(dim, hidden_dim), activation()]
        dim = hidden_dim
    layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


@register_model("deep_sets")
class DeepSets(BaseModel):
    """Permutation-invariant set model ``rho(pool_i phi(x_i))``.

    ``phi`` is an optional stack of ``PermEquivariant`` layers followed by a per-element MLP; ``rho``
    is an MLP on the pooled representation.

    Attributes:
        output_type: ``"prediction"`` returns ``rho`` outputs, ``"embedding"`` the pooled features.
        pool: Pooling of the per-element features (``"sum"`` is the paper's sum decomposition).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 64,
        phi_layers: int = 2,
        rho_layers: int = 2,
        equivariant_layers: int = 0,
        equivariant_pool: str = "max",
        pool: str = "sum",
        activation: type[nn.Module] = nn.ELU,
        output_type: str = "prediction",
    ) -> None:
        """Initialise the model.

        Args:
            input_dim: Feature size of each set element.
            output_dim: Output size of ``rho``.
            hidden_dim: Width of every hidden layer and of the set embedding.
            phi_layers: Number of linear layers in the per-element MLP ``phi``.
            rho_layers: Number of linear layers in ``rho``.
            equivariant_layers: Number of ``PermEquivariant`` layers before ``phi``.
            equivariant_pool: Pooling inside the equivariant layers.
            pool: Pooling of ``phi`` features into the set embedding.
            activation: Activation class used between layers.
            output_type: ``"prediction"`` or ``"embedding"``.

        Raises:
            ConfigurationError: If ``pool`` is unknown.
        """
        super().__init__()
        if pool not in _POOLS:
            raise ConfigurationError(f"Unknown set pooling '{pool}'; choose one of {_POOLS}.")
        self.output_type = output_type
        self.pool = pool
        self.equivariant = nn.ModuleList()
        self.eq_act = activation()
        dim = input_dim
        for _ in range(equivariant_layers):
            self.equivariant.append(PermEquivariant(dim, hidden_dim, equivariant_pool))
            dim = hidden_dim
        self.phi = nn.Sequential(_mlp(dim, hidden_dim, hidden_dim, phi_layers, activation), activation())
        self.rho = _mlp(hidden_dim, hidden_dim, output_dim, rho_layers, activation)

    def encode_elements(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Per-element (permutation-equivariant) features ``phi(x_i)``.

        Args:
            x: Sets of shape ``(B, N, input_dim)``.
            mask: Optional boolean mask ``(B, N)``; ``True`` marks real elements.

        Returns:
            Tensor of shape ``(B, N, hidden_dim)``.
        """
        h = x
        for layer in self.equivariant:
            h = self.eq_act(layer(h, mask))
        return cast(torch.Tensor, self.phi(h))

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_embedding: bool | None = None,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Sets of shape ``(B, N, input_dim)``.
            mask: Optional boolean mask ``(B, N)``; ``True`` marks real elements.
            return_embedding: Return the pooled set embedding instead of ``rho`` outputs. Defaults to
                ``output_type == "embedding"``.
            return_sequence: Return the per-element features ``(B, N, hidden_dim)`` (equivariant).

        Returns:
            ``(B, output_dim)`` predictions, ``(B, hidden_dim)`` embeddings or per-element features.
        """
        h = self.encode_elements(x, mask)
        if return_sequence:
            return h
        z = masked_pool(h, mask, self.pool)
        should_embed = return_embedding if return_embedding is not None else self.output_type == "embedding"
        if should_embed:
            return z
        return cast(torch.Tensor, self.rho(z))
