"""Initial node embeddings of the routing problems.

:class:`RoutingInitEmbedding` is adapted from WSmart-Route
``logic/src/models/subnets/embeddings/ptp.py`` (``PTPInitEmbedding``): customers are embedded from their
coordinates plus per-node scalar features with one linear map, the depot with its own linear map on its
coordinates. The per-problem classes only choose the feature keys (upstream's per-node "waste" feature becomes
the problem's own feature): TSP none, CVRP ``demand``, OP ``prize``, PCTSP ``deterministic_prize`` and
``penalty``.

Works on raw instances (``locs`` ``[B, N, 2]`` without the depot) and on reset states (depot prepended,
``[B, N + 1, 2]``); the output always has the depot at index 0: ``[B, N + 1, embed_dim]``.

Attributes:
    RoutingInitEmbedding: Configurable init embedding.
    TSPInitEmbedding, CVRPInitEmbedding, OPInitEmbedding, PCTSPInitEmbedding: Registered per-problem classes.

Example:
    >>> emb = get_init_embedding("cvrp", embed_dim=128)
    >>> emb(env.reset(instances)).shape
    torch.Size([B, N + 1, 128])
"""

from __future__ import annotations

from typing import ClassVar, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from .registry import INIT_EMBEDDING_REGISTRY, register_embedding


def node_features(td: TensorDictBase, keys: tuple[str, ...], num_nodes: int) -> list[torch.Tensor]:
    """Per-node scalar features ``[B, num_nodes, 1]``, left-padded with zeros (depot) when shorter.

    Args:
        td: Instance or state.
        keys: Feature keys (``[B, N]`` or ``[B, N + 1]`` each; missing keys give zeros).
        num_nodes: Target node count.

    Returns:
        One tensor per key.
    """
    locs = cast(torch.Tensor, td["locs"])
    out: list[torch.Tensor] = []
    for key in keys:
        value = cast(torch.Tensor | None, td.get(key, None))
        if value is None:
            value = torch.zeros(locs.size(0), num_nodes, device=locs.device)
        value = value.to(locs.dtype)
        if value.size(-1) < num_nodes:
            pad = torch.zeros(value.size(0), num_nodes - value.size(-1), device=value.device, dtype=value.dtype)
            value = torch.cat([pad, value], dim=-1)
        out.append(value.unsqueeze(-1))
    return out


def depot_in_locs(td: TensorDictBase) -> bool:
    """Whether ``td["locs"]`` already holds the depot at index 0.

    Args:
        td: Instance or state.

    Returns:
        True for reset states.
    """
    locs = cast(torch.Tensor, td["locs"])
    if "action_mask" in td:
        return cast(torch.Tensor, td["action_mask"]).size(-1) == locs.size(-2)
    depot = cast(torch.Tensor, td["depot"])
    return bool(torch.allclose(locs[:, 0, :], depot, atol=1e-4))


class RoutingInitEmbedding(nn.Module):
    """Customer features ``[x, y, *features]`` -> ``node_embed``; depot ``[x, y]`` -> ``depot_embed``.

    Attributes:
        features: Per-node feature keys.
        node_dim: ``2 + len(features)``.
        node_embed: Customer projection.
        depot_embed: Depot projection.
    """

    features: ClassVar[tuple[str, ...]] = ()

    def __init__(self, embed_dim: int = 128, features: tuple[str, ...] | None = None, **kwargs: object) -> None:
        """Build the projections.

        Args:
            embed_dim: Embedding dimension.
            features: Override of the class feature keys.
            kwargs: Ignored.
        """
        super().__init__()
        if features is not None:
            self.features = tuple(features)
        self.embed_dim = embed_dim
        self.node_dim = 2 + len(self.features)
        self.node_embed = nn.Linear(self.node_dim, embed_dim)
        self.depot_embed = nn.Linear(2, embed_dim)

    def forward(self, td: TensorDictBase) -> torch.Tensor:
        """Embed the nodes.

        Args:
            td: Instance or reset state.

        Returns:
            ``[B, N + 1, embed_dim]`` (depot first).
        """
        locs = cast(torch.Tensor, td["locs"])
        depot = cast(torch.Tensor, td["depot"])
        if depot_in_locs(td):
            customers = locs[:, 1:]
            feats = [f[:, 1:] for f in node_features(td, self.features, locs.size(1))]
        else:
            customers = locs
            feats = [f[:, -locs.size(1) :] for f in node_features(td, self.features, locs.size(1) + 1)]
        customer_emb = self.node_embed(torch.cat([customers, *feats], dim=-1))
        return torch.cat([self.depot_embed(depot).unsqueeze(1), customer_emb], dim=1)


@register_embedding(INIT_EMBEDDING_REGISTRY, "tsp")
class TSPInitEmbedding(RoutingInitEmbedding):
    """TSP: coordinates only."""

    features: ClassVar[tuple[str, ...]] = ()


@register_embedding(INIT_EMBEDDING_REGISTRY, "cvrp")
class CVRPInitEmbedding(RoutingInitEmbedding):
    """CVRP: coordinates and demand."""

    features: ClassVar[tuple[str, ...]] = ("demand",)


@register_embedding(INIT_EMBEDDING_REGISTRY, "op", "op_required")
class OPInitEmbedding(RoutingInitEmbedding):
    """OP: coordinates and prize."""

    features: ClassVar[tuple[str, ...]] = ("prize",)


@register_embedding(INIT_EMBEDDING_REGISTRY, "pctsp")
class PCTSPInitEmbedding(RoutingInitEmbedding):
    """PCTSP: coordinates, deterministic prize and penalty."""

    features: ClassVar[tuple[str, ...]] = ("deterministic_prize", "penalty")


__all__ = [
    "CVRPInitEmbedding",
    "OPInitEmbedding",
    "PCTSPInitEmbedding",
    "RoutingInitEmbedding",
    "TSPInitEmbedding",
    "depot_in_locs",
    "node_features",
]
