"""Tiny NCO models for the unit tests, built only from the shared building blocks of :mod:`src.models.nco`.

They are test fixtures (not registered with the model registry): an attention encoder over the problem's init
embedding and a single-head pointer decoder over the problem's step context.
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
from src.models.nco.common import (
    AutoregressiveDecoder,
    AutoregressiveEncoder,
    AutoregressivePolicy,
    NonAutoregressiveDecoder,
    NonAutoregressiveEncoder,
    NonAutoregressivePolicy,
)
from src.models.nco.subnets.embeddings import get_context_embedding, get_init_embedding
from src.models.nco.subnets.encoders.common import MultiHeadAttentionEncoder
from tensordict import TensorDictBase
from torch import nn

EMBED_DIM = 16


class TinyEncoder(AutoregressiveEncoder):
    """Init embedding followed by one attention layer."""

    def __init__(self, env_name: str, embed_dim: int = EMBED_DIM) -> None:
        super().__init__(embed_dim=embed_dim)
        self.init_embedding = get_init_embedding(env_name, embed_dim)
        self.layers = MultiHeadAttentionEncoder(
            n_heads=2, embed_dim=embed_dim, n_layers=1, feed_forward_hidden=32, dropout_rate=0.0
        )

    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor:
        return cast(torch.Tensor, self.layers(self.init_embedding(td)))


class TinyPointerDecoder(AutoregressiveDecoder):
    """Single-head pointer: ``tanh``-clipped compatibility of the step context with every node."""

    def __init__(self, env_name: str, embed_dim: int = EMBED_DIM) -> None:
        super().__init__(embed_dim=embed_dim)
        self.context = get_context_embedding(env_name, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)

    def forward(self, td: TensorDictBase, cache: Any, num_starts: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        nodes = cast(torch.Tensor, cache)
        query = self.query(self.context(nodes, td))  # [B, 1, E]
        logits = torch.matmul(query, nodes.transpose(1, 2)).squeeze(1) / math.sqrt(self.embed_dim)
        return 10.0 * torch.tanh(logits), cast(torch.Tensor, td["action_mask"])


def tiny_policy(env_name: str, seed: int = 0) -> AutoregressivePolicy:
    """A seeded tiny autoregressive policy.

    Args:
        env_name: Problem name.
        seed: Seed of the parameters and of the sampling generator.

    Returns:
        The policy.
    """
    torch.manual_seed(seed)
    return AutoregressivePolicy(
        encoder=TinyEncoder(env_name),
        decoder=TinyPointerDecoder(env_name),
        env_name=env_name,
        embed_dim=EMBED_DIM,
        seed=seed,
    )


class TinyHeatmapEncoder(NonAutoregressiveEncoder):
    """Edge heatmap ``[B, N, N]`` from node embeddings (bilinear scores)."""

    def __init__(self, env_name: str, embed_dim: int = EMBED_DIM) -> None:
        super().__init__(embed_dim=embed_dim)
        self.init_embedding = get_init_embedding(env_name, embed_dim)
        self.bilinear = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor:
        h = self.init_embedding(td)
        return torch.matmul(self.bilinear(h), h.transpose(1, 2))


class TinyHeatmapDecoder(NonAutoregressiveDecoder):
    """Logits = heatmap row of the current node."""

    def forward(
        self, td: TensorDictBase, heatmap: torch.Tensor, env: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        current = cast(torch.Tensor, td["current_node"]).reshape(-1)
        rows = torch.arange(current.size(0), device=current.device)
        return heatmap[rows, current], cast(torch.Tensor, td["action_mask"])


class TinyHeatmapPolicy(NonAutoregressivePolicy):
    """Heatmap encoder + step decoder; ``forward`` decodes with :meth:`common_decoding`."""

    def forward(
        self, td: TensorDictBase, env: Any = None, strategy: str = "sampling", num_starts: int = 1, **kwargs: Any
    ) -> dict[str, Any]:
        assert self.encoder is not None
        heatmap = self.encoder(td)
        if num_starts > 1:
            kwargs.setdefault("num_starts", num_starts)
        log_probs, actions, final, _ = self.common_decoding(strategy, td, env, heatmap, **kwargs)
        return {
            "reward": final["reward"],
            "actions": actions,
            "log_likelihood": log_probs.sum(dim=1),
            "heatmap": heatmap,
        }


def tiny_heatmap_policy(env_name: str, seed: int = 0) -> TinyHeatmapPolicy:
    """A seeded tiny non-autoregressive policy.

    Args:
        env_name: Problem name.
        seed: Parameter seed.

    Returns:
        The policy.
    """
    torch.manual_seed(seed)
    return TinyHeatmapPolicy(encoder=TinyHeatmapEncoder(env_name), decoder=TinyHeatmapDecoder(), env_name=env_name)


class LocsEncoder(AutoregressiveEncoder):
    """Parameter-free encoder: the node coordinates."""

    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor:
        return cast(torch.Tensor, td["locs"])


class DistanceDecoder(AutoregressiveDecoder):
    """Logits ``-sign * 10 * distance`` from the current node: nearest neighbour (sign 1) or farthest (-1)."""

    def __init__(self, sign: float = 1.0) -> None:
        super().__init__(embed_dim=2)
        self.sign = sign

    def forward(self, td: TensorDictBase, cache: Any, num_starts: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        locs = cast(torch.Tensor, cache)
        current = cast(torch.Tensor, td["current_node"]).reshape(-1)
        here = locs[torch.arange(locs.size(0)), current].unsqueeze(1)
        return -self.sign * 10.0 * (locs - here).norm(dim=-1), cast(torch.Tensor, td["action_mask"])


def heuristic_policy(env_name: str, nearest: bool = True) -> AutoregressivePolicy:
    """Parameter-free nearest- (or farthest-) neighbour policy.

    Args:
        env_name: Problem name.
        nearest: Nearest neighbour when True, farthest neighbour otherwise.

    Returns:
        The policy.
    """
    return AutoregressivePolicy(
        encoder=LocsEncoder(embed_dim=2), decoder=DistanceDecoder(1.0 if nearest else -1.0), env_name=env_name
    )
