"""NAR-GNN encoders: problem init embedding -> k-NN graph -> anisotropic GNN -> edge heatmap.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/nargnn/encoder.py`` and ``node_encoder.py``.
The graph layers are plain torch (see :mod:`.graph`).

Attributes:
    NARGNNEncoder: Returns ``(heatmap_logits [B, N, N], init node embeddings [B, N, E])``.
    NARGNNNodeEncoder: Returns ``(processed node embeddings [B, N, E], init node embeddings)``.

Example:
    >>> enc = NARGNNEncoder(embed_dim=16, env_name="tsp", num_layers_graph_encoder=2)
    >>> heatmap, node_embed = enc(env.reset(env.generator(batch_size=[4])))
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ..common.non_autoregressive import NonAutoregressiveEncoder
from ..subnets.embeddings import get_init_embedding
from .graph import EdgeHeatmapGenerator, SimplifiedEdgeEmbedding, SimplifiedGNNEncoder


class NARGNNEncoder(NonAutoregressiveEncoder):
    """Anisotropic GNN encoder with edge gating that predicts an edge heatmap.

    Attributes:
        env_name: Problem name (selects the init embedding).
        init_embedding: Node embedding ``td -> [B, N, E]``.
        edge_embedding: k-NN graph builder.
        graph_network: GNN stack.
        heatmap_generator: Edge head.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        env_name: str = "tsp",
        init_embedding: nn.Module | None = None,
        edge_embedding: nn.Module | None = None,
        graph_network: nn.Module | None = None,
        heatmap_generator: nn.Module | None = None,
        num_layers_heatmap_generator: int = 5,
        num_layers_graph_encoder: int = 15,
        act_fn: str = "silu",
        agg_fn: str = "mean",
        linear_bias: bool = True,
        k_sparse: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise the encoder (upstream defaults).

        Args:
            embed_dim: Node and edge size.
            env_name: Problem name.
            init_embedding: Custom node embedding.
            edge_embedding: Custom graph builder.
            graph_network: Custom GNN.
            heatmap_generator: Custom edge head.
            num_layers_heatmap_generator: Linear layers of the edge head.
            num_layers_graph_encoder: GNN layers.
            act_fn: Activation name.
            agg_fn: Aggregation name.
            linear_bias: Bias of the edge projections.
            k_sparse: Neighbours per node (None: ``max(N // 5, 10)``).
            kwargs: Ignored.
        """
        super().__init__(embed_dim=embed_dim)
        self.env_name = env_name
        self.init_embedding = get_init_embedding(env_name, embed_dim) if init_embedding is None else init_embedding
        self.edge_embedding = (
            SimplifiedEdgeEmbedding(embed_dim=embed_dim, k_sparse=k_sparse, linear_bias=linear_bias)
            if edge_embedding is None
            else edge_embedding
        )
        self.graph_network = (
            SimplifiedGNNEncoder(embed_dim=embed_dim, num_layers=num_layers_graph_encoder, act_fn=act_fn, agg_fn=agg_fn)
            if graph_network is None
            else graph_network
        )
        self.heatmap_generator = (
            EdgeHeatmapGenerator(embed_dim=embed_dim, num_layers=num_layers_heatmap_generator, linear_bias=linear_bias)
            if heatmap_generator is None
            else heatmap_generator
        )

    def _encode_graph(self, td: TensorDictBase) -> tuple[Any, torch.Tensor]:
        """Embed the nodes, build the graph and run the GNN.

        Args:
            td: Reset state ``[B]``.

        Returns:
            ``(graph, init node embeddings [B, N, E])``.
        """
        node_embed = cast(torch.Tensor, self.init_embedding(td))
        graph = self.edge_embedding(td, node_embed)
        graph.x, graph.edge_attr = self.graph_network(graph.x, graph.edge_index, graph.edge_attr)
        return graph, node_embed

    def forward(self, td: TensorDictBase, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Heatmap logits and init node embeddings.

        Args:
            td: Reset state ``[B]``.
            kwargs: Ignored.

        Returns:
            ``(heatmap_logits [B, N, N], node_embed [B, N, E])``.
        """
        graph, node_embed = self._encode_graph(td)
        return cast(torch.Tensor, self.heatmap_generator(graph)), node_embed


class NARGNNNodeEncoder(NARGNNEncoder):
    """NAR-GNN variant returning the processed node embeddings (for downstream decoders)."""

    def forward(self, td: TensorDictBase, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Processed and init node embeddings.

        Args:
            td: Reset state ``[B]``.
            kwargs: Ignored.

        Returns:
            ``(processed [B, N, E], init [B, N, E])``.
        """
        graph, node_embed = self._encode_graph(td)
        batch_size = node_embed.shape[0]
        return graph.x.reshape(batch_size, -1, graph.x.shape[1]), node_embed


__all__ = ["NARGNNEncoder", "NARGNNNodeEncoder"]
