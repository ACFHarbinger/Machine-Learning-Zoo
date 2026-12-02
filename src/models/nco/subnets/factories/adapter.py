"""Autoregressive-encoder adapter that runs any of the graph encoders on a routing state.

New in the zoo (upstream wired the encoders inside each model): it turns a reset state into the inputs each graph
encoder takes, so an encoder plugs into
:class:`~src.models.nco.common.AutoregressivePolicy` and any attention-model style decoder. It builds:

* node features with the problem's init embedding (``[B, N, embed_dim]``);
* an adjacency from ``td["edges"]`` when the state has one (True/1 = edge), else a k-nearest-neighbour adjacency
  of ``td["locs"]`` (:func:`~src.models.nco.subnets.encoders.graph_inputs.knn_adjacency`; ``k_neighbors=None`` =
  complete graph). Node 0 is treated as a depot connected to and from every node only when the problem has one
  (``add_depot=None``, the default, reads this from a ``"depot"`` entry in the state; the zoo's routing problems,
  TSP included, all prepend a depot to ``locs``). Pass ``add_depot=False`` for states whose node 0 is an ordinary
  city;

and calls the encoder with the arguments it takes:

========================  =============================================================
GAT, MLP                  ``encoder(x)``
GAC                       ``encoder(x, edges=adjacency)``
TGC, GCN                  ``encoder(x, adjacency)``
GGAC                      ``encoder(x, mask=~adjacency, dist=distance matrix of locs)``
any other module          ``encoder(x)``
========================  =============================================================

Attributes:
    GraphEncoderAdapter: ``td -> node embeddings [B, N, embed_dim]``.

Example:
    >>> enc = GraphEncoderAdapter("tsp", "tgc", embed_dim=16, k_neighbors=3, n_heads=2, n_layers=1, n_sublayers=1)
    >>> policy = AutoregressivePolicy(enc, my_decoder, env_name="tsp", embed_dim=16)
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from .....exceptions import ConfigurationError
from ...common.autoregressive import AutoregressiveEncoder
from ..embeddings import get_init_embedding
from ..encoders.gac import GraphAttConvEncoder
from ..encoders.gcn import GraphConvolutionEncoder
from ..encoders.ggac import GatedGraphAttConvEncoder
from ..encoders.graph_inputs import knn_adjacency
from ..encoders.tgc import TransGraphConvEncoder
from ..modules import get_distance_matrix
from .registry import create_encoder


class GraphEncoderAdapter(AutoregressiveEncoder):
    """Init embedding + graph inputs + a graph encoder.

    Attributes:
        init_embedding: Problem init embedding.
        encoder: The graph encoder.
        k_neighbors: Neighbours per customer of the built adjacency (None = complete graph).
        add_depot: Node 0 is a depot hub of the built adjacency (None = when the state has ``"depot"``).
    """

    def __init__(
        self,
        env_name: str,
        encoder: str | nn.Module,
        embed_dim: int = 128,
        k_neighbors: float | None = None,
        init_embedding: nn.Module | None = None,
        add_depot: bool | None = None,
        **encoder_kwargs: Any,
    ) -> None:
        """Build the adapter.

        Args:
            env_name: Problem name (selects the init embedding).
            encoder: Factory name (``"gat"``, ``"gac"``, ``"gcn"``, ``"ggac"``, ``"mlp"``, ``"tgc"``, ...) or a module.
            embed_dim: Embedding dimension (also passed to the factory as ``embed_dim``).
            k_neighbors: Neighbours per customer (int), a fraction of the customers (float), or None.
            init_embedding: Replaces the problem's init embedding.
            add_depot: Connect node 0 to and from every node in the kNN graph. None: when the state has ``"depot"``.
            encoder_kwargs: Encoder configuration (with a factory name). GCN and MLP take their width from
                ``feed_forward_hidden``, which must equal ``embed_dim``.

        Raises:
            ConfigurationError: If the encoder width differs from ``embed_dim``.
        """
        super().__init__(embed_dim=embed_dim)
        self.init_embedding = init_embedding if init_embedding is not None else get_init_embedding(env_name, embed_dim)
        if isinstance(encoder, str):
            encoder = create_encoder(encoder, embed_dim=embed_dim, **encoder_kwargs)
        width = getattr(encoder, "embed_dim", None)
        if isinstance(width, int) and width != embed_dim:
            raise ConfigurationError(
                f"{type(encoder).__name__} has width {width} but the init embedding has {embed_dim}; set "
                "feed_forward_hidden = embed_dim for the GCN and MLP encoders"
            )
        self.encoder = encoder
        self.k_neighbors = k_neighbors
        self.add_depot = add_depot

    def adjacency(self, td: TensorDictBase) -> torch.Tensor:
        """The graph of the state: ``td["edges"]`` when present, else the kNN graph of ``td["locs"]``.

        Args:
            td: Reset state ``[B]``.

        Returns:
            ``[B, N, N]`` bool (True = edge).
        """
        edges = td.get("edges", None)
        if edges is not None:
            return cast(torch.Tensor, edges).bool()
        add_depot = "depot" in td if self.add_depot is None else self.add_depot
        return knn_adjacency(cast(torch.Tensor, td["locs"]), self.k_neighbors, add_depot=add_depot)

    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor:
        """Encode the state.

        Args:
            td: Reset state ``[B]``.
            kwargs: Ignored.

        Returns:
            Node embeddings ``[B, N, embed_dim]``.
        """
        x = self.init_embedding(td)
        encoder = self.encoder
        if isinstance(encoder, GraphAttConvEncoder):
            return cast(torch.Tensor, encoder(x, edges=self.adjacency(td)))
        if isinstance(encoder, (TransGraphConvEncoder, GraphConvolutionEncoder)):
            return cast(torch.Tensor, encoder(x, self.adjacency(td)))
        if isinstance(encoder, GatedGraphAttConvEncoder):
            dist = get_distance_matrix(cast(torch.Tensor, td["locs"]))
            return cast(torch.Tensor, encoder(x, mask=~self.adjacency(td), dist=dist))
        return cast(torch.Tensor, encoder(x))


__all__ = ["GraphEncoderAdapter"]
