"""MDAM graph attention encoder with the embedding-glimpse re-encoding (``change``).

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/mdam/encoder.py`` (``MDAMGraphAttentionEncoder``)
and ``encoders/mdam/mdam_attention_layer.py`` (a transformer layer with ReLU feed-forward and plain residuals,
which is the foundation's :class:`~src.models.nco.subnets.encoders.common.MultiHeadAttentionLayerBase` with a
ReLU activation and ``"skip"`` connections, reused here). Paper: "Multi-Decoder Attention Model with Embedding
Glimpse for Solving Vehicle Routing Problems" (AAAI 2021, arXiv:2012.10638).

The last layer keeps its attention weights ``attn`` and values ``V``. During decoding, :meth:`change` re-runs only
that layer's aggregation with the attention restricted to the still-feasible nodes (the "embedding glimpse"), then
the residual, norms and feed-forward, giving updated node embeddings without re-encoding from scratch.

Interface change: the encoder can hold the problem's init embedding (``init_embedding``), so it maps a state to
``(h, graph_embed, attn, V, h_old)`` like any :class:`~src.models.nco.common.autoregressive.encoder.
AutoregressiveEncoder`; upstream's policy computed the init embedding and passed it as ``x``.

Attributes:
    MDAMGraphAttentionEncoder: The encoder.

Example:
    >>> enc = MDAMGraphAttentionEncoder(num_heads=4, embed_dim=32, num_layers=2,
    ...                                 init_embedding=get_init_embedding("tsp", 32))
    >>> h, graph, attn, values, h_old = enc(env.reset(instances))
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import ConfigurationError
from ..common.autoregressive.encoder import AutoregressiveEncoder
from ..subnets.encoders.common import MultiHeadAttentionLayerBase
from ..subnets.modules import ActivationConfig, Normalization, NormalizationConfig, SkipConnection
from .attention import MultiHeadAttentionMDAM


class MDAMGraphAttentionEncoder(AutoregressiveEncoder):
    """Attention layers, then an MDAM attention layer whose weights are kept for the embedding glimpse.

    Attributes:
        init_embedding: Optional problem init embedding (``td -> [B, N, E]``).
        init_embed: Optional ``Linear(node_dim -> E)`` applied to the input features.
        layers: ``num_layers - 1`` standard attention layers.
        attention_layer: Last attention layer (returns ``attn`` and ``V``).
        norm1, norm2: Norms around the feed-forward projection.
        projection: Residual feed-forward sublayer.
    """

    def __init__(
        self,
        num_heads: int = 8,
        embed_dim: int = 128,
        num_layers: int = 3,
        node_dim: int | None = None,
        normalization: str = "batch",
        feed_forward_hidden: int = 512,
        init_embedding: nn.Module | None = None,
    ) -> None:
        """Build the encoder (upstream defaults).

        Args:
            num_heads: Attention heads.
            embed_dim: Embedding dimension.
            num_layers: Total attention layers (the last is the MDAM layer).
            node_dim: Input feature dimension (adds a linear input projection when given).
            normalization: ``"batch"``, ``"layer"`` or ``"instance"``.
            feed_forward_hidden: Feed-forward hidden dimension (0: a single linear map).
            init_embedding: Problem init embedding used when :meth:`forward` gets no ``x``.

        Raises:
            ConfigurationError: If ``num_layers < 1``.
        """
        super().__init__(embed_dim=embed_dim)
        if num_layers < 1:
            raise ConfigurationError(f"MDAM encoder needs at least one layer, got {num_layers}")
        self.init_embedding = init_embedding
        self.init_embed = nn.Linear(node_dim, embed_dim) if node_dim is not None else None
        norm_config = NormalizationConfig(norm_type=normalization)
        self.layers = nn.Sequential(
            *(
                MultiHeadAttentionLayerBase(
                    n_heads=num_heads,
                    embed_dim=embed_dim,
                    feed_forward_hidden=feed_forward_hidden,
                    norm_config=norm_config,
                    activation_config=ActivationConfig(name="relu"),
                    connection_type="skip",
                )
                for _ in range(num_layers - 1)
            )
        )
        self.attention_layer = MultiHeadAttentionMDAM(embed_dim=embed_dim, n_heads=num_heads, last_one=True)
        self.norm1 = Normalization(embed_dim, normalization)
        self.projection = SkipConnection(
            nn.Sequential(
                nn.Linear(embed_dim, feed_forward_hidden), nn.ReLU(), nn.Linear(feed_forward_hidden, embed_dim)
            )
            if feed_forward_hidden > 0
            else nn.Linear(embed_dim, embed_dim)
        )
        self.norm2 = Normalization(embed_dim, normalization)

    def _finish(self, h_new: torch.Tensor, h_old: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Residual, norm, feed-forward, norm and the mean graph embedding.

        Args:
            h_new: Output of the last attention aggregation ``[B, N, E]``.
            h_old: Its input ``[B, N, E]``.

        Returns:
            ``(h [B, N, E], graph_embed [B, E])``.
        """
        h = self.norm2(self.projection(self.norm1(h_new + h_old)))
        return h, h.mean(dim=1)

    def forward(
        self, td: TensorDictBase, x: torch.Tensor | None = None, mask: torch.Tensor | None = None, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode.

        Args:
            td: Reset state ``[B]``.
            x: Input node features ``[B, N, d]`` (default: ``init_embedding(td)``).
            mask: Not supported (as upstream).
            kwargs: Ignored.

        Returns:
            ``(h [B, N, E], graph_embed [B, E], attn [H, B, N, N], V [H, B, N, E], h_old [B, N, E])``.

        Raises:
            ConfigurationError: With a mask, or without ``x`` and without an init embedding.
        """
        if mask is not None:
            raise ConfigurationError("The MDAM encoder does not support an attention mask")
        if x is None:
            if self.init_embedding is None:
                raise ConfigurationError("MDAMGraphAttentionEncoder needs x or an init_embedding")
            x = cast(torch.Tensor, self.init_embedding(td))
        h_embed = self.init_embed(x) if self.init_embed is not None else x
        h_old = self.layers(h_embed)
        h_new, attn, values = cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], self.attention_layer(h_old))
        h, graph_embed = self._finish(h_new, h_old)
        return h, graph_embed, attn, values, h_old

    def change(
        self, attn: torch.Tensor, V: torch.Tensor, h_old: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embedding glimpse: re-aggregate the last layer over the feasible nodes only.

        Args:
            attn: Attention weights of the last layer ``[H, B, N, N]``.
            V: Its values ``[H, B, N, E]``.
            h_old: Its input ``[B, N, E]``.
            mask: Feasible nodes ``[B, N]`` (True = feasible).

        Returns:
            ``(h [B, N, E], graph_embed [B, E])``.
        """
        num_heads, batch_size, graph_size, _ = V.size()
        keep = mask.float().view(1, batch_size, 1, graph_size).expand(num_heads, batch_size, graph_size, graph_size)
        attn_masked = keep * attn
        attn_masked = attn_masked / (attn_masked.sum(dim=-1, keepdim=True) + 1e-9)
        heads = torch.matmul(attn_masked, V)
        layer = self.attention_layer
        h_new = torch.mm(
            heads.permute(1, 2, 0, 3).contiguous().view(-1, layer.n_heads * layer.val_dim),
            layer.W_out.view(-1, layer.embed_dim),
        ).view(batch_size, graph_size, layer.embed_dim)
        return self._finish(h_new, h_old)


__all__ = ["MDAMGraphAttentionEncoder"]
