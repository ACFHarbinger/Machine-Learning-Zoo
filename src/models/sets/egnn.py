"""
E(n)-Equivariant Graph Neural Network (EGNN) on dense adjacency.

Each equivariant graph convolutional layer (EGCL) updates node features ``h`` and coordinates ``x``
using only squared distances, so the layer is equivariant to rotations, reflections, translations
and node permutations::

    m_ij = phi_e(h_i, h_j, ||x_i - x_j||^2, a_ij)
    x_i' = x_i + C sum_{j != i} (x_i - x_j) phi_x(m_ij)
    m_i  = sum_{j != i} m_ij
    h_i' = h_i + phi_h(h_i, m_i)

Here the graph is given as a dense ``(B, N, N)`` adjacency whose entries weight the messages (zero
means no edge; the diagonal is ignored). ``C`` is ``1 / deg(i)`` for ``coords_agg="mean"`` (the
reference default) or ``1`` for ``"sum"``. Options follow the reference code: edge attention
``e_ij = sigmoid(phi_inf(m_ij))``, ``tanh`` on the coordinate weights and difference normalisation
(the norm is detached, as in the reference). As in the reference's masked QM9 model, the edge weight
multiplies both the message and the coordinate update; with a binary adjacency this is a plain edge
mask, with real-valued weights the weight enters the coordinate update twice.

Reference:
    E(n) Equivariant Graph Neural Networks, 2021, arXiv:2102.09844 (ICML 2021).
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from ...exceptions import ConfigurationError
from ...utils.registry import register_model
from ..base import BaseModel

__all__ = ["EGCL", "EGNN"]


class EGCL(nn.Module):
    """One E(n)-equivariant graph convolutional layer on a dense adjacency.

    Attributes:
        residual: Add ``h`` to the node-MLP output.
        attention: Gate messages with ``sigmoid(phi_inf(m_ij))``.
        normalize: Divide ``x_i - x_j`` by its norm before weighting.
        coords_agg: ``"mean"`` or ``"sum"`` aggregation of coordinate updates.
        tanh: Squash the coordinate weights with ``coords_range * tanh``.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        edge_dim: int = 0,
        act: type[nn.Module] = nn.SiLU,
        residual: bool = True,
        attention: bool = False,
        normalize: bool = False,
        coords_agg: str = "mean",
        tanh: bool = False,
        coords_range: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        """Initialise the layer.

        Args:
            in_dim: Input node feature size.
            out_dim: Output node feature size.
            hidden_dim: Message width.
            edge_dim: Size of optional edge attributes ``a_ij``.
            act: Activation class.
            residual: Residual node update (requires ``in_dim == out_dim``).
            attention: Use edge attention gates.
            normalize: Normalise coordinate differences.
            coords_agg: ``"mean"`` or ``"sum"``.
            tanh: Bound coordinate weights with ``tanh``.
            coords_range: Scale of the bounded coordinate weights.
            eps: Numerical epsilon for normalisation.

        Raises:
            ConfigurationError: On an unknown ``coords_agg``.
        """
        super().__init__()
        if coords_agg not in ("mean", "sum"):
            raise ConfigurationError(f"Unknown coords_agg '{coords_agg}'; use 'mean' or 'sum'.")
        self.residual = residual and in_dim == out_dim
        self.attention = attention
        self.normalize = normalize
        self.coords_agg = coords_agg
        self.tanh = tanh
        self.coords_range = coords_range
        self.eps = eps
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * in_dim + 1 + edge_dim, hidden_dim), act(), nn.Linear(hidden_dim, hidden_dim), act()
        )
        self.node_mlp = nn.Sequential(nn.Linear(in_dim + hidden_dim, hidden_dim), act(), nn.Linear(hidden_dim, out_dim))
        last = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.xavier_uniform_(last.weight, gain=0.001)
        self.coord_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), act(), last)
        self.att_mlp = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid()) if attention else None

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        adj: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the layer.

        Args:
            h: Node features ``(B, N, in_dim)``.
            x: Coordinates ``(B, N, n)``.
            adj: Dense edge weights ``(B, N, N)``; the diagonal is ignored.
            edge_attr: Optional edge attributes ``(B, N, N, edge_dim)``.

        Returns:
            ``(h', x')`` with shapes ``(B, N, out_dim)`` and ``(B, N, n)``.
        """
        n = h.size(1)
        eye = torch.eye(n, device=adj.device, dtype=torch.bool)
        w = adj.to(h.dtype).masked_fill(eye, 0.0).unsqueeze(-1)  # (B, N, N, 1)
        diff = x.unsqueeze(2) - x.unsqueeze(1)  # x_i - x_j, (B, N, N, n)
        radial = (diff**2).sum(-1, keepdim=True)
        h_i = h.unsqueeze(2).expand(-1, -1, n, -1)
        h_j = h.unsqueeze(1).expand(-1, n, -1, -1)
        parts = [h_i, h_j, radial]
        if edge_attr is not None:
            parts.append(edge_attr)
        m = self.edge_mlp(torch.cat(parts, dim=-1))
        if self.att_mlp is not None:
            m = m * self.att_mlp(m)
        m = m * w

        if self.normalize:
            diff = diff / (radial.sqrt().detach() + self.eps)
        phi_x = self.coord_mlp(m)
        if self.tanh:
            phi_x = torch.tanh(phi_x) * self.coords_range
        trans = (diff * phi_x * w).sum(dim=2)
        if self.coords_agg == "mean":
            deg = (w != 0).to(h.dtype).sum(dim=2).clamp_min(1.0)
            trans = trans / deg
        x_out = x + trans

        agg = m.sum(dim=2)
        out = self.node_mlp(torch.cat([h, agg], dim=-1))
        h_out = h + out if self.residual else out
        return h_out, x_out


@register_model("egnn")
class EGNN(BaseModel):
    """EGNN: input embedding, a stack of ``EGCL`` layers and an output embedding.

    Attributes:
        output_type: ``"prediction"`` applies the output embedding, ``"embedding"`` returns hidden ``h``.
    """

    def __init__(
        self,
        in_node_dim: int,
        hidden_dim: int = 64,
        out_node_dim: int = 1,
        n_layers: int = 4,
        edge_dim: int = 0,
        act: type[nn.Module] = nn.SiLU,
        residual: bool = True,
        attention: bool = False,
        normalize: bool = False,
        coords_agg: str = "mean",
        tanh: bool = False,
        output_type: str = "prediction",
    ) -> None:
        """Initialise the network.

        Args:
            in_node_dim: Input node feature size.
            hidden_dim: Hidden feature and message width.
            out_node_dim: Output node feature size.
            n_layers: Number of EGCL layers.
            edge_dim: Size of optional edge attributes.
            act: Activation class.
            residual: Residual node updates.
            attention: Edge attention gates.
            normalize: Normalise coordinate differences.
            coords_agg: ``"mean"`` or ``"sum"`` coordinate aggregation.
            tanh: Bound coordinate weights with ``tanh``.
            output_type: ``"prediction"`` or ``"embedding"``.
        """
        super().__init__()
        self.output_type = output_type
        self.embedding_in = nn.Linear(in_node_dim, hidden_dim)
        self.embedding_out = nn.Linear(hidden_dim, out_node_dim)
        self.layers = nn.ModuleList(
            EGCL(hidden_dim, hidden_dim, hidden_dim, edge_dim, act, residual, attention, normalize, coords_agg, tanh)
            for _ in range(n_layers)
        )

    def forward(  # type: ignore[override]
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        adj: torch.Tensor,
        mask: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
        return_embedding: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            h: Node features ``(B, N, in_node_dim)`` (E(n)-invariant).
            x: Coordinates ``(B, N, n)``.
            adj: Dense edge weights ``(B, N, N)``.
            mask: Optional boolean node mask ``(B, N)``; padded nodes get no edges, keep their input
                coordinates and get zero ``h_out``, so a sum over nodes is a valid masked readout.
            edge_attr: Optional edge attributes ``(B, N, N, edge_dim)``.
            return_embedding: Return hidden features instead of the output embedding. Defaults to
                ``output_type == "embedding"``.

        Returns:
            ``(h_out, x_out)``: invariant node outputs and equivariant coordinates.
        """
        if mask is not None:
            m = mask.to(adj.dtype)
            adj = adj * m.unsqueeze(1) * m.unsqueeze(2)
        z = self.embedding_in(h)
        for layer in self.layers:
            z, x = layer(z, x, adj, edge_attr)
        should_embed = return_embedding if return_embedding is not None else self.output_type == "embedding"
        out = z if should_embed else self.embedding_out(z)
        if mask is not None:
            out = out * mask.to(out.dtype).unsqueeze(-1)
        return cast(torch.Tensor, out), x
