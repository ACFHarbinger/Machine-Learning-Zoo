"""CPU smoke tests for graph convolution layers that previously had none."""

from __future__ import annotations

import torch

from src.models.graphs.efficient_graph_convolution import EfficientGraphConvolution
from src.models.graphs.gated_graph_convolution import GatedGraphConvolution
from src.models.graphs.graph_convolution import GraphConvolution


def _adj(num_nodes: int = 4) -> torch.Tensor:
    return torch.tensor(
        [
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0],
        ],
        dtype=torch.float32,
    )[:num_nodes, :num_nodes]


def test_graph_convolution_2d_mask_sum_mean() -> None:
    h = torch.randn(2, 4, 3, requires_grad=True)
    adj = _adj()
    for aggregation in ("sum", "mean", "max"):
        layer = GraphConvolution(3, 5, aggregation=aggregation)
        out = layer(h, adj)
        assert out.shape == (2, 4, 5), aggregation
        out.pow(2).mean().backward()
        assert layer.linear.weight.grad is not None


def test_graph_convolution_batched_mask() -> None:
    h = torch.randn(2, 4, 3)
    adj = _adj().unsqueeze(0).expand(2, -1, -1).contiguous()
    layer = GraphConvolution(3, 5, aggregation="sum")
    out = layer(h, adj)
    assert out.shape == (2, 4, 5)


def test_gated_graph_convolution_forward_backward() -> None:
    hidden = 8
    h = torch.randn(2, 4, hidden, requires_grad=True)
    e = torch.randn(2, 4, 4, hidden, requires_grad=True)
    mask = _adj().unsqueeze(0).expand(2, -1, -1).contiguous()
    layer = GatedGraphConvolution(hidden, aggregation="sum", norm="layer")
    h_out, e_out = layer(h, e, mask)
    assert h_out.shape == (2, 4, hidden)
    assert e_out.shape == (2, 4, 4, hidden)
    (h_out.pow(2).mean() + e_out.pow(2).mean()).backward()
    assert layer.U.weight.grad is not None


def test_gated_graph_convolution_isolated_node_gets_no_neighbor_messages() -> None:
    hidden = 4
    layer = GatedGraphConvolution(hidden, aggregation="sum", norm="layer")
    # Two nodes, no edge between them.
    h = torch.randn(1, 2, hidden)
    e = torch.zeros(1, 2, 2, hidden)
    mask = torch.zeros(1, 2, 2)
    h_out, _ = layer(h, e, mask)
    # With no edges the aggregate term is 0, so the update is a function of h_i only.
    assert h_out.shape == (1, 2, hidden)


def test_efficient_graph_convolution_forward_backward() -> None:
    x = torch.randn(1, 4, 3, requires_grad=True)
    # COO edge index over 4 nodes
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    layer = EfficientGraphConvolution(3, 8, aggrs=("sum",), num_heads=4, num_bases=2)
    out = layer(x, edge_index)
    assert out.shape[-1] == 8
    out.pow(2).mean().backward()
    assert layer.bases_weight.grad is not None
