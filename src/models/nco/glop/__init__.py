"""GLOP: global partition (NAR-GNN heatmap) + local construction per route, for TSP and CVRP.

Adapted from WSmart-Route ``logic/src/models/core/glop`` and ``subnets/modules/{glop_factory, tsp_adapter,
vrp_adapter, subproblem_mapping}.py``.

Attributes:
    GLOPPolicy: The policy (registered as ``"nco_glop"``).
    TSPAdapter, VRPAdapter, get_adapter, ADAPTER_REGISTRY: Route adapters.
    greedy_tsp_solver: Default local solver.

Example:
    >>> from src.models.nco.glop import GLOPPolicy
    >>> policy = GLOPPolicy(env_name="cvrp", n_samples=4, embed_dim=16, num_layers_graph_encoder=2)
"""

from __future__ import annotations

from .adapters import ADAPTER_REGISTRY, TSPAdapter, VRPAdapter, get_adapter, route_segments
from .policy import SUPPORTED_ENVS, GLOPPolicy, greedy_tsp_solver

__all__ = [
    "ADAPTER_REGISTRY",
    "SUPPORTED_ENVS",
    "GLOPPolicy",
    "TSPAdapter",
    "VRPAdapter",
    "get_adapter",
    "greedy_tsp_solver",
    "route_segments",
]
