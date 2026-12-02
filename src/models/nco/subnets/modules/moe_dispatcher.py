"""Sparse dispatcher of a mixture-of-experts layer.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/moe_dispatcher.py``. Routes the rows of a batch to
the experts whose gate is non-zero and recombines the expert outputs weighted by their gates (sparsely-gated
mixture of experts, "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer", 2017,
arXiv:1701.06538).

Attributes:
    SparseDispatcher: Dispatch rows to experts and combine their outputs.

Example:
    >>> gates = torch.tensor([[0.8, 0.2, 0.0], [0.0, 0.5, 0.5]])
    >>> dispatcher = SparseDispatcher(num_experts=3, gates=gates)
    >>> parts = dispatcher.dispatch(torch.randn(2, 4))
    >>> [p.shape[0] for p in parts]
    [1, 2, 1]
"""

from __future__ import annotations

import torch


class SparseDispatcher:
    """Builds one micro-batch per expert from the non-zero gates and combines the expert outputs.

    Attributes:
        num_experts: Number of experts.
        gates: Gates ``[B, num_experts]`` (zero = expert not used for that row).
        expert_index: Expert of every active ``(row, expert)`` pair, sorted by expert ``[nnz, 1]``.
        batch_index: Row of every active pair, in the same order ``[nnz]``.
        part_sizes: Rows sent to each expert.
        nonzero_gates: Gate value of every active pair ``[nnz, 1]``.
    """

    def __init__(self, num_experts: int, gates: torch.Tensor) -> None:
        """Index the active ``(row, expert)`` pairs.

        Args:
            num_experts: Number of experts.
            gates: Sparse gates ``[B, num_experts]``.
        """
        self.gates = gates
        self.num_experts = num_experts
        nonzero = torch.nonzero(gates)
        sorted_experts, index_sorted_experts = nonzero.sort(0)
        _, self.expert_index = sorted_experts.split(1, dim=1)
        self.batch_index = nonzero[index_sorted_experts[:, 1], 0]
        self.part_sizes: list[int] = (gates > 0).sum(0).tolist()
        gates_exp = gates[self.batch_index.flatten()]
        self.nonzero_gates = torch.gather(gates_exp, 1, self.expert_index)

    def dispatch(self, inp: torch.Tensor) -> list[torch.Tensor]:
        """Split ``inp`` into the expert micro-batches.

        Args:
            inp: ``[B, D]``.

        Returns:
            ``num_experts`` tensors; expert ``i`` gets the rows ``b`` with ``gates[b, i] > 0``.
        """
        inp_exp = inp[self.batch_index]
        return list(torch.split(inp_exp, self.part_sizes, dim=0))

    def combine(self, expert_out: list[torch.Tensor], multiply_by_gates: bool = True) -> torch.Tensor:
        """Sum the expert outputs of every row, weighted by the gates.

        Args:
            expert_out: Expert outputs, in the order of :meth:`dispatch`.
            multiply_by_gates: Weight each output by its gate.

        Returns:
            ``[B, D_out]`` (float32, as upstream).
        """
        stitched = torch.cat(expert_out, 0)
        if multiply_by_gates:
            stitched = stitched.mul(self.nonzero_gates)
        zeros = torch.zeros(self.gates.size(0), expert_out[-1].size(-1), device=stitched.device)
        return zeros.index_add(0, self.batch_index, stitched.float())


__all__ = ["SparseDispatcher"]
