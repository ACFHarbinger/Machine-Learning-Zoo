"""Move selection shared by the improvement decoders (greedy, sampling, or scoring a given move).

Adapted from the selection code repeated in the WSmart-Route decoders ``logic/src/models/core/{dact,n2s,neuopt}``:
``argmax`` for ``"greedy"``, ``torch.multinomial(softmax(logits), generator=...)`` for every other strategy, and
the log-probability of the chosen index from ``log_softmax``. Added: a ``given`` index is scored instead of
chosen (move replay).

Attributes:
    select_index: Choose (or score) one index per row of ``logits``.
    SeededSamplerMixin: Pickling of a module that owns a sampling ``torch.Generator``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def select_index(
    logits: torch.Tensor,
    strategy: str = "greedy",
    generator: torch.Generator | None = None,
    given: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose an index per row of ``logits`` (``-inf`` = infeasible) and return its log-probability.

    Args:
        logits: Scores ``[B, M]``.
        strategy: ``"greedy"`` (argmax) or any other value (sampling, as upstream).
        generator: Sampling generator.
        given: Indices ``[B]`` to score instead of choosing.

    Returns:
        ``(index [B], log_p [B])``.
    """
    if given is not None:
        index = given.long().to(logits.device)
    elif strategy == "greedy":
        index = logits.argmax(dim=-1)
    else:
        probs = F.softmax(logits, dim=-1)
        index = torch.multinomial(probs.detach(), 1, generator=generator).squeeze(-1)
    log_p = F.log_softmax(logits, dim=-1).gather(1, index.unsqueeze(-1)).squeeze(-1)
    return index, log_p


class SeededSamplerMixin:
    """Pickling of a module holding a private ``torch.Generator`` under ``generator``.

    Adapted from the ``__getstate__`` / ``__setstate__`` of the WSmart-Route improvement decoders: the generator
    is stored as its state tensor and rebuilt on load (deep copies and pickles keep the sampling stream).
    """

    generator: torch.Generator

    def __getstate__(self) -> dict[str, object]:
        """Picklable state.

        Returns:
            The instance dict with the generator replaced by its state.
        """
        state = self.__dict__.copy()
        state["generator_state"] = self.generator.get_state()
        state["generator_device"] = str(self.generator.device)
        del state["generator"]
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore a pickled state.

        Args:
            state: State from :meth:`__getstate__`.
        """
        gen_state = state.pop("generator_state")
        gen_device = state.pop("generator_device")
        self.__dict__.update(state)
        self.generator = torch.Generator(device=str(gen_device))
        self.generator.set_state(gen_state)  # type: ignore[arg-type]


__all__ = ["SeededSamplerMixin", "select_index"]
