"""Transductive (test-time adaptation) search: base class.

Adapted from WSmart-Route ``logic/src/models/common/transductive/base.py``. A transductive model fine-tunes a
pre-trained policy on the instances it is asked to solve: for ``n_search_steps`` steps it samples one solution per
instance, keeps the best solution found so far, and takes a REINFORCE step with the batch-mean reward as the
baseline. The policy's weights are restored afterwards, so the search never changes the trained model.

Interface changes (the search itself is unchanged):

* ``td`` is the reset state ``env.reset(instances)``, as for every policy of :mod:`src.models.nco` (the policy
  contract of :mod:`src.models.nco.common.policy_contract`), and the log-likelihood is read from
  ``out["log_likelihood"]`` (upstream ``out["log_p"]``, still accepted as a fallback).
* The weights are restored in a ``finally`` block, so a failed search also leaves the policy unchanged.
* The search history also records the loss of each step.

Attributes:
    TransductiveModel: Base class of Active Search and EAS.

Example:
    >>> search = ActiveSearch(policy, n_search_steps=20, optimizer_kwargs={"lr": 1e-4})
    >>> out = search(env.reset(instances), env)
    >>> out["reward"], out["actions"], out["search_history"]
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Iterable
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import TrainingError


def _pad_actions(actions: torch.Tensor, length: int) -> torch.Tensor:
    """Right-pad an action matrix with the depot (0) to ``length`` columns.

    Args:
        actions: ``[B, L]`` actions.
        length: Target number of columns (``>= L``).

    Returns:
        ``[B, length]`` actions.
    """
    if actions.size(1) >= length:
        return actions
    padding = torch.zeros(actions.size(0), length - actions.size(1), dtype=actions.dtype, device=actions.device)
    return torch.cat([actions, padding], dim=1)


class TransductiveModel(nn.Module, ABC):
    """Base class for transductive search methods.

    Transductive models optimise weights at inference time for the instances being solved. This lets the search
    escape the local optimum of the pre-trained policy by adapting to the instance at hand.

    Attributes:
        model: The wrapped constructive policy.
        optimizer_kwargs: Arguments of the search optimizer (Adam).
        n_search_steps: Optimisation steps per call.
        kwargs: Extra keyword arguments forwarded to the policy on every call.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer_kwargs: dict[str, Any] | None = None,
        n_search_steps: int = 10,
        **kwargs: Any,
    ) -> None:
        """Wrap a policy.

        Args:
            model: The pre-trained policy to adapt.
            optimizer_kwargs: Adam arguments (default ``{"lr": 1e-4}``).
            n_search_steps: Test-time optimisation steps.
            kwargs: Extra keyword arguments forwarded to the policy (e.g. ``temperature``).
        """
        super().__init__()
        self.model = model
        self.optimizer_kwargs = optimizer_kwargs or {"lr": 1e-4}
        self.n_search_steps = n_search_steps
        self.kwargs = kwargs

    def _setup_optimizer(self, params: Iterable[nn.Parameter]) -> torch.optim.Optimizer:
        """Build the search optimizer.

        Args:
            params: Parameters to optimise.

        Returns:
            An Adam optimizer.
        """
        return torch.optim.Adam(params, **self.optimizer_kwargs)

    def _get_search_params(self) -> Iterable[nn.Parameter]:
        """Parameters optimised during the search (every parameter of the policy by default).

        Returns:
            Parameters.
        """
        return self.model.parameters()

    def search_parameter_names(self) -> list[str]:
        """Names of the parameters the search optimises.

        Returns:
            Parameter names, in the order of :meth:`named_parameters` of the policy.
        """
        ids = {id(p) for p in self._get_search_params()}
        return [name for name, p in self.model.named_parameters() if id(p) in ids]

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str = "greedy",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run the search on a batch of instances.

        The original weights are saved, ``n_search_steps`` sampling + REINFORCE steps are taken, and the weights
        are restored before returning the best solution found for each instance.

        Args:
            td: Reset state ``[B]`` (``env.reset(instances)``).
            env: Routing environment.
            strategy: Kept for interface compatibility; the search always samples (as upstream).
            kwargs: Extra keyword arguments forwarded to the policy (on top of :attr:`kwargs`).

        Returns:
            ``reward [B]`` (best reward found), ``actions [B, L]`` (its actions, padded with the depot) and
            ``search_history`` (one dict per step: ``mean_reward``, ``best_reward``, ``loss``).

        Raises:
            TrainingError: If the policy output has no reward or log-likelihood, or a loss is not finite.
        """
        del strategy  # the search samples; see the docstring
        call_kwargs = {**self.kwargs, **kwargs}
        original_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        try:
            optimizer = self._setup_optimizer(self._get_search_params())
            best_reward: torch.Tensor | None = None
            best_actions: torch.Tensor | None = None
            search_history: list[dict[str, float]] = []
            for _ in range(self.n_search_steps):
                optimizer.zero_grad()
                out = self.model(td, env, strategy="sampling", **call_kwargs)
                reward = out.get("reward")
                if reward is None and "cost" in out:
                    reward = -out["cost"]
                log_p = out.get("log_likelihood", out.get("log_p"))
                actions = out.get("actions")
                if reward is None or log_p is None:
                    raise TrainingError("Transductive search: the policy output has no reward or log-likelihood")
                reward = cast(torch.Tensor, reward)
                log_p = cast(torch.Tensor, log_p)

                if best_reward is None:
                    best_reward = reward.detach().clone()
                    best_actions = actions.detach().clone() if actions is not None else None
                else:
                    better = reward > best_reward
                    best_reward = torch.where(better, reward.detach(), best_reward)
                    if best_actions is not None and actions is not None:
                        length = max(actions.size(1), best_actions.size(1))
                        actions = _pad_actions(actions, length)
                        best_actions = _pad_actions(best_actions, length)
                        best_actions = torch.where(better.view(-1, 1), actions.detach(), best_actions)

                # REINFORCE with the batch mean as the baseline.
                advantage = reward - reward.mean()
                loss = -(advantage.detach() * log_p).mean()
                if not bool(torch.isfinite(loss)):
                    raise TrainingError(f"Transductive search: non-finite loss {loss.item()}")
                loss.backward()
                optimizer.step()
                search_history.append(
                    {
                        "mean_reward": float(reward.mean()),
                        "best_reward": float(best_reward.mean()),
                        "loss": float(loss.detach()),
                    }
                )
        finally:
            self.model.load_state_dict(original_state)
        return {"reward": best_reward, "actions": best_actions, "search_history": search_history}


__all__ = ["TransductiveModel"]
