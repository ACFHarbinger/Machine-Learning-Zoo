"""Hierarchical RL: a PPO-trained manager decides dispatch and required nodes, a routing policy serves them.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/hrl.py`` (``HRLModule``, a Lightning module). One
:meth:`HRLTrainer.train_step`:

1. Resets the batch and builds the manager inputs: ``static = locs``, ``dynamic`` = the per-node history under
   ``history_key`` if present, else the per-node quantity (``node_value_key``) repeated ``history_length`` times,
   ``global = [mean, max]`` of the quantity.
2. Samples the manager's actions (stored in its memory). The instances whose gate says "dispatch" get
   ``required = required_action`` (depot cleared) and are routed by the worker; the others get reward 0.
3. Computes discounted returns from the stored rewards, normalised advantages ``returns - values``, and runs
   ``ppo_epochs`` clipped-PPO updates of the manager (joint log-probability of gate and required actions; value loss
   ``0.5 * MSE``; entropy bonus ``entropy_coef``; optional auxiliary BCE on the required logits with
   ``pos_weight=50``; gradient norm clipped to 1), with a per-instance credit weight
   ``1 + 0.5 * #(nodes whose latest history value > credit_threshold)`` normalised to mean 1 (upstream "HICRA").
   The threshold is in the units of the history: with the fallback history and the default OP ``"uniform"`` prizes
   (in ``[0, 1)``) about 10 % of the customers exceed 0.9, so the credit varies between instances; rescale the
   threshold for quantities on another scale (e.g. CVRP demands, divided by the capacity, stay far below 0.9), or
   the credit weight is constant 1 and has no effect.
4. Clears the manager memory. Only the manager is trained (as upstream); the worker is frozen.

Differences from upstream:

* Plain torch, registered as the NCO algorithm ``"hrl"`` (upstream: ``pl.LightningModule`` with manual
  optimisation); :meth:`HRLTrainer.train_step` returns the logged metrics.
* Generic keys: the per-node quantity is ``node_value_key`` (upstream ``waste``; default ``"prize"`` for the OP
  worker env), the history is ``history_key`` (upstream ``waste_history`` / ``fill_history``), the worker key is
  ``required`` (upstream ``mandatory``), and the credit threshold is an argument (upstream hard-coded 0.9).
* After writing ``required``, the worker state is reset again so its first action mask already honours the required
  nodes (upstream wrote the key after ``reset``, so the step-0 mask ignored it and the worker could end the route at
  once). Use :class:`~src.envs.routing.op_required.RequiredOPEnv` (``"op_required"``) or another env that reads
  ``required``.
* The worker runs under ``torch.no_grad`` (it is not trained); the manager's sampling takes the trainer's seeded
  generator.

Attributes:
    HRLTrainer: The trainer (registered as ``"hrl"``).

Example:
    >>> env = get_env("op_required", num_loc=10, seed=0)
    >>> trainer = HRLTrainer(RequiredManager(embed_dim=16, n_heads=2), worker_policy, env)
    >>> metrics = trainer.train_step(env.generator(batch_size=[8]))
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn.functional as F
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import TrainingError
from ..registry import register_nco_algorithm


@register_nco_algorithm("hrl")
class HRLTrainer:
    """PPO training of a :class:`~src.models.nco.hrl_manager.RequiredManager` over a frozen worker.

    Attributes:
        manager: The manager.
        worker: Routing policy (``worker(td, env)`` returns ``reward``).
        env: Worker environment.
        lr, gamma, clip_eps, ppo_epochs, lambda_mask_aux, entropy_coef, max_grad_norm: PPO settings.
        node_value_key: Per-node quantity key.
        history_key: Per-node history key.
        history_length: Length of the fallback history.
        credit_threshold: Latest-history level counted by the credit weight.
        credit_bonus: Credit added per counted node.
        aux_pos_weight: ``pos_weight`` of the auxiliary BCE.
        device: Device.
        optimizer: Adam over the manager.
        generator: RNG of the manager's sampling.
    """

    def __init__(
        self,
        manager: nn.Module,
        worker: nn.Module,
        env: Any,
        lr: float = 1e-4,
        gamma: float = 0.99,
        clip_eps: float = 0.2,
        ppo_epochs: int = 4,
        lambda_mask_aux: float = 0.0,
        entropy_coef: float = 0.1,
        max_grad_norm: float = 1.0,
        node_value_key: str = "prize",
        history_key: str = "history",
        history_length: int = 10,
        credit_threshold: float = 0.9,
        credit_bonus: float = 0.5,
        aux_pos_weight: float = 50.0,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        """Build the trainer.

        Args:
            manager: The manager.
            worker: Routing policy.
            env: Worker environment (must honour ``required``).
            lr: Manager learning rate.
            gamma: Discount factor.
            clip_eps: PPO clip range.
            ppo_epochs: PPO epochs per step.
            lambda_mask_aux: Weight of the auxiliary required-node BCE (0 disables it).
            entropy_coef: Entropy bonus.
            max_grad_norm: Gradient clipping norm.
            node_value_key: Per-node quantity key (``prize`` for OP, ``demand`` for CVRP).
            history_key: Per-node history key ``[B, N+1, H]`` (used when present).
            history_length: Length of the fallback history.
            credit_threshold: Latest-history level counted by the credit weight.
            credit_bonus: Credit per counted node.
            aux_pos_weight: ``pos_weight`` of the auxiliary BCE.
            seed: Seed of the manager's sampling.
            device: Device.
        """
        self.device = torch.device(device)
        self.manager = manager.to(self.device)
        self.worker = worker.to(self.device)
        self.env = env
        self.lr = lr
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.ppo_epochs = ppo_epochs
        self.lambda_mask_aux = lambda_mask_aux
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.node_value_key = node_value_key
        self.history_key = history_key
        self.history_length = history_length
        self.credit_threshold = credit_threshold
        self.credit_bonus = credit_bonus
        self.aux_pos_weight = aux_pos_weight
        self.optimizer = torch.optim.Adam(self.manager.parameters(), lr=lr)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)

    def manager_inputs(self, td: TensorDictBase) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Static, dynamic and global manager inputs of a reset state.

        Args:
            td: Reset state ``[B]``.

        Returns:
            ``(static [B, N+1, 2], dynamic [B, N+1, H], global [B, 2])``.
        """
        static = cast(torch.Tensor, td["locs"])
        value = cast(torch.Tensor, td[self.node_value_key]).float()
        if self.history_key in td:
            dynamic = cast(torch.Tensor, td[self.history_key]).float()
        else:
            dynamic = value.unsqueeze(-1).expand(-1, -1, self.history_length)
        global_features = torch.stack([value.mean(dim=1), value.max(dim=1)[0]], dim=-1)
        return static, dynamic, global_features

    def collect(self, batch: TensorDictBase) -> dict[str, torch.Tensor]:
        """Manager decision and worker routing for one batch (stores the transition in the manager memory).

        Args:
            batch: Instances ``[B]``.

        Returns:
            ``reward [B]``, ``gate_action [B]``, ``required_action [B, N+1]``.
        """
        td = self.env.reset(batch.to(self.device))
        static, dynamic, global_features = self.manager_inputs(td)
        manager = cast(Any, self.manager)
        required_action, gate_action, _ = manager.select_action(
            static, dynamic, global_features, deterministic=False, generator=self.generator
        )
        dispatch = (gate_action == 1).nonzero().squeeze(-1)
        total_reward = torch.zeros(td.batch_size, device=self.device)
        if dispatch.numel() > 0:
            td_worker = cast(TensorDictBase, td[dispatch])
            required = required_action[dispatch].bool().clone()
            required[:, 0] = False
            td_worker["required"] = required
            td_worker = self.env.reset(td_worker)
            with torch.no_grad():
                out = self.worker(td_worker, self.env)
            total_reward[dispatch] = cast(torch.Tensor, out["reward"]).float()
        manager.rewards.append(total_reward.detach().cpu())
        return {"reward": total_reward, "gate_action": gate_action, "required_action": required_action}

    def ppo_update(self) -> dict[str, float]:
        """PPO epochs over the manager memory, then clear it.

        Returns:
            Loss metrics (from the last epoch, plus the mean loss).

        Raises:
            TrainingError: For an empty memory or a non-finite loss.
        """
        manager = cast(Any, self.manager)
        if not manager.rewards:
            raise TrainingError("HRLTrainer.ppo_update: the manager memory is empty")
        dev = self.device
        rewards = torch.stack(manager.rewards).to(dev)  # [T, B]
        returns_t = torch.zeros_like(rewards)
        running = torch.zeros(rewards.size(1), device=dev)
        for t in reversed(range(rewards.size(0))):
            running = rewards[t] + self.gamma * running
            returns_t[t] = running
        returns = returns_t.flatten()

        old_static = torch.cat(manager.states_static).to(dev)
        old_dynamic = torch.cat(manager.states_dynamic).to(dev)
        old_global = torch.cat(manager.states_global).to(dev)
        old_required = torch.cat(manager.actions_required).to(dev)
        old_gate = torch.cat(manager.actions_gate).to(dev)
        old_log_probs = (torch.cat(manager.log_probs_required) + torch.cat(manager.log_probs_gate)).to(dev)
        old_values = torch.cat(manager.values).squeeze(-1).to(dev)
        old_target = torch.cat(manager.target_required).to(dev) if manager.target_required else None

        advantages = returns - old_values
        if advantages.numel() > 1 and advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        else:
            advantages = advantages - advantages.mean()

        critical = (old_dynamic[:, :, -1] > self.credit_threshold).float().sum(dim=1)
        credit_weight = 1.0 + critical * self.credit_bonus
        credit_weight = credit_weight / (credit_weight.mean() + 1e-8)

        total_loss = 0.0
        stats: dict[str, torch.Tensor] = {}
        for _ in range(int(self.ppo_epochs)):
            required_logits, gate_logits, values = self.manager(old_static, old_dynamic, old_global)
            values = values.squeeze(-1)
            required_dist = torch.distributions.Categorical(logits=required_logits)
            gate_dist = torch.distributions.Categorical(logits=gate_logits)
            new_log_probs = required_dist.log_prob(old_required).sum(dim=1) + gate_dist.log_prob(old_gate)
            ratio = torch.exp(new_log_probs - old_log_probs)

            surr1 = ratio * advantages * credit_weight
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages * credit_weight
            actor_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, returns)
            entropy = required_dist.entropy().mean() + gate_dist.entropy().mean()
            loss = actor_loss + 0.5 * value_loss - self.entropy_coef * entropy
            if self.lambda_mask_aux > 0 and old_target is not None:
                logits_diff = required_logits[:, :, 1] - required_logits[:, :, 0]
                pos_weight = torch.tensor([self.aux_pos_weight], device=dev)
                aux = F.binary_cross_entropy_with_logits(logits_diff, old_target, pos_weight=pos_weight)
                loss = loss + self.lambda_mask_aux * aux
                stats["aux_loss"] = aux.detach()
            if not bool(torch.isfinite(loss)):
                raise TrainingError(f"non-finite HRL manager loss {loss.item()}")

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.manager.parameters(), self.max_grad_norm)
            self.optimizer.step()
            total_loss += float(loss.detach())
            stats.update(
                actor_loss=actor_loss.detach(),
                value_loss=value_loss.detach(),
                entropy=entropy.detach(),
                clip_fraction=((ratio.detach() - 1.0).abs() > self.clip_eps).float().mean(),
            )

        manager.clear_memory()
        result = {f"manager_{key}": float(value) for key, value in stats.items()}
        result["manager_loss"] = total_loss / max(int(self.ppo_epochs), 1)
        result["manager_advantage"] = float(advantages.mean())
        result["manager_credit_weight"] = float(credit_weight.mean())
        return result

    def train_step(self, batch: TensorDictBase) -> dict[str, float]:
        """Collect one batch and run the PPO update.

        Args:
            batch: Instances ``[B]``.

        Returns:
            ``reward``, ``manager_gate_rate``, ``manager_required_rate`` and the PPO metrics.
        """
        self.manager.train()
        out = self.collect(batch)
        metrics = {
            "reward": float(out["reward"].mean()),
            "manager_gate_rate": float(out["gate_action"].float().mean()),
            "manager_required_rate": float(out["required_action"].float().mean()),
        }
        metrics.update(self.ppo_update())
        return metrics


__all__ = ["HRLTrainer"]
