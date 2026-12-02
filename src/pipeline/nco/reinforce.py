"""REINFORCE with a baseline for the NCO policies, in plain torch (no Lightning needed).

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/reinforce.py`` (loss, advantage normalisation,
entropy bonus, gradient clipping) and the training-step / epoch logic of
``logic/src/pipeline/learning/common/base`` (``StepMixin.shared_step``, ``RL4COLitModule.on_train_epoch_*``).
Algorithm: "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning" (1992,
doi:10.1007/BF00992696).

Loss per batch (rewards: higher is better)::

    A = R - b                       # b from the baseline; detached for the policy term
    loss = -mean(A * log p(actions)) - entropy_weight * mean(entropy) + critic_loss_weight * MSE(b, R)

The critic term only exists when the baseline has learnable parameters (``critic`` / ``shared``); it is the
value loss of WSmart-Route ``logic/src/pipeline/learning/core/a2c.py``. Upstream REINFORCE never trained the
critic (its optimizer covered the policy only), so this is an interface-level addition: without it a critic
baseline stays at its random initialisation.

With a baseline that requires multistart decoding (``pomo``), or with ``num_starts > 1``, training decodes
``S`` sampled trajectories per instance, each forced to start at a different node, and the rewards and
log-likelihoods are reshaped to ``[B, S]`` before the baseline is evaluated (the shared POMO baseline is the mean
over the starts of each instance). Baselines that see instances only (rollout, critic) return ``[B]``, broadcast
over the starts.

Attributes:
    REINFORCE: The algorithm (registered as ``"reinforce"``).
    align_baseline: Broadcast a baseline value to the reward shape.

Example:
    >>> algo = REINFORCE(env, policy, baseline="exponential", optimizer_kwargs={"lr": 1e-4})
    >>> metrics = algo.train_step(env.generator(batch_size=[64]))
    >>> history = algo.fit(epochs=2, train_size=1024, batch_size=64)
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn

from ...exceptions import ConfigurationError, TrainingError
from .baselines import Baseline, WarmupBaseline, get_baseline
from .data import TensorDictDataset, iterate_batches
from .epoch import prepare_epoch, regenerate_dataset
from .evaluate import evaluate_policy
from .optim import build_lr_scheduler, build_optimizer
from .registry import register_nco_algorithm
from .reward_scaler import BatchRewardScaler, RewardScaler


def align_baseline(baseline_val: torch.Tensor | float, reward: torch.Tensor) -> torch.Tensor:
    """Broadcast a baseline value to the reward's shape.

    Args:
        baseline_val: Scalar, ``[B]``, ``[B, 1]`` or reward-shaped values.
        reward: Rewards ``[B]`` or ``[B, S]``.

    Returns:
        Baseline of ``reward``'s shape (gradients are kept).

    Raises:
        ConfigurationError: If the shapes cannot be matched.
    """
    bl = torch.as_tensor(baseline_val, dtype=reward.dtype, device=reward.device)
    if bl.shape == reward.shape:
        return bl
    if bl.numel() == 1:
        return bl.reshape(()).expand_as(reward)
    if bl.numel() == reward.numel():
        return bl.reshape(reward.shape)
    if reward.dim() == 2 and bl.numel() == reward.size(0):
        return bl.reshape(-1, 1).expand_as(reward)
    raise ConfigurationError(f"Baseline shape {tuple(bl.shape)} does not match reward {tuple(reward.shape)}")


@register_nco_algorithm("reinforce")
class REINFORCE:
    """REINFORCE with a configurable baseline.

    Attributes:
        env: Routing environment (training distribution = its generator).
        policy: Policy following :mod:`~src.models.nco.common.policy_contract`.
        baseline: Baseline object.
        optimizer: Optimizer over the policy and the baseline's learnable parameters.
        lr_scheduler: Optional scheduler (stepped once per epoch).
        entropy_weight: Weight of the entropy bonus.
        max_grad_norm: Gradient clipping norm, applied to the policy and to the baseline parameters separately
            (0 disables clipping).
        normalize_advantage: Divide the advantage by its batch standard deviation.
        critic_loss_weight: Weight of the critic value loss (learnable baselines only).
        num_starts: Training starts per instance (None: 1, or ``env.get_num_starts`` when the baseline needs
            multistart).
        advantage_scaler: Optional :class:`RewardScaler` / :class:`BatchRewardScaler` applied to the advantage.
        train_strategy: Training decoding strategy (``"sampling"``).
        val_strategy: Validation decoding strategy (``"greedy"``).
        device: Device of the episodes.
        data_generator: Generator of the mini-batch shuffling.
        epoch: Number of completed epochs.
    """

    def __init__(
        self,
        env: Any,
        policy: nn.Module,
        baseline: str | Baseline = "rollout",
        baseline_kwargs: dict[str, Any] | None = None,
        optimizer: str = "adam",
        optimizer_kwargs: dict[str, Any] | None = None,
        lr_scheduler: str | None = None,
        lr_scheduler_kwargs: dict[str, Any] | None = None,
        entropy_weight: float = 0.0,
        max_grad_norm: float = 1.0,
        normalize_advantage: bool = False,
        critic_loss_weight: float = 0.5,
        num_starts: int | None = None,
        advantage_scaler: RewardScaler | BatchRewardScaler | None = None,
        bl_warmup_epochs: int = 0,
        train_strategy: str = "sampling",
        val_strategy: str = "greedy",
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        """Build the algorithm, its baseline and its optimizer.

        Args:
            env: Routing environment.
            policy: Policy.
            baseline: Baseline name (``none``, ``exponential``, ``mean``, ``pomo``, ``rollout``, ``critic``,
                ``shared``) or object.
            baseline_kwargs: Baseline constructor arguments (e.g. ``{"beta": 0.8}``, ``{"bl_alpha": 0.05}``,
                critic sizes).
            optimizer: ``adam``, ``adamw`` or ``rmsprop``.
            optimizer_kwargs: Optimizer arguments (default ``{"lr": 1e-4}``).
            lr_scheduler: Scheduler name or None.
            lr_scheduler_kwargs: Scheduler arguments.
            entropy_weight: Entropy bonus weight (upstream default 0).
            max_grad_norm: Clipping norm (upstream default 1.0).
            normalize_advantage: Scale the advantage by its batch std (upstream default False).
            critic_loss_weight: Critic value-loss weight (A2C default 0.5).
            num_starts: Training starts per instance.
            advantage_scaler: Optional advantage scaler.
            bl_warmup_epochs: Wrap the baseline in a :class:`WarmupBaseline` over this many epochs (0: no warmup).
            train_strategy: Training decoding strategy.
            val_strategy: Validation decoding strategy.
            seed: Seed of the mini-batch shuffling.
            device: Device of the episodes.
        """
        self.env = env
        self.policy = policy
        self.device = torch.device(device)
        bl = get_baseline(baseline, policy, **(baseline_kwargs or {}))
        if bl_warmup_epochs > 0:
            bl = WarmupBaseline(bl, warmup_epochs=bl_warmup_epochs, **(baseline_kwargs or {}))
        self.baseline: Baseline = bl
        self.entropy_weight = entropy_weight
        self.max_grad_norm = max_grad_norm
        self.normalize_advantage = normalize_advantage
        self.critic_loss_weight = critic_loss_weight
        self.num_starts = num_starts
        self.advantage_scaler = advantage_scaler
        self.train_strategy = train_strategy
        self.val_strategy = val_strategy
        self.optimizer = build_optimizer(self.parameters(), optimizer, optimizer_kwargs)
        self.lr_scheduler = build_lr_scheduler(self.optimizer, lr_scheduler, lr_scheduler_kwargs)
        self.data_generator = torch.Generator().manual_seed(seed)
        self.epoch = 0

    # ------------------------------------------------------------------ setup

    def parameters(self) -> list[nn.Parameter]:
        """Optimised parameters: the policy's plus the baseline's learnable ones.

        Returns:
            Parameters.
        """
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for p in [*self.policy.parameters(), *self.baseline.get_learnable_parameters()]:
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                params.append(p)
        return params

    def baseline_only_parameters(self) -> list[nn.Parameter]:
        """Learnable baseline parameters that the policy does not own (the critic of ``critic``/``shared``).

        Returns:
            Parameters (empty for the non-learnable baselines).
        """
        policy_ids = {id(p) for p in self.policy.parameters()}
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for p in self.baseline.get_learnable_parameters():
            if id(p) not in policy_ids and id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                params.append(p)
        return params

    def clip_gradients(self) -> torch.Tensor:
        """Clip the policy and the baseline gradients as two separate groups.

        Upstream clips only ``policy.parameters()`` (``on_before_optimizer_step``). The port also trains learnable
        baselines; their value-loss gradients are on the raw reward scale, so they are clipped on their own and
        never shrink the policy step.

        Returns:
            Norm of the policy gradients before clipping (the reported ``grad_norm``).
        """
        policy_params = [p for p in self.policy.parameters() if p.requires_grad]
        baseline_params = self.baseline_only_parameters()
        if self.max_grad_norm > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(policy_params, self.max_grad_norm)
            if baseline_params:
                torch.nn.utils.clip_grad_norm_(baseline_params, self.max_grad_norm)
            return grad_norm
        grads = [p.grad.detach().norm() for p in policy_params if p.grad is not None]
        return torch.stack(grads).norm() if grads else torch.zeros(())

    def setup_baseline(self, comparison_size: int = 1000, seed: int = 1234) -> None:
        """Create the rollout baseline's private comparison pool (no-op for other baselines).

        Args:
            comparison_size: Pool size.
            seed: Pool seed.
        """
        configure = getattr(self.baseline, "configure_comparison", None)
        if configure is not None:
            configure(self.env, comparison_size, seed)

    def _train_num_starts(self, td: TensorDictBase) -> int:
        """Training starts per instance.

        Args:
            td: Reset state.

        Returns:
            Number of starts.
        """
        if self.num_starts is not None:
            return int(self.num_starts)
        return int(self.env.get_num_starts(td)) if self.baseline.requires_multistart else 1

    # ------------------------------------------------------------------ step

    def rollout(self, td: TensorDictBase, phase: str = "train") -> dict[str, Any]:
        """Decode a batch: sampled (multistart when configured) in training, greedy otherwise.

        Args:
            td: Reset state ``[B]``.
            phase: ``"train"``, ``"val"`` or ``"test"``.

        Returns:
            Policy output plus ``num_starts`` (rows are ``B * num_starts``).
        """
        if phase != "train":
            out = dict(self.policy(td, self.env, strategy=self.val_strategy))
            out["num_starts"] = 1
            return out
        num_starts = self._train_num_starts(td)
        strategy = self.train_strategy
        if num_starts > 1 and not strategy.startswith("multistart"):
            strategy = f"multistart_{strategy}"
        out = dict(self.policy(td, self.env, strategy=strategy, num_starts=num_starts))
        out["num_starts"] = num_starts
        return out

    def calculate_loss(
        self,
        td: TensorDictBase,
        out: dict[str, Any],
        env: Any = None,
        baseline_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """REINFORCE loss of a decoded batch.

        Args:
            td: Reset state ``[B]`` (passed to the baseline).
            out: Output of :meth:`rollout` (``reward``, ``log_likelihood``, optional ``entropy`` and
                ``num_starts``).
            env: Environment (default :attr:`env`).
            baseline_val: Precomputed baseline values (from a :class:`~src.pipeline.nco.data.BaselineDataset`).

        Returns:
            ``(loss, metrics)`` with detached metric tensors (``policy_loss``, ``advantage``, ``baseline``,
            ``reward``, ``log_likelihood`` and, when present, ``entropy`` and ``critic_loss``).
        """
        env = env if env is not None else self.env
        num_starts = int(out.get("num_starts", 1))
        reward = cast(torch.Tensor, out["reward"])
        log_likelihood = cast(torch.Tensor, out["log_likelihood"])
        if num_starts > 1:
            batch = reward.numel() // num_starts
            reward = reward.reshape(batch, num_starts)
            log_likelihood = log_likelihood.reshape(batch, num_starts)
        if baseline_val is None:
            baseline_val = self.baseline.eval(td, reward, env)
        bl = align_baseline(baseline_val, reward)
        advantage = reward - bl.detach()
        weight = advantage.detach()
        if self.advantage_scaler is not None:
            weight = self.advantage_scaler(weight)
        if self.normalize_advantage and weight.numel() > 1:
            weight = weight / weight.std().clamp_min(1e-8)
        policy_loss = -(weight * log_likelihood).mean()
        loss = policy_loss
        metrics: dict[str, torch.Tensor] = {
            "policy_loss": policy_loss.detach(),
            "advantage": advantage.mean().detach(),
            "baseline": bl.mean().detach(),
            "reward": reward.mean().detach(),
            "log_likelihood": log_likelihood.mean().detach(),
        }
        if self.entropy_weight > 0 and "entropy" in out:
            entropy = cast(torch.Tensor, out["entropy"]).mean()
            loss = loss - self.entropy_weight * entropy
            metrics["entropy"] = entropy.detach()
        if self.baseline.get_learnable_parameters() and bl.requires_grad:
            critic_loss = nn.functional.mse_loss(bl, reward.detach())
            loss = loss + self.critic_loss_weight * critic_loss
            metrics["critic_loss"] = critic_loss.detach()
        return loss, metrics

    def train_step(self, batch: TensorDictBase) -> dict[str, float]:
        """One optimisation step on a batch of instances.

        Args:
            batch: Instances ``[B]`` (generator output) or a :class:`~src.pipeline.nco.data.BaselineDataset` batch.

        Returns:
            Metrics as floats: ``loss``, ``grad_norm`` and those of :meth:`calculate_loss`.

        Raises:
            TrainingError: If the loss is not finite.
        """
        self.policy.train()
        self.baseline.train()
        instances, baseline_val = self.baseline.unwrap_batch(batch)
        td = cast(TensorDict, self.env.reset(cast(TensorDictBase, instances).to(self.device)))
        out = self.rollout(td, "train")
        loss, metrics = self.calculate_loss(td, out, self.env, baseline_val)
        if not bool(torch.isfinite(loss)):
            raise TrainingError(f"non-finite REINFORCE loss {loss.item()}")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = self.clip_gradients()
        self.optimizer.step()
        result = {key: float(value) for key, value in metrics.items()}
        result["loss"] = float(loss.detach())
        result["grad_norm"] = float(grad_norm)
        return result

    # ------------------------------------------------------------------ epochs

    def on_epoch_end(self, epoch: int | None = None, val_dataset: Any = None, val_metric: float | None = None) -> None:
        """Baseline epoch callback (rollout promotion, warmup) and scheduler step.

        Args:
            epoch: Epoch index (default :attr:`epoch`).
            val_dataset: Validation dataset (reporting only).
            val_metric: Metric for a ``plateau`` scheduler.
        """
        epoch = self.epoch if epoch is None else epoch
        self.baseline.epoch_callback(self.policy, epoch, val_dataset=val_dataset, env=self.env)
        if self.lr_scheduler is not None:
            if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if val_metric is not None:
                    self.lr_scheduler.step(val_metric)
            else:
                self.lr_scheduler.step()
        self.epoch = epoch + 1

    def validate(self, data: TensorDictBase | TensorDictDataset, **kwargs: Any) -> dict[str, Any]:
        """Evaluate the policy with :attr:`val_strategy` (see :func:`~src.pipeline.nco.evaluate.evaluate_policy`).

        Args:
            data: Instances.
            kwargs: :func:`evaluate_policy` options (``reference_cost``, ``batch_size``, ...).

        Returns:
            Evaluation results.
        """
        kwargs.setdefault("strategy", self.val_strategy)
        return evaluate_policy(self.policy, self.env, data, **kwargs)

    def fit(
        self,
        epochs: int,
        train_size: int,
        batch_size: int,
        val_data: TensorDictBase | TensorDictDataset | None = None,
        comparison_size: int | None = None,
        comparison_seed: int = 1234,
    ) -> list[dict[str, float]]:
        """Train for ``epochs`` epochs on fresh instances drawn from the environment's generator.

        Every epoch draws ``train_size`` instances, wraps them with the rollout baseline's values when the
        baseline precomputes them, runs :meth:`train_step` on shuffled mini-batches, then :meth:`on_epoch_end`.

        Args:
            epochs: Epochs.
            train_size: Instances per epoch.
            batch_size: Mini-batch size.
            val_data: Optional validation instances (greedy reward reported per epoch).
            comparison_size: Rollout comparison pool size (default ``train_size``, at least 2).
            comparison_seed: Rollout comparison pool seed.

        Returns:
            One dict per epoch: the mean of each training metric, plus ``val_reward`` with ``val_data``.
        """
        self.setup_baseline(max(2, comparison_size if comparison_size is not None else train_size), comparison_seed)
        history: list[dict[str, float]] = []
        for _ in range(epochs):
            dataset = prepare_epoch(self.policy, self.env, self.baseline, regenerate_dataset(self.env, train_size))
            totals: dict[str, float] = {}
            steps = 0
            for batch in iterate_batches(dataset, batch_size, shuffle=True, generator=self.data_generator):
                for key, value in self.train_step(batch).items():
                    totals[key] = totals.get(key, 0.0) + value
                steps += 1
            summary = {key: value / max(steps, 1) for key, value in totals.items()}
            val_metric = None
            if val_data is not None:
                val_metric = float(self.validate(val_data)["mean_reward"])
                summary["val_reward"] = val_metric
            summary["epoch"] = float(self.epoch)
            history.append(summary)
            self.on_epoch_end(val_dataset=val_data, val_metric=val_metric)
            if not all(math.isfinite(v) for v in summary.values()):
                break
        return history

    # ------------------------------------------------------------------ checkpoints

    def state_dict(self) -> dict[str, Any]:
        """Checkpoint state.

        Returns:
            Policy, baseline, optimizer and scheduler states plus the epoch counter.
        """
        state: dict[str, Any] = {
            "policy": self.policy.state_dict(),
            "baseline": self.baseline.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": self.epoch,
        }
        if self.lr_scheduler is not None:
            state["lr_scheduler"] = self.lr_scheduler.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a checkpoint from :meth:`state_dict`.

        Args:
            state: Checkpoint state.
        """
        self.policy.load_state_dict(state["policy"])
        self.baseline.load_state_dict(state["baseline"], strict=False)
        self.optimizer.load_state_dict(state["optimizer"])
        if self.lr_scheduler is not None and "lr_scheduler" in state:
            self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        self.epoch = int(state.get("epoch", 0))


__all__ = ["REINFORCE", "align_baseline"]
