"""Optional PyTorch Lightning wrapper around an NCO algorithm (e.g. :class:`~src.pipeline.nco.REINFORCE`).

The plain-torch algorithm stays the source of truth: this module only maps Lightning hooks onto it
(``training_step`` -> ``rollout`` + ``calculate_loss``, ``on_train_epoch_end`` -> ``on_epoch_end``) and reuses
its optimizer and scheduler, mirroring WSmart-Route ``logic/src/pipeline/learning/common/base/module.py``.

Attributes:
    NCOLightningModule: LightningModule over an algorithm.

Example:
    >>> module = NCOLightningModule(REINFORCE(env, policy, baseline="exponential"), train_size=1024, batch_size=64)
    >>> pl.Trainer(max_epochs=2, accelerator="cpu", reload_dataloaders_every_n_epochs=1).fit(module)
"""

from __future__ import annotations

import logging
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase
from torch.utils.data import DataLoader

from .epoch import prepare_epoch, regenerate_dataset

logger = logging.getLogger(__name__)

try:
    import pytorch_lightning as pl
except ImportError as exc:  # pragma: no cover - pytorch-lightning is a core dependency of the zoo
    raise ImportError(
        "src.pipeline.nco.lightning_module needs pytorch-lightning; install the project dependencies with `uv sync`"
    ) from exc


def _collate(rows: list[TensorDict]) -> TensorDict:
    """Stack dataset rows into a batch.

    Args:
        rows: TensorDict rows.

    Returns:
        The batch.
    """
    return cast(TensorDict, torch.stack(rows).contiguous())


class NCOLightningModule(pl.LightningModule):
    """LightningModule over a plain-torch NCO algorithm.

    Attributes:
        algorithm: The wrapped algorithm (holds env, policy, baseline, optimizer).
        policy: The algorithm's policy (registered as a child module so Lightning moves and checkpoints it).
        baseline: The algorithm's baseline.
        train_size: Instances per epoch.
        batch_size: Mini-batch size.
        train_dataset: Current epoch's dataset.
    """

    def __init__(self, algorithm: Any, train_size: int = 1024, batch_size: int = 64) -> None:
        """Wrap ``algorithm``.

        Args:
            algorithm: Algorithm with ``rollout``, ``calculate_loss``, ``on_epoch_end``, ``optimizer``,
                ``lr_scheduler``, ``baseline``, ``env``, ``policy`` and ``max_grad_norm``.
            train_size: Instances per epoch.
            batch_size: Mini-batch size.
        """
        super().__init__()
        self.algorithm = algorithm
        self.policy = algorithm.policy
        self.baseline = algorithm.baseline
        self.train_size = train_size
        self.batch_size = batch_size
        self.train_dataset: Any = None

    def on_fit_start(self) -> None:
        """Create the rollout baseline's comparison pool; warn when the data would not be refreshed per epoch.

        Fresh instances (and fresh rollout-baseline values after a promotion) need
        ``Trainer(reload_dataloaders_every_n_epochs=1)``; otherwise :meth:`train_dataloader` runs once per fit.
        """
        self.algorithm.setup_baseline(max(2, self.train_size))
        if getattr(self.trainer, "reload_dataloaders_every_n_epochs", 1) != 1:
            logger.warning(
                "NCOLightningModule: pass Trainer(reload_dataloaders_every_n_epochs=1); otherwise every epoch reuses "
                "the first epoch's instances and rollout-baseline values"
            )

    def train_dataloader(self) -> DataLoader[Any]:
        """Fresh instances for the current epoch (wrapped with baseline values when precomputed).

        Returns:
            The loader.
        """
        dataset: Any = regenerate_dataset(self.algorithm.env, self.train_size)
        dataset = prepare_epoch(self.policy, self.algorithm.env, self.baseline, dataset)
        self.train_dataset = dataset
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=False, collate_fn=_collate)

    def training_step(self, batch: TensorDictBase, batch_idx: int) -> torch.Tensor:
        """Decode the batch and return the algorithm's loss.

        Args:
            batch: Instances (or a baseline-wrapped batch).
            batch_idx: Batch index.

        Returns:
            Loss.
        """
        instances, baseline_val = self.baseline.unwrap_batch(batch)
        td = self.algorithm.env.reset(cast(TensorDictBase, instances).to(self.device))
        out = self.algorithm.rollout(td, "train")
        loss, metrics = self.algorithm.calculate_loss(td, out, self.algorithm.env, baseline_val)
        for key, value in metrics.items():
            self.log(f"train/{key}", value, batch_size=td.batch_size[0])
        return cast(torch.Tensor, loss)

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """Clip the gradients as the algorithm does.

        Args:
            optimizer: Optimizer.
        """
        if self.algorithm.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.algorithm.parameters(), self.algorithm.max_grad_norm)

    def on_train_epoch_end(self) -> None:
        """Baseline epoch callback (the scheduler is stepped by Lightning)."""
        self.baseline.epoch_callback(self.policy, self.current_epoch, env=self.algorithm.env)

    def configure_optimizers(self) -> Any:
        """The algorithm's optimizer and scheduler.

        Returns:
            Optimizer, or a dict with the scheduler.
        """
        if self.algorithm.lr_scheduler is None:
            return self.algorithm.optimizer
        return {"optimizer": self.algorithm.optimizer, "lr_scheduler": self.algorithm.lr_scheduler}


__all__ = ["NCOLightningModule"]
