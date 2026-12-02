"""In-memory instance datasets for NCO training: a TensorDict of instances, optionally with baseline values.

Adapted from the ``TensorDictDataset`` / ``BaselineDataset`` pair of WSmart-Route ``logic/src/data/datasets``.
Batches are TensorDicts. A :class:`BaselineDataset` batch is ``TensorDict({"data": instances, "baseline": [B, 1]})``,
which :meth:`~src.pipeline.nco.baselines.Baseline.unwrap_batch` splits again.

Attributes:
    TensorDictDataset: Dataset over the rows of one TensorDict.
    BaselineDataset: Dataset paired with precomputed baseline values.
    iterate_batches: Deterministic mini-batch iterator (no DataLoader workers).

Example:
    >>> ds = TensorDictDataset(env.generator(batch_size=[512]))
    >>> for batch in iterate_batches(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(0)):
    ...     td = env.reset(batch)
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import torch
from tensordict import TensorDict, TensorDictBase
from torch.utils.data import Dataset

from ...exceptions import ConfigurationError


class TensorDictDataset(Dataset[TensorDict]):
    """Rows of a TensorDict of instances.

    Attributes:
        data: Instances ``[N]``.
    """

    def __init__(self, data: TensorDictBase) -> None:
        """Wrap ``data``.

        Args:
            data: Instances with a one-dimensional batch size.

        Raises:
            ConfigurationError: If ``data`` is not one-dimensional.
        """
        if len(data.batch_size) != 1:
            raise ConfigurationError(f"TensorDictDataset needs a 1-D batch, got {tuple(data.batch_size)}")
        self.data = cast(TensorDict, data)

    def __len__(self) -> int:
        """Number of instances.

        Returns:
            ``N``.
        """
        return int(self.data.batch_size[0])

    def __getitem__(self, index: int | torch.Tensor) -> TensorDict:
        """Instance(s) at ``index``.

        Args:
            index: Row index or index tensor.

        Returns:
            The rows.
        """
        return cast(TensorDict, self.data[index])


class BaselineDataset(Dataset[TensorDict]):
    """A dataset paired with one baseline value per instance.

    Attributes:
        dataset: Wrapped dataset.
        baseline: Baseline values ``[N, 1]``.
    """

    def __init__(self, dataset: TensorDictDataset, baseline: torch.Tensor) -> None:
        """Pair ``dataset`` with ``baseline``.

        Args:
            dataset: Instances.
            baseline: Values ``[N]`` or ``[N, 1]``.

        Raises:
            ConfigurationError: On a length mismatch.
        """
        if baseline.numel() != len(dataset):
            raise ConfigurationError(f"{baseline.numel()} baseline values for {len(dataset)} instances")
        self.dataset = dataset
        self.baseline = baseline.reshape(-1, 1)

    def __len__(self) -> int:
        """Number of instances.

        Returns:
            ``N``.
        """
        return len(self.dataset)

    def __getitem__(self, index: int | torch.Tensor) -> TensorDict:
        """Instance(s) and baseline value(s).

        Args:
            index: Row index or index tensor.

        Returns:
            ``TensorDict({"data": ..., "baseline": ...})``.
        """
        data = self.dataset[index]
        return TensorDict({"data": data, "baseline": self.baseline[index]}, batch_size=data.batch_size)


def iterate_batches(
    dataset: TensorDictDataset | BaselineDataset,
    batch_size: int,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
) -> Iterator[TensorDict]:
    """Yield mini-batches of ``dataset`` (the last one may be smaller).

    Args:
        dataset: Dataset.
        batch_size: Rows per batch.
        shuffle: Shuffle the rows (with ``generator``).
        generator: Generator of the permutation.

    Yields:
        Batches as TensorDicts.

    Raises:
        ConfigurationError: For a non-positive ``batch_size``.
    """
    if batch_size <= 0:
        raise ConfigurationError(f"batch_size must be positive, got {batch_size}")
    n = len(dataset)
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        yield dataset[order[start : start + batch_size]]


__all__ = ["BaselineDataset", "TensorDictDataset", "iterate_batches"]
