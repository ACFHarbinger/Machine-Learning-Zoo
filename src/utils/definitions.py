"""Runtime constants used by the inference API and data loaders."""

from __future__ import annotations

import os

CORE_LOCK_WAIT_TIME = 1.0
BATCH_TIMEOUT = float(os.getenv("NGLAB_BATCH_TIMEOUT", "0.05"))
BATCH_SIZE = int(os.getenv("NGLAB_BATCH_SIZE", "32"))
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL = int(os.getenv("NGLAB_CACHE_TTL", "60"))


def update_lock_wait_time(cores: int | None) -> float:
    """Scale the default lock wait by the number of worker cores."""
    if cores is None:
        return CORE_LOCK_WAIT_TIME
    return CORE_LOCK_WAIT_TIME * cores
