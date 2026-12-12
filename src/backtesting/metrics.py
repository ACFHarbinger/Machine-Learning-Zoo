"""Backward-compatible module path for ``src.pipeline.backtesting.metrics``."""

from __future__ import annotations

import sys

from src.pipeline.backtesting import metrics as _impl

sys.modules[__name__] = _impl
