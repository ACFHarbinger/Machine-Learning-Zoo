"""Backward-compatible module path for ``src.pipeline.backtesting.strategy``."""

from __future__ import annotations

import sys

from src.pipeline.backtesting import strategy as _impl

sys.modules[__name__] = _impl
