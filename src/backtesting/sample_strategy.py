"""Backward-compatible module path for ``src.pipeline.backtesting.sample_strategy``."""

from __future__ import annotations

import sys

from src.pipeline.backtesting import sample_strategy as _impl

sys.modules[__name__] = _impl
