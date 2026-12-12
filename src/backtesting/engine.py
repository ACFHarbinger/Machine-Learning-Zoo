"""Backward-compatible module path for ``src.pipeline.backtesting.engine``."""

from __future__ import annotations

import sys

from src.pipeline.backtesting import engine as _impl

sys.modules[__name__] = _impl
