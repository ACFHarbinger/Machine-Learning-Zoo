"""Backward-compatible module path for ``src.envs.trading_env``."""

from __future__ import annotations

import sys

from src.envs import trading_env as _impl

sys.modules[__name__] = _impl
