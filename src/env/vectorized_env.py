"""Backward-compatible module path for ``src.envs.vectorized_env``."""

from __future__ import annotations

import sys

from src.envs import vectorized_env as _impl

sys.modules[__name__] = _impl
