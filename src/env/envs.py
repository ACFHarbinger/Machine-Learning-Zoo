"""Backward-compatible module path for ``src.envs.envs``."""

from __future__ import annotations

import sys

from src.envs import envs as _impl

sys.modules[__name__] = _impl
