"""CLI argument parsers for training, inference, HPO, and related commands."""

from __future__ import annotations

from .registry import get_parser

__all__ = ["get_parser"]
