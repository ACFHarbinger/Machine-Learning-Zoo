"""Backward-compatible entry point for the inference CLI.

``from src import infer`` / ``python -m src.infer`` used to live here; the
implementation is ``src.pipeline.inference.cli``.
"""

from __future__ import annotations

from .pipeline.inference.cli import main

__all__ = ["main"]


if __name__ == "__main__":
    main()
