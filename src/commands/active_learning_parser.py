"""CLI flags for active learning."""

from __future__ import annotations

import argparse


def add_active_learning_args(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    parser.add_argument(
        "--method",
        default="quantile",
        choices=["quantile", "mc_dropout", "random"],
    )
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--pool_path", default=None)
    return parser
