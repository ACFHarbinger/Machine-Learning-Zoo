"""CLI flags for hyperparameter optimization."""

from __future__ import annotations

import argparse


def add_hpo_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", default="lstm")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--max_epochs", type=int, default=10)
    parser.add_argument("--gpus_per_trial", type=float, default=0.0)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--seed", type=int, default=1234)
    return parser
