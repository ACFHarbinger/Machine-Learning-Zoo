"""CLI flags for the inference command."""

from __future__ import annotations

import argparse


def add_inference_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", default="lstm")
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--load_path", default=None)
    parser.add_argument("--id", default=None)
    parser.add_argument("--seed", type=int, default=1234)
    return parser
