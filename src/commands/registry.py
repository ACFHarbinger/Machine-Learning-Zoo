"""Build the top-level CLI parser by composing command-specific flag groups."""

from __future__ import annotations

import argparse

from .active_learning_parser import add_active_learning_args
from .crawler_parser import add_crawler_args
from .hpo_parser import add_hpo_args
from .inference_parser import add_inference_args
from .sentiment_parser import add_sentiment_args
from .train_parser import add_train_args


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlz")
    add_train_args(parser)
    add_inference_args(parser)
    add_crawler_args(parser)
    add_hpo_args(parser)
    add_active_learning_args(parser)
    add_sentiment_args(parser)
    return parser
