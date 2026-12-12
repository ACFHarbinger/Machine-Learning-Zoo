"""CLI flags for sentiment analysis."""

from __future__ import annotations

import argparse


def add_sentiment_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--text", default=None)
    parser.add_argument("--file", default=None)
    parser.add_argument("--crawl", action="store_true")
    return parser
