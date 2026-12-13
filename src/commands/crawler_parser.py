"""CLI flags for the news crawler."""

from __future__ import annotations

import argparse


def add_crawler_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--website", "--url", dest="website", default=None, help="Site to crawl"
    )
    return parser
