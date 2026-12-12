"""Shared argparse helpers for the Machine-Learning-Zoo CLI."""

from __future__ import annotations

import argparse
import sys
from typing import Any


class ConfigsParser(argparse.ArgumentParser):
    """ArgumentParser that prints help on error and exposes ``parse_process_args``."""

    def error(self, message: str) -> None:  # type: ignore[override]
        print(message, file=sys.stderr)
        self.print_help()
        raise SystemExit(2)

    def parse_process_args(
        self, args: list[str] | None = None
    ) -> tuple[str, dict[str, Any]]:
        """Parse argv and return ``(command, options_dict)``.

        Raises SystemExit when no subcommand is selected.
        """
        namespace = self.parse_args(args)
        options = vars(namespace)
        command = options.pop("command", None)
        if not command:
            self.error("a command is required")
        return str(command), options


class LowercaseAction(argparse.Action):
    """Store the option value lowercased (None stays None)."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        if values is None:
            setattr(namespace, self.dest, None)
        else:
            setattr(namespace, self.dest, str(values).lower())


class StoreDictKeyPair(argparse.Action):
    """Parse ``key=value`` tokens into a dictionary."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        result: dict[str, str] = {}
        tokens = values if isinstance(values, list) else [values]
        for token in tokens:
            if token is None:
                continue
            if "=" not in str(token):
                parser.error(f"invalid key=value pair: {token}")
            key, value = str(token).split("=", 1)
            result[key] = value
        setattr(namespace, self.dest, result)
