"""The `frame-check` command."""

import argparse
import io
import os
import sys
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, TextIO

from .checker import Checker
from .config import Config, collect_python_files, missing_paths
from .formatting import format_diagnostic_rich
from .source import read_source

NO_PROBLEMS = 0
PROBLEMS_FOUND = 1
"""In the code that was checked, including syntax errors."""
FAILED = 2
"""Something wasn't checked. Also what argparse exits with."""


class _Version(argparse.Action):
    """Like the "version" action, but only looks it up when it's asked for."""

    def __init__(self, option_strings: Sequence[str], dest: str, **_: Any) -> None:
        super().__init__(
            option_strings, dest, nargs=0, help="Show the version and exit."
        )

    def __call__(self, parser: argparse.ArgumentParser, *_: Any) -> None:
        print(f"{parser.prog} {metadata.version('frame-check-core')}")
        parser.exit()


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser for frame-check CLI.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog="frame-check",
        description="A static checker for dataframes!",
        epilog=(
            "exit status:\n"
            "  0  no problems found\n"
            "  1  problems found\n"
            "  2  wrong usage or configuration, or a file could not be checked"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "files",
        type=str,
        nargs="*",
        help="Python files (file.py), directories (dir/) or glob patterns (dir/**/*.py) to check. Directories will be searched recursively by default.",
    )

    parser.add_argument(
        "--ignore",
        type=str,
        action="append",
        metavar="PATH",
        help="File (file.py), directory (dir/) or glob pattern (dir/**/*.py) to ignore during checking. Can be given more than once.",
        default=[],
    )
    parser.add_argument(
        "--non-recursive",
        "-n",
        action="store_true",
        help="Do not recursively check directories for Python files.",
        default=False,
    )
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        help="Path to a configuration file (if not specified, configuration will be read from frame-check.toml or pyproject.toml, if present).",
    )

    parser.add_argument("-v", "--version", action=_Version)

    return parser


def _find_config() -> Path | None:
    """The configuration file of the current directory."""
    for name in ("frame-check.toml", "pyproject.toml"):
        if (path := Path.cwd() / name).exists():
            return path
    return None


def _use_color(stream: TextIO) -> bool:
    """Whether to color the output. See https://no-color.org."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return stream.isatty() and os.environ.get("TERM") != "dumb"


def main(argv: list[str] | None = None, override_config: Config | None = None) -> int:
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args(argv)

    if not args.files:
        parser.print_help(sys.stderr)
        return FAILED

    if override_config is None:
        config = Config()
        if config_file := args.config or _find_config():
            try:
                config = Config.load_from(config_file)
            except (OSError, ValueError) as e:
                print(
                    f"Error loading configuration from {config_file}:\n{e}",
                    file=sys.stderr,
                )
                return FAILED
        config.update(
            exclude=args.ignore,
            recursive=False if args.non_recursive else None,
        )
    else:
        config = override_config

    if missing := missing_paths(args.files, recursive=config.recursive):
        for path in missing:
            print(f"Error: no such file or directory: {path!r}", file=sys.stderr)
        return FAILED

    python_files = collect_python_files(
        args.files,
        exclusion_patterns=config.exclude,
        recursive=config.recursive,
    )

    if not python_files:
        print("No Python files found to check.", file=sys.stderr)
        return NO_PROBLEMS

    # The code in a diagnostic may have characters the terminal can't show
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    color = _use_color(sys.stdout)
    status = NO_PROBLEMS

    # Process each file
    for file_path in python_files:
        try:
            diagnostics = Checker.check(file_path).diagnostics
            if diagnostics:
                status = max(status, PROBLEMS_FOUND)
                source_code = read_source(file_path)
                for diag in diagnostics:
                    print(
                        format_diagnostic_rich(
                            diag, file_path, source_code=source_code, color=color
                        )
                    )

        except SyntaxError as e:
            print(f"Syntax error in {file_path}:\n{e}", file=sys.stderr)
            status = max(status, PROBLEMS_FOUND)
        except Exception as e:  # noqa: BLE001 - keep checking the remaining files
            print(f"Error checking {file_path}:\n{e}", file=sys.stderr)
            status = FAILED

    return status
