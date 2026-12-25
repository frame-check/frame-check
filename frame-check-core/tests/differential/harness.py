"""
Compare the checker with pandas: run a program, check it, look for differences.

pandas is the reference, so no expected diagnostics are written down:

- a program that runs must get no diagnostics,
- a program that fails on a missing column must get one, not on earlier lines,
- the columns tracked for a frame must include its real columns (tracking too
  many only hides errors, tracking too few causes false positives).
"""

import contextlib
import io
import os
import re
import sys
import traceback
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any

import pandas as pd
from frame_check_core import Checker

PRELUDE = "import pandas as pd\nimport numpy as np\n"
FILENAME = "<program>"

# Limits for traced programs, which may be random: a cross join in a loop
# squares the size of a frame each time, and soon takes all the memory
MAX_LINES = 2000
MAX_CELLS = 5000

# What a missing column raises
COLUMN_ERRORS = ("KeyError", "AttributeError", "UndefinedVariableError")


class LimitExceeded(Exception):
    """A traced program ran for too long, or its data got too big."""


@dataclass
class Outcome:
    """What happened when a program ran."""

    names: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    # Lines of the program in the traceback, outermost first
    error_lines: list[int] = field(default_factory=list)
    # The lines that ran, if traced
    executed: set[int] | None = None

    @property
    def missing_column(self) -> bool:
        return self.error is not None and self.error.startswith(COLUMN_ERRORS)


@contextlib.contextmanager
def _restored(directory: Path) -> Iterator[None]:
    """Work in `directory`, and undo what programs change globally."""
    modules, cwd = set(sys.modules), Path.cwd()
    classes: tuple[Any, ...] = (pd.DataFrame, pd.Series)
    attributes = [(set(vars(c)), set(c._accessors)) for c in classes]
    os.chdir(directory)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        os.chdir(cwd)
        # Accessors registered with pd.api.extensions
        for cls, (names, accessors) in zip(classes, attributes, strict=True):
            for name in set(vars(cls)) - names:
                delattr(cls, name)
            cls._accessors &= accessors
        for name in set(sys.modules) - modules:
            if not name.startswith(("pandas", "numpy")):
                del sys.modules[name]


@contextlib.contextmanager
def _traced(lines: set[int]) -> Iterator[None]:
    """Collect the lines of the program that run, and enforce the limits."""
    count = 0

    def trace(frame: FrameType, event: str, _: object) -> Any:
        nonlocal count
        if frame.f_code.co_filename != FILENAME:
            return None
        if event == "line":
            lines.add(frame.f_lineno)
            count += 1
            if count > MAX_LINES:
                raise LimitExceeded(f"ran more than {MAX_LINES} lines")
            for name, value in frame.f_locals.items():
                if isinstance(value, pd.DataFrame) and value.size > MAX_CELLS:
                    raise LimitExceeded(f"{name} has {value.size} cells")
        return trace

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        yield
    finally:
        sys.settrace(previous)


def execute(code: str, directory: Path, trace: bool = False) -> Outcome:
    """
    Run `code` with pandas.

    With `trace`, record the lines that run, and stop the program with
    LimitExceeded if it takes too many steps or its frames get too big.
    """
    outcome = Outcome({"__name__": "__program__"}, executed=set() if trace else None)
    tracing = (
        contextlib.nullcontext()
        if outcome.executed is None
        else _traced(outcome.executed)
    )
    try:
        with (
            _restored(directory),
            contextlib.redirect_stdout(io.StringIO()),
            tracing,
        ):
            exec(compile(code, FILENAME, "exec"), outcome.names)  # noqa: S102
    except Exception as error:  # noqa: BLE001 - the outcome of the program
        outcome.error = f"{type(error).__name__}: {error}"
        outcome.error_lines = [
            frame.lineno
            for frame in traceback.extract_tb(error.__traceback__)
            if frame.filename == FILENAME and frame.lineno is not None
        ]
    return outcome


def _wrong_schemas(checker: Checker, names: dict[str, Any]) -> list[str]:
    """Differences between the tracked and the real frames."""
    found = []
    for name, tracker in checker.dfs.items():
        value = names.get(name)
        if value is None:
            continue
        if not isinstance(value, pd.DataFrame):
            found.append(f"{name} is tracked as a frame, but is a {type(value)}")
        # With several levels, df["a"] selects from the first
        elif missing := set(value.columns.get_level_values(0)) - set(tracker.columns):
            found.append(f"{name} also has columns {sorted(map(repr, missing))}")
        elif tracker.index is not None and tracker.index != tuple(value.index.names):
            found.append(f"{name} has the index {tuple(value.index.names)}")
        elif (
            tracker.order is not None
            and value.columns.nlevels == 1
            and tracker.order != tuple(value.columns)
        ):
            found.append(f"{name} has its columns in the order {tuple(value.columns)}")
    return found


def difference(code: str, outcome: Outcome) -> str | None:
    """
    How the checker is wrong about `code`, or None if it isn't.

    If the outcome was traced, diagnostics on lines that didn't run are
    ignored: pandas can't tell whether those are right.
    """
    checker = Checker.check(code)
    diagnostics = [
        (d.region.start.row, d.message.splitlines()[0])
        for d in checker.diagnostics
        if outcome.executed is None or d.region.start.row in outcome.executed
    ]
    if outcome.error is None:
        if diagnostics:
            return f"false positive: {diagnostics}"
        if wrong := _wrong_schemas(checker, outcome.names):
            return f"wrong schema: {wrong}"
    elif outcome.missing_column:
        if not diagnostics:
            return f"missed error: {outcome.error}"
        # The lines before the failing one ran
        if early := [d for d in diagnostics if d[0] < min(outcome.error_lines)]:
            return f"false positive: {early}"
    return None


@dataclass(frozen=True)
class Snippet:
    name: str
    code: str
    known_failure: bool


def load_snippets(path: Path) -> list[Snippet]:
    """
    Read the snippets in `path`.

    Each starts with a line `### name`. A name ending with `[known failure]`
    marks a difference that isn't fixed yet.
    """
    parts = re.split(
        r"^### (.+)\n", path.read_text(encoding="utf-8"), flags=re.MULTILINE
    )
    marker = " [known failure]"
    return [
        Snippet(
            name=header.removesuffix(marker),
            code=PRELUDE + body,
            known_failure=header.endswith(marker),
        )
        for header, body in zip(parts[1::2], parts[2::2], strict=True)
    ]
