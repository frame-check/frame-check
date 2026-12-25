"""`# frame-check: ignore` comments."""

import ast

import pytest
from frame_check_core import Checker

FRAME = 'import pandas as pd\ndf = pd.DataFrame({"a": [1]})\n'


def rows(code: str) -> list[int]:
    """The rows of `code` that have diagnostics, counted from 1."""
    return [d.region.start.row - 2 for d in Checker.check(FRAME + code).diagnostics]


@pytest.mark.parametrize(
    "code",
    [
        'df["zz"]  # frame-check: ignore\n',
        'df["zz"]  # frame-check: ignore',
        'df["zz"]  #frame-check:ignore\n',
        'df["zz"]  # frame-check: ignore (added by a trigger)\n',
        'df["zz"]  # frame-check: ignore, added by a trigger\n',
        'df["zz"]  # noqa: B018  # frame-check: ignore\n',
        'df["zz"]  # frame-check: ignore\r\nx = 1\r\n',
        'df["zz"]  # frame-check: ignore\rx = 1\r',
        # On any line of the code in the diagnostic
        'df.drop(  # frame-check: ignore\n    columns=["zz"],\n)\n',
        'df.drop(\n    columns=["zz"],  # frame-check: ignore\n)\n',
        'df.drop(\n    columns=["zz"],\n)  # frame-check: ignore\n',
        'df[["a",\n    # frame-check: ignore\n    "zz"]]\n',
        # Where the line itself can't have a comment
        'df["zz"] \\\n    + 1  # frame-check: ignore\n',
        'x = f"""\n{df["zz"]}\n"""  # frame-check: ignore\n',
        'df.query("""\n  zz > 1\n""")  # frame-check: ignore\n',
    ],
)
def test_ignored(code: str):
    assert rows(code.replace("# frame-check: ignore", "#").replace("#frame", "#"))
    assert rows(code) == []


@pytest.mark.parametrize(
    "code",
    [
        'df["zz"]  # frame-check\n',
        'df["zz"]  # frame-check: ignored\n',
        'df["zz"]  # frame-check: ignore-file\n',
        'df["zz"]  # frame-check: ignore[yy]\n',
        'df["zz"]  # noqa\n',
        'df["zz"]  # type: ignore\n',
        # Not a comment
        'df["zz"], "# frame-check: ignore"\n',
        # On another line
        'df["zz"]\n# frame-check: ignore\n',
    ],
)
def test_not_ignored(code: str):
    assert rows(code) == [1]


def test_only_the_line_of_the_comment():
    code = 'df["x"]\ndf["y"]  # frame-check: ignore\ndf["z"]\n'
    assert rows(code) == [1, 3]
    assert rows('f(\n  df["x"],\n  df["y"],  # frame-check: ignore\n)\n') == [2]


def test_a_module_object_has_no_comments():
    tree = ast.parse(FRAME + 'df["zz"]  # frame-check: ignore\n')
    assert len(Checker.check(tree).diagnostics) == 1
