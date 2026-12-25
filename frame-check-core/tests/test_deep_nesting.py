"""Code that is nested more deeply than Python's default recursion limit."""

import ast
import sys
import threading

import pytest
from frame_check_core import Checker
from frame_check_core.util.deep_stack import with_deep_stack

FRAME = 'import pandas as pd\ndf = pd.DataFrame({"a": [1]})\n'


@pytest.mark.parametrize(
    "code",
    [
        "x = " + " + ".join(["1"] * 2000),
        "x = " + " + ".join(['df["a"]'] * 2000),
        "x = df" + ".fillna(0)" * 1000,
        "x = other" + ".method(0)" * 1000,
        "x = other" + "[0]" * 2000,
        "x = " + "1 if c else " * 1000 + "2",
        "if c == 0:\n  x = 0\n"
        + "".join(f"elif c == {i}:\n  x = {i}\n" for i in range(1, 600)),
    ],
    ids=["terms", "reads", "frame chain", "chain", "subscripts", "conditions", "elif"],
)
def test_deeply_nested_code_is_checked(code: str):
    settings = sys.getrecursionlimit(), threading.stack_size()
    source = f'{FRAME}{code}\ndf["zz"]\n'
    (diagnostic,) = Checker.check(source).diagnostics
    assert diagnostic.message.startswith("Column 'zz' does not exist")
    assert (sys.getrecursionlimit(), threading.stack_size()) == settings


def test_a_module_object():
    tree = ast.parse(FRAME + "x = " + " + ".join(["1"] * 1000) + '\ndf["zz"]\n')
    assert len(Checker.check(tree).diagnostics) == 1


def test_endless_recursion_ends():
    def recurse() -> int:
        return recurse() + 1

    settings = sys.getrecursionlimit(), threading.stack_size()
    with pytest.raises(RecursionError, match="nested too deeply"):
        with_deep_stack(recurse)
    assert (sys.getrecursionlimit(), threading.stack_size()) == settings


def test_other_errors_are_raised():
    with pytest.raises(ZeroDivisionError):
        with_deep_stack(lambda: 1 / 0)
