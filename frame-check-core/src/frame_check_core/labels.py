"""
Column labels.

pandas accepts any hashable as a column label, but in practice labels are
strings or integers: `pd.DataFrame({0: [1], 1: [2]})`, `pd.DataFrame([[1, 2]])`
(columns 0 and 1), `pd.read_csv(..., header=None)` or `df.columns = [0, 1]`.

A `Label` is a `str` or an `int`, kept as the Python value itself, so `1` and
`"1"` are distinct labels, as they are in pandas. `bool` is excluded even
though it subclasses `int`: `True == 1` (and `1.0 == 1`), so they would
collide as set members and dict keys. Floats, `None`, booleans and tuples are
not labels; frames with such columns aren't tracked, and reads with such keys
aren't checked.
"""

import ast
from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing_extensions import TypeIs

Label = str | int


def is_label(value: object) -> "TypeIs[Label]":
    """Whether `value` is a supported column label (a `str`, or an `int` but not a `bool`)."""
    return type(value) is str or type(value) is int


def literal_label(node: ast.expr) -> Label | None:
    """The label of a literal like `"A"` or `0`, or None for any other expression."""
    if type(node) is ast.Constant and is_label(node.value):
        return node.value
    return None


def format_label(label: Label) -> str:
    """
    Render a label for messages: `'A'` for strings, `0` for integers.

    Strings are quoted, so column `0` and column `'0'` read differently.
    """
    if isinstance(label, str):
        return f"'{label}'"
    return repr(label)


def _sort_key(label: Label) -> tuple[bool, int, str]:
    if isinstance(label, str):
        return True, 0, label
    return False, label, ""


def sorted_labels(labels: Iterable[Label]) -> list[Label]:
    """Sort labels of mixed types: integers first, then strings."""
    return sorted(labels, key=_sort_key)
