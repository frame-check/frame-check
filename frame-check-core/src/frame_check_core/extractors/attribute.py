"""
Extractor for attribute-style column references.

`df.price` reads the column 'price' when 'price' isn't an attribute or method
of DataFrames (see `frame_check_core.attributes`).

Example patterns matched:
    df.price
    data.amount

Example patterns NOT matched:
    df.shape           # A DataFrame attribute
    df.sum             # A DataFrame method
    df._private        # Private or dunder name
    df.a.b             # Nested attribute
    df.price = 1       # Sets an attribute, not a column
"""

import ast

from frame_check_core.attributes import may_be_column
from frame_check_core.refs import ColumnRef, is_attribute, is_name

__all__ = ["extract_attribute_ref"]


def extract_attribute_ref(node: ast.expr) -> list[ColumnRef] | None:
    """
    Extract a column reference from an attribute read (`name.column`).

    Args:
        node: The AST expression to analyze.

    Returns:
        A list containing a single `ColumnRef` if the pattern matches;
        `None` otherwise.

    Example:
        >>> import ast
        >>> expr = ast.parse("df.amount", mode="eval").body
        >>> refs = extract_attribute_ref(expr)
        >>> refs[0].df_name, refs[0].col_names
        ('df', ['amount'])
    """
    if (
        is_attribute(node)
        and type(node.ctx) is ast.Load
        and is_name(node.value)
        and may_be_column(node.attr)
    ):
        return [ColumnRef(node, node.value.id, [node.attr])]
    return None
