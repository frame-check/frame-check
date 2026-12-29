"""Recognize selections: which keep every column, and which only some."""

import ast
import re
from collections.abc import Callable
from typing import Any

from frame_check_core.analysis.syntax import (
    _full_slice,
    _keyword,
    _literal_labels,
    _literal_strs,
    _references_name,
)
from frame_check_core.labels import Label, literal_label


def _iloc_keeps_columns(key: ast.expr) -> bool:
    """
    Whether `df.iloc[key]` is certainly a frame with all of `df`'s columns.

    That is a row slice or list (`df.iloc[:5]`, `df.iloc[[0, 2]]`), or
    `df.iloc[rows, :]` with such rows. A scalar row (`df.iloc[0]`) gives a
    Series, and an unresolved key may be one.
    """
    match key:
        case ast.Tuple(elts=[rows, cols]):
            return _full_slice(cols) and _iloc_keeps_columns(rows)
        case ast.Slice() | ast.List():
            return True
    return False


def _narrows_columns(expr: ast.expr) -> bool:
    """
    Whether the spine of `expr` goes through a selection of columns.

    That is a column indexer (`.iloc[:, [0, 1]]`, `.loc[:, mask]`,
    `.loc[:, "A"]`), a scalar row (`.iloc[0]`, a Series), a scalar accessor
    (`.at`, `.iat`), a single label or list (`df["A"]`, `df[["A"]]`), or a
    key computed from the frame's columns (`df[df.columns[:3]]`).

    Used when such an expression couldn't be evaluated: the result has an
    unknown subset of the columns, or isn't a frame at all.
    """
    while True:
        match expr:
            case ast.Subscript(
                value=ast.Attribute(value=inner, attr="iloc"), slice=key
            ):
                if not _iloc_keeps_columns(key):
                    return True
                expr = inner
            case ast.Subscript(value=ast.Attribute(value=inner, attr="loc"), slice=key):
                match key:
                    case ast.Tuple(elts=[_, cols]) if not _full_slice(cols):
                        return True
                expr = inner
            case ast.Subscript(value=ast.Attribute(attr="at" | "iat")):
                return True
            case ast.Subscript(value=inner, slice=key):
                if isinstance(key, (ast.List, ast.Constant)) or any(
                    isinstance(child, ast.Attribute) and child.attr == "columns"
                    for child in ast.walk(key)
                ):
                    return True
                expr = inner
            case ast.Call(func=inner) | ast.Attribute(value=inner):
                expr = inner
            case _:
                return False


# Methods whose result has a subset of the receiver's columns (rows are
# filtered, sorted or reordered, values changed, columns dropped), or is a
# Series indexed by them (reductions along the rows). A frame rebound to
# such a call whose result can't be computed keeps its tracked columns:
# they are a superset of the real ones. Any other method may add or rename
# columns, so the result is unknown.
_COLUMN_SUBSET_METHODS = frozenset(
    {
        # Rows
        "copy",
        "head",
        "tail",
        "sample",
        "sort_values",
        "sort_index",
        "drop_duplicates",
        "dropna",
        "query",
        "nlargest",
        "nsmallest",
        "truncate",
        "between_time",
        "at_time",
        "first",
        "last",
        "asfreq",
        "explode",
        "set_index",
        "tz_convert",
        "tz_localize",
        # Values
        "fillna",
        "ffill",
        "bfill",
        "pad",
        "backfill",
        "interpolate",
        "replace",
        "where",
        "mask",
        "round",
        "abs",
        "clip",
        "astype",
        "convert_dtypes",
        "infer_objects",
        "isna",
        "isnull",
        "notna",
        "notnull",
        "shift",
        "diff",
        "pct_change",
        "cumsum",
        "cumprod",
        "cummax",
        "cummin",
        "rank",
        "map",
        "applymap",
        # Columns
        "drop",
        "filter",
        "select_dtypes",
        "corr",
        "cov",
        "describe",
    }
)


# Window objects (df.rolling(3)) and their aggregations keeping the
# columns that support them (the numeric ones, or all for count)
_WINDOW_METHODS = frozenset({"rolling", "expanding", "ewm"})


_WINDOW_AGGREGATIONS = frozenset(
    {
        *("mean", "sum", "min", "max", "median", "std", "var", "sem"),
        *("skew", "kurt", "count", "rank", "first", "last", "nunique"),
        *("quantile", "apply"),
    }
)


def _window_aggregation(expr: ast.expr) -> tuple[ast.expr, str] | None:
    """
    The frame and window method of `<frame>.rolling(...).mean(...)` and the
    like, if `expr` is one.
    """
    match expr:
        case ast.Call(
            func=ast.Attribute(
                value=ast.Call(
                    func=ast.Attribute(value=frame, attr=window), keywords=window_kws
                ),
                attr=aggregation,
            ),
            keywords=keywords,
        ) if (
            window in _WINDOW_METHODS
            and aggregation in _WINDOW_AGGREGATIONS
            and all(kw.arg is not None for kw in [*window_kws, *keywords])
        ):
            return frame, window
    return None


# Reductions: a Series indexed by the columns, unless along `axis=1`
_REDUCTIONS = frozenset(
    {
        "sum",
        "mean",
        "median",
        "min",
        "max",
        "std",
        "var",
        "count",
        "nunique",
        "prod",
        "any",
        "all",
    }
)


def _keeps_column_subset(call: ast.Call, method: str) -> bool:
    """Whether `<frame>.method(...)` has a subset of the frame's columns."""
    if any(kw.arg is None for kw in call.keywords):
        # **kwargs may hold anything
        return False
    match method:
        case "reset_index":
            # Unless dropped, the index levels become columns
            drop = _keyword(call, "drop")
            return isinstance(drop, ast.Constant) and drop.value is True
        case "rename":
            # Only the index is renamed: df.rename(index={...})
            return not call.args and all(
                kw.arg not in ("mapper", "columns", "axis") for kw in call.keywords
            )
        case _ if method in _REDUCTIONS:
            axis = _keyword(call, "axis")
            return not call.args and (
                axis is None
                or (isinstance(axis, ast.Constant) and axis.value in (0, "index"))
            )
    return method in _COLUMN_SUBSET_METHODS


def _derived_subset(expr: ast.expr, name: str) -> bool:
    """
    Whether `expr` is the frame `name` through steps keeping a subset of
    its columns: row selections and `_COLUMN_SUBSET_METHODS` calls
    (`df[mask].dropna().head()`).

    Anything else on the spine (an unknown or column-changing method like
    `rename(columns=str.upper)` or `pipe(f)`, an attribute like `df.T` or a
    column `df.a`, a selection narrowing the columns) may give columns that
    aren't tracked.
    """
    if _narrows_columns(expr):
        return False
    while True:
        match expr:
            case ast.Name(id=root):
                return root == name
            case ast.Call(func=ast.Attribute(value=inner, attr=method)):
                if not _keeps_column_subset(expr, method):
                    return False
                expr = inner
            case ast.Subscript(value=ast.Attribute(value=inner, attr="loc" | "iloc")):
                expr = inner
            case ast.Subscript(value=inner):
                expr = inner
            case _:
                return False


def _keeps_columns(expr: ast.expr, name: str) -> bool:
    """
    Whether `df = expr` (with `name` being `df`) leaves `df` with a subset
    of its tracked columns, so they can be kept when `expr` can't be
    evaluated.

    Besides `_derived_subset` chains, that is arithmetic and comparisons of
    such frames with each other or with constants (`(df - df.mean()) /
    df.std()`), and conditional expressions of them.
    """
    match expr:
        case ast.IfExp(body=body, orelse=orelse):
            return _keeps_columns(body, name) and _keeps_columns(orelse, name)
        case ast.UnaryOp(operand=operand):
            return _keeps_columns(operand, name)
        case ast.BinOp(left=left, right=right):
            operands = [left, right]
        case ast.Compare(left=left, comparators=comparators):
            operands = [left, *comparators]
        case _:
            return _derived_subset(expr, name)
    frames = [op for op in operands if not isinstance(op, ast.Constant)]
    return bool(frames) and all(_keeps_columns(op, name) for op in frames)


def _row_mask(key: ast.expr) -> bool:
    """
    Whether `df[key]` / `df.loc[key]` certainly selects rows, keeping every
    column: a slice or a boolean mask (a comparison, `~`, `&`, `|`, `^`, or
    a predicate like `df["a"].isin([...])` or `.str.contains(...)`).

    Keys computed from the frame's columns (`df[df.columns != "a"]`) aren't
    row masks.
    """
    match key:
        case ast.Slice() | ast.Compare() | ast.UnaryOp(op=ast.Invert()):
            pass
        case ast.BinOp(op=ast.BitAnd() | ast.BitOr() | ast.BitXor()):
            pass
        case ast.Call(func=ast.Attribute(attr=method)) if method in _MASK_PREDICATES:
            pass
        case _:
            return False
    return not any(
        isinstance(child, ast.Attribute) and child.attr == "columns"
        for child in ast.walk(key)
    )


# Methods giving labels among those they are called on
_LABEL_METHODS = frozenset(
    {
        *("copy", "difference", "drop", "filter", "intersection", "select_dtypes"),
        *("sort_values", "to_list", "tolist", "unique"),
    }
)


# Methods and numpy functions that give a mask when used in a key
_MASK_METHODS = frozenset(
    {
        *("all", "any", "astype", "fillna", "isfinite", "isinf", "isnan", "isnat"),
        *("logical_and", "logical_not", "logical_or", "to_numpy"),
    }
)


def _selects_existing(key: ast.expr, frame: str) -> bool:
    """
    Whether `frame[key] = ...` or `frame.loc[:, key] = ...` certainly adds no
    columns, for a `key` that uses the frame.

    That is a selection of rows (see `_row_mask`), or of columns it has:
    `df.columns[1:]`, `df.select_dtypes("number").columns`, `[c for c in df
    if c != "a"]`, `df.columns != "a"`. A label made from its columns
    (`df.columns[0] + "_x"`) isn't one.
    """
    match key:
        case ast.Compare() | ast.UnaryOp(op=ast.Invert()):
            return _references_name(key, frame)
        case ast.BinOp(op=ast.BitAnd() | ast.BitOr() | ast.BitXor()):
            return _references_name(key, frame)
        case ast.Call(func=ast.Name(id="list" | "sorted" | "set"), args=[arg]):
            return _selects_existing(arg, frame)
        case ast.Call(func=ast.Attribute(value=value, attr=method)):
            if method in _MASK_PREDICATES or method in _MASK_METHODS:
                return _references_name(key, frame)
            return method in _LABEL_METHODS and _selects_existing(value, frame)
        case ast.Name(id=name):
            return name == frame
        case ast.Attribute(value=value, attr="columns" | "values"):
            return _selects_existing(value, frame)
        case ast.Subscript(value=value):
            # df.columns[:3], or a mask in a column: df[df["is_new"]]
            return _references_name(value, frame)
        case ast.ListComp(
            elt=ast.Name(id=name),
            generators=[ast.comprehension(target=ast.Name(id=target), iter=items)],
        ):
            return name == target and _selects_existing(items, frame)
    return False


# Methods giving a boolean mask, as in df[df["a"].isin([1, 2])]
_MASK_PREDICATES = frozenset(
    {
        "isin",
        "isna",
        "isnull",
        "notna",
        "notnull",
        "between",
        "duplicated",
        "contains",
        "startswith",
        "endswith",
        "match",
        "fullmatch",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
    }
)


def _str_predicate(
    method: str, args: list[ast.expr], keywords: list[ast.keyword]
) -> Callable[[str], bool] | None:
    """
    The predicate of `.str.startswith/endswith/contains(...)` on labels.

    Only literal arguments are understood; None for anything else.
    """
    options: dict[str, Any] = {}
    for keyword in keywords:
        if keyword.arg not in ("regex", "case") or not isinstance(
            keyword.value, ast.Constant
        ):
            return None
        options[keyword.arg] = keyword.value.value
    # contains takes one pattern; startswith/endswith also take a tuple
    if len(args) != 1 or not isinstance(
        args[0], ast.Constant if method == "contains" else (ast.Constant, ast.Tuple)
    ):
        return None
    patterns = _literal_strs(args[0])
    if patterns is None:
        return None
    match method, patterns, options:
        case "startswith", _, {}:
            prefixes = tuple(patterns)
            return lambda label: label.startswith(prefixes)
        case "endswith", _, {}:
            suffixes = tuple(patterns)
            return lambda label: label.endswith(suffixes)
        case "contains", [pattern], _:
            regex, case = options.get("regex", True), options.get("case", True)
            if regex not in (True, False) or case not in (True, False):
                return None
            if not regex:
                pattern = re.escape(pattern)
            try:
                compiled = re.compile(pattern, 0 if case else re.IGNORECASE)
            except re.error:
                return None
            return lambda label: compiled.search(label) is not None
    return None


def _selects_rows(key: ast.expr) -> bool:
    """
    Whether the row part of `df.loc[key, col]` certainly selects rows.

    That is a slice, a list or a boolean mask (a comparison, `~`, `&`, `|`,
    `^`). Any other key may be a scalar, and when the index is a MultiIndex,
    pandas first tries `(key, col)` as a single row label: `col` may then be
    a label of an index level rather than a column.
    """
    match key:
        case ast.Slice() | ast.List() | ast.Compare() | ast.UnaryOp(op=ast.Invert()):
            return True
        case ast.BinOp(op=ast.BitAnd() | ast.BitOr() | ast.BitXor()):
            return True
    return False


def _column_mask(mask: ast.expr, frame: str, columns: set[Label]) -> set[Label] | None:
    """
    The columns a boolean mask over `frame.columns` keeps.

    Understands comparisons with a label (`df.columns != "A"`, `== 0`),
    `df.columns.isin([...])`, `df.columns.str.startswith/endswith/contains`
    with literal arguments, and `~`, `&`, `|`, `^` of those. The `.str`
    methods are only evaluated when every label is a string: pandas gives NaN
    for other labels (which `.loc` rejects), or raises if none is a string.

    The mask is evaluated on the tracked columns, so if those are a
    superset of the real ones (e.g. after an if/else), so is the result.

    Returns:
        The kept columns, or None if the mask isn't understood.
    """

    def is_columns(expr: ast.expr) -> bool:
        match expr:
            case ast.Attribute(value=ast.Name(id=name), attr="columns"):
                return name == frame
        return False

    match mask:
        case ast.UnaryOp(op=ast.Invert(), operand=operand):
            kept = _column_mask(operand, frame, columns)
            return None if kept is None else columns - kept
        case ast.BinOp(
            left=left, op=ast.BitAnd() | ast.BitOr() | ast.BitXor(), right=right
        ):
            lhs = _column_mask(left, frame, columns)
            rhs = _column_mask(right, frame, columns)
            if lhs is None or rhs is None:
                return None
            match mask.op:
                case ast.BitAnd():
                    return lhs & rhs
                case ast.BitOr():
                    return lhs | rhs
            return lhs ^ rhs
        case ast.Compare(
            left=left, ops=[ast.Eq() | ast.NotEq() as op], comparators=[right]
        ):
            if is_columns(right):
                left, right = right, left
            label = literal_label(right)
            if not is_columns(left) or label is None:
                return None
            if isinstance(op, ast.Eq):
                return {c for c in columns if c == label}
            return {c for c in columns if c != label}
        case ast.Call(
            func=ast.Attribute(value=values, attr="isin"), args=[arg], keywords=[]
        ) if is_columns(values):
            labels = _literal_labels(arg)
            if labels is None:
                return None
            return columns & set(labels)
        case ast.Call(
            func=ast.Attribute(
                value=ast.Attribute(value=values, attr="str"), attr=method
            ),
            args=args,
            keywords=keywords,
        ) if is_columns(values):
            predicate = _str_predicate(method, args, keywords)
            if predicate is None:
                return None
            strs = {c for c in columns if isinstance(c, str)}
            if len(strs) != len(columns):
                return None
            return {c for c in strs if predicate(c)}
    return None
