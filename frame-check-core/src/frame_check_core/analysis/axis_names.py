"""How pandas methods treat the names of the index and the columns axis."""

import ast

from frame_check_core.handlers.models import Result

# Methods whose keys may name index levels as well as columns
_INDEX_KEY_METHODS = frozenset(
    {
        "groupby",
        "merge",
        "join",
        "sort_values",
        "query",
        "eval",
        "pivot_table",
        "value_counts",
    }
)


# Methods combining the frame with other frames passed as arguments
_COMBINING_METHODS = frozenset({"merge", "join", "combine_first"})


# Methods whose resulting frame has the receiver's index names (unless
# `ignore_index=True` renumbers the rows)
_INDEX_PRESERVING_METHODS = frozenset(
    {
        "abs",
        "add_prefix",
        "add_suffix",
        "assign",
        "astype",
        "bfill",
        "clip",
        "copy",
        "drop",
        "drop_duplicates",
        "dropna",
        "eval",
        "explode",
        "ffill",
        "fillna",
        "filter",
        "head",
        "nlargest",
        "nsmallest",
        "query",
        "rename",
        "replace",
        "round",
        "sample",
        "sort_index",
        "sort_values",
        "tail",
    }
)


# Methods that may give a frame a named index
_INDEX_CHANGING_METHODS = frozenset(
    {
        *("set_index", "rename_axis", "set_axis", "pivot", "pivot_table"),
        *("stack", "unstack"),
        # Indexed by the columns, named like the columns axis
        *("corr", "cov"),
    }
)


# Readers of formats that store the index with its names and restore it
_INDEX_RESTORING_READERS = frozenset(
    {"read_parquet", "read_feather", "read_hdf", "read_pickle", "read_orc"}
)


# Constructors whose data may be Series (or frames) carrying a named index
_DATA_CONSTRUCTORS = frozenset(
    {"DataFrame", "DataFrame.from_dict", "DataFrame.from_records"}
)


# In-place methods of `df.index` that may name it
_INDEX_NAMING_METHODS = frozenset({"rename", "set_names"})


# Builtins and numpy constructors returning plain sequences or arrays,
# which carry no index whatever their arguments
_INDEX_FREE_BUILTINS = frozenset({"list", "tuple", "range", "sorted", "set", "dict"})


_INDEX_FREE_NUMPY = frozenset(
    {"array", "asarray", "arange", "zeros", "ones", "full", "linspace", "empty"}
)


def _index_free(value: ast.expr) -> bool:
    """
    Whether a constructor data value certainly carries no index.

    Literals, displays, comprehensions and plain sequences have none, so the
    frame gets an unnamed default index. Any other value (a variable, a
    call) may be a Series with a named index, which pandas keeps:
    `pd.DataFrame({"a": s})` is indexed like `s`.
    """
    match value:
        case (
            ast.Constant()
            | ast.List()
            | ast.Tuple()
            | ast.Set()
            | ast.Dict()
            | ast.ListComp()
            | ast.SetComp()
            | ast.DictComp()
            | ast.GeneratorExp()
        ):
            return True
        case ast.UnaryOp(operand=operand):
            return _index_free(operand)
        case ast.BinOp(left=left, right=right):
            return _index_free(left) and _index_free(right)
        case ast.Call(func=ast.Name(id=name)):
            return name in _INDEX_FREE_BUILTINS
        case ast.Call(func=ast.Attribute(value=ast.Name(id="np" | "numpy"), attr=name)):
            return name in _INDEX_FREE_NUMPY
        case ast.Call(
            func=ast.Attribute(
                value=ast.Attribute(value=ast.Name(id="np" | "numpy"), attr="random")
            )
        ):
            return True
    return False


def _known_data(value: Result) -> bool:
    """`_index_free` for a resolved variable value (`data = {"a": [1]}`)."""
    match value:
        case str() | bool() | int() | None | list():
            return True
        case dict():
            return all(_known_data(v) for v in value.values())
    return False


# Methods that may give a frame a named or MultiIndex columns axis
_COLUMNS_AXIS_METHODS = frozenset(
    {
        "rename_axis",
        "set_axis",
        "reindex",
        "pivot",
        "pivot_table",
        "stack",
        "unstack",
        "transpose",
    }
)


def _columns_axis_root(target: ast.expr) -> str | None:
    """`df` for `df.columns.name` or `df.columns.names` (not `df.columns`)."""
    match target:
        case ast.Attribute(
            value=ast.Attribute(value=ast.Name(id=name), attr="columns"),
            attr="name" | "names",
        ):
            return name
    return None


def _unnamed_index(value: ast.expr) -> bool:
    """Whether an `index=` argument certainly has no name (a literal, range)."""
    match value:
        case ast.List() | ast.Tuple() | ast.Constant(value=None):
            return True
        case ast.Call(func=ast.Name(id="range")):
            return True
    return False


def _index_attribute_root(target: ast.expr) -> str | None:
    """`df` for targets like `df.index`, `df.index.name`, `df.index.names`."""
    while isinstance(target, ast.Attribute):
        if target.attr == "index" and isinstance(target.value, ast.Name):
            return target.value.id
        target = target.value
    return None


def _columns_target(target: ast.expr) -> bool:
    """Whether `target` is `df.columns`."""
    match target:
        case ast.Attribute(value=ast.Name(), attr="columns"):
            return True
    return False


def _indexer_target(target: ast.expr) -> bool:
    """Whether `target` is `df.loc[rows, cols]` or `df.at[row, col]`."""
    match target:
        case ast.Subscript(
            value=ast.Attribute(value=ast.Name(), attr="loc" | "at"),
            slice=ast.Tuple(elts=[_, _]),
        ):
            return True
    return False
