"""Find the columns that code may add to a frame it reaches indirectly."""

import ast
from collections.abc import Iterator
from dataclasses import dataclass

from frame_check_core.analysis.frame_values import FRAME_METHODS
from frame_check_core.analysis.selections import _row_mask
from frame_check_core.analysis.syntax import _collect_target_names, _keyword
from frame_check_core.labels import Label, is_label, literal_label

# In-place frame methods that add no columns
_ADDS_NO_COLUMNS = frozenset(
    {
        *("bfill", "clip", "drop", "drop_duplicates", "dropna", "ffill", "fillna"),
        *("interpolate", "mask", "query", "replace", "rename_axis", "set_index"),
        *("sort_index", "sort_values", "where"),
    }
)

# Methods storing their arguments, which are then reached through the receiver
STORING_METHODS = frozenset(
    {
        *("add", "append", "appendleft", "extend", "insert", "put", "push"),
        *("register", "setdefault", "submit", "update"),
    }
)

# Builtins that pass on their arguments: `for i, d in enumerate([a, b])`
PASSING_BUILTINS = frozenset(
    {"dict", "enumerate", "iter", "list", "map", "reversed", "tuple", "zip"}
)

# Modules whose functions don't add columns to the frames passed to them
READING_MODULES = frozenset(
    {
        *("IPython", "altair", "bokeh", "builtins", "copy", "gc", "joblib", "json"),
        *("logging", "matplotlib", "mlflow", "numpy", "os", "pandas", "pickle"),
        *("plotly", "pprint", "pytest", "scipy", "seaborn", "sklearn"),
        *("statsmodels", "streamlit", "sys", "tabulate", "torch", "wandb"),
        *("warnings",),
    }
)


def column_writes(tree: ast.AST) -> Iterator[tuple[ast.expr, list[Label] | None]]:
    """
    The frames `tree` may add columns to, and the labels (None if unknown).

    That is the `x` of `x["a"] = 1`, `x.loc[:, "a"] = 1`, `x.insert(0, "a",
    1)`, `x.columns = [...]`, `x.rename(columns={...}, inplace=True)`, ...,
    whether or not it's a frame.
    """
    for node in ast.walk(tree):
        match node:
            case ast.Subscript(
                value=ast.Attribute(value=base, attr="loc" | "at"),
                slice=key,
                ctx=ast.Store(),
            ):
                if isinstance(key, ast.Tuple) and len(key.elts) == 2:
                    yield base, _written_labels(key.elts[1])
            case ast.Subscript(
                value=ast.Attribute(attr="iloc" | "iat"), ctx=ast.Store()
            ):
                pass
            case ast.Subscript(value=base, slice=key, ctx=ast.Store()):
                yield base, _written_labels(key)
            case ast.Assign(targets=targets, value=value):
                for target in targets:
                    if isinstance(target, ast.Attribute) and target.attr == "columns":
                        yield target.value, _written_labels(value)
            case ast.Call(func=ast.Name(id="setattr"), args=[base, name, _]):
                if isinstance(name, ast.Constant) and name.value == "columns":
                    yield base, None
            case ast.Call(func=ast.Attribute(attr="setitem"), args=[base, key, _]):
                yield base, _written_labels(key)
            case ast.Call(func=ast.Attribute(value=base, attr="__setitem__")):
                yield base, _written_labels(node.args[0]) if node.args else None
            case ast.Call(func=ast.Attribute(value=base, attr="insert")):
                column = (
                    node.args[1] if len(node.args) > 2 else _keyword(node, "column")
                )
                if column is not None:
                    # Not list.insert(0, x)
                    yield base, _written_labels(column)
            case ast.Call(func=ast.Attribute(value=base, attr=method)):
                inplace = _keyword(node, "inplace")
                if inplace is None or method in _ADDS_NO_COLUMNS:
                    continue
                if isinstance(inplace, ast.Constant) and inplace.value is False:
                    continue
                yield base, _renamed(node) if method == "rename" else None


def _written_labels(key: ast.expr) -> list[Label] | None:
    """The columns `x[key] = ...` may add, or None if unknown."""
    if isinstance(key, (ast.Constant, ast.Tuple)):
        # A tuple is the label of MultiIndex columns, or a position (arr[i, j])
        label = literal_label(key)
        return [] if label is None else [label]
    if isinstance(key, ast.List):
        labels = [literal_label(elt) for elt in key.elts]
        if all(is_label(label) for label in labels):
            return [label for label in labels if is_label(label)]
        return None
    return [] if _row_mask(key) else None


def _renamed(call: ast.Call) -> list[Label] | None:
    """The new names of `x.rename(columns={...}, inplace=True)`."""
    columns = _keyword(call, "columns")
    if columns is None:
        only_index = not call.args and _keyword(call, "axis") is None
        return [] if only_index and _keyword(call, "mapper") is None else None
    if not isinstance(columns, ast.Dict):
        return None
    labels = [literal_label(value) for value in columns.values]
    if all(is_label(label) for label in labels):
        return [label for label in labels if is_label(label)]
    return None


@dataclass(frozen=True, slots=True)
class IndirectWrites:
    """
    What a module does to objects it doesn't reach through the name they were
    assigned to, but as an argument, an item of a list, an attribute, ...

    Attributes:
        labels: The columns it may add to a frame, or None for any.
        any: Whether it changes any such object, like a dict.
    """

    labels: frozenset[Label] | None
    any: bool


def indirect_writes(tree: ast.AST) -> IndirectWrites:
    """
    Find the changes in `tree` that may be to a frame held by another name.

    `x["a"] = 1` is one unless `x` only ever holds new objects: frames made
    by pandas, whose changes are followed, or dicts and lists.
    """
    new = _new_objects(tree)
    labels: set[Label] | None = set()
    found = False
    for base, written in column_writes(tree):
        if _place(base) in new or _is_new(base):
            continue
        found = True
        if written is None:
            labels = None
        elif labels is not None:
            labels.update(written)
    if not found:
        found = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("update", "setdefault")
            and _place(node.func.value) not in new
            for node in ast.walk(tree)
        )
    return IndirectWrites(None if labels is None else frozenset(labels), found)


def _place(expr: ast.expr) -> str | None:
    """A name for `x`, or for the attribute `x` of any object (`.x`)."""
    match expr:
        case ast.Name(id=name):
            return name
        case ast.Attribute(attr=name):
            return f".{name}"
    return None


def _new_objects(tree: ast.AST) -> set[str]:
    """The names (and attributes, see `_place`) only bound to new objects."""
    new: set[str] = set()
    other: set[str] = set()

    def bind(target: ast.expr, value: ast.expr | None) -> None:
        place = _place(target)
        if place is None:
            _collect_target_names(target, other)
        elif value is not None and _is_new(value):
            new.add(place)
        else:
            other.add(place)

    for node in ast.walk(tree):
        match node:
            case ast.Assign(targets=targets, value=value):
                for target in targets:
                    bind(target, value)
            case (
                ast.AnnAssign(target=target, value=ast.expr() as value)
                | ast.NamedExpr(target=target, value=value)
            ):
                bind(target, value)
            case (
                ast.For(target=target)
                | ast.AsyncFor(target=target)
                | ast.comprehension(target=target)
                | ast.withitem(optional_vars=ast.expr() as target)
            ):
                bind(target, None)
            case ast.arg(arg=name):
                other.add(name)
    return new - other


def _is_new(value: ast.expr) -> bool:
    """Whether `value` is certainly not an object another name holds."""
    match value:
        case (
            ast.Constant()
            | ast.Dict()
            | ast.List()
            | ast.Set()
            | ast.ListComp()
            | ast.SetComp()
            | ast.DictComp()
            | ast.BinOp()
            | ast.Compare()
            | ast.JoinedStr()
        ):
            return True
        case ast.Call(func=ast.Name(id=name)):
            return name in (
                *("dict", "list", "set", "sorted", "defaultdict", "OrderedDict"),
                *("Counter", "DataFrame", "read_csv"),
            )
        case ast.Call(func=ast.Attribute(value=receiver, attr=method)):
            if isinstance(receiver, ast.Name) and receiver.id in ("pd", "np"):
                return True
            return method in FRAME_METHODS or method in (
                *("DataFrame", "defaultdict", "OrderedDict", "Counter"),
                *("read_csv", "sum", "mean", "to_dict", "to_numpy"),
            )
        case ast.Subscript(slice=key):
            return isinstance(key, ast.List) or _row_mask(key)
    return False


def module_functions(tree: ast.AST) -> set[str]:
    """The names of the functions, methods and classes defined in `tree`."""
    names: set[str] = set()
    for node in ast.walk(tree):
        match node:
            case (
                ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
            ):
                names.add(name)
            case ast.Assign(targets=targets, value=value) if any(
                isinstance(child, ast.Lambda) for child in ast.walk(value)
            ):
                for target in targets:
                    _collect_target_names(target, names)
            case ast.keyword(arg=str() as name, value=ast.Lambda()):
                # SimpleNamespace(add=lambda d: ...)
                names.add(name)
    return names


def held_values(expr: ast.expr) -> Iterator[ast.expr]:
    """
    The expressions whose value `expr` evaluates to or holds: the items of
    a list or dict, either side of `a if c else b`, ...
    """
    match expr:
        case ast.List(elts=elts) | ast.Tuple(elts=elts) | ast.Set(elts=elts):
            children = elts
        case ast.Dict(values=values) | ast.BoolOp(values=values):
            children = values
        case ast.IfExp(body=body, orelse=orelse):
            children = [body, orelse]
        case ast.Starred(value=value) | ast.NamedExpr(value=value):
            children = [value]
        case ast.Subscript(value=ast.List() | ast.Dict() | ast.Tuple() as value):
            children = [value]
        case ast.Call(func=ast.Name(id=name), args=args, keywords=keywords) if (
            name in PASSING_BUILTINS
        ):
            children = [*args, *(kw.value for kw in keywords)]
        case ast.Call(
            func=ast.Attribute(
                value=ast.List() | ast.Dict() | ast.Tuple() as value,
                attr="items" | "values",
            )
        ):
            children = [value]
        case _:
            yield expr
            return
    for child in children:
        yield from held_values(child)
