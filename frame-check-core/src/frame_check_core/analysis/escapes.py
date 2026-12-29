"""Find the columns that code may add to a frame it reaches indirectly."""

import ast
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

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


@dataclass(slots=True)
class ModuleScan:
    """
    What a module defines, binds and changes, found in a single walk of it.

    Attributes:
        functions: The names of its functions, methods and classes, and of
            what is assigned a lambda.
        writes: The nodes that may write columns (see `column_writes`).
        bindings: The nodes that bind names (see `_new_objects`).
        within: Which of `writes` each function contains, by its node id.
    """

    functions: set[str] = field(default_factory=set)
    writes: list[ast.AST] = field(default_factory=list)
    bindings: list[ast.AST] = field(default_factory=list)
    within: dict[int, slice] = field(default_factory=dict)


# Nodes without any node of interest in them
_LEAVES = frozenset(
    {ast.Name, ast.Constant, ast.Pass, ast.Import, ast.ImportFrom, ast.alias}
)
_BINDINGS = frozenset(
    {
        *(ast.Assign, ast.AnnAssign, ast.NamedExpr, ast.For, ast.AsyncFor),
        *(ast.comprehension, ast.withitem, ast.arg),
    }
)


def scan_module(tree: ast.AST) -> ModuleScan:
    """Walk `tree` once for what this module needs; see `ModuleScan`."""
    scan = ModuleScan()
    writes, bindings = scan.writes, scan.bindings
    lambdas = 0
    # Nodes to visit. A tuple marks the end of a node: what it is, and the
    # number of writes (functions) or lambdas (assignments) before it.
    pending: list[Any] = [tree]
    while pending:
        node = pending.pop()
        cls = type(node)
        if cls in _LEAVES:
            continue
        if cls is tuple:
            node, before = node
            if type(node) is not ast.Assign:
                scan.within[id(node)] = slice(before, len(writes))
            elif lambdas > before:
                for target in node.targets:
                    _collect_target_names(target, scan.functions)
            continue
        if cls is ast.Attribute:
            pending.append(node.value)
            continue
        if cls is ast.Call:
            writes.append(node)
            pending.append(node.func)
            pending += node.args
            pending += node.keywords
            continue
        if cls is ast.keyword:
            if type(node.value) is ast.Lambda and node.arg is not None:
                # SimpleNamespace(add=lambda d: ...)
                scan.functions.add(node.arg)
            pending.append(node.value)
            continue
        if cls is ast.Subscript:
            if type(node.ctx) is ast.Store:
                writes.append(node)
            pending.append(node.value)
            pending.append(node.slice)
            continue
        if cls in _BINDINGS:
            bindings.append(node)
            if cls is ast.Assign:
                writes.append(node)
                pending.append((node, lambdas))
        elif cls is ast.Lambda:
            lambdas += 1
        elif cls is ast.FunctionDef or cls is ast.AsyncFunctionDef:
            scan.functions.add(node.name)
            pending.append((node, len(writes)))
        elif cls is ast.ClassDef:
            scan.functions.add(node.name)
        for name in node._fields:
            value = getattr(node, name, None)
            if type(value) is list:
                pending += [item for item in value if isinstance(item, ast.AST)]
            elif isinstance(value, ast.AST):
                pending.append(value)
    return scan


def column_writes(
    nodes: Iterable[ast.AST],
) -> Iterator[tuple[ast.expr, list[Label] | None]]:
    """
    The frames `nodes` may add columns to, and the labels (None if unknown).

    That is the `x` of `x["a"] = 1`, `x.loc[:, "a"] = 1`, `x.insert(0, "a",
    1)`, `x.columns = [...]`, `x.rename(columns={...}, inplace=True)`, ...,
    whether or not it's a frame.
    """
    for node in nodes:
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


def indirect_writes(scan: ModuleScan) -> IndirectWrites:
    """
    Find the changes in a module that may be to a frame held by another name.

    `x["a"] = 1` is one unless `x` only ever holds new objects: frames made
    by pandas, whose changes are followed, or dicts and lists.
    """
    new = _new_objects(scan.bindings)
    labels: set[Label] | None = set()
    found = False
    for base, written in column_writes(scan.writes):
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
            for node in scan.writes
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


def _new_objects(bindings: list[ast.AST]) -> set[str]:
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

    for node in bindings:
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


_LITERALS = frozenset({ast.List, ast.Dict, ast.Tuple})

# The expressions that `held_values` looks into, besides some calls
_HOLDING = _LITERALS | {
    *(ast.Set, ast.BoolOp, ast.IfExp, ast.Starred, ast.NamedExpr, ast.Subscript)
}


def held_names(expr: ast.expr) -> list[str]:
    """The names whose values `expr` evaluates to or holds (see `held_values`)."""
    cls = type(expr)
    if cls is ast.Constant or cls is ast.Attribute:
        return []
    if isinstance(expr, ast.Name):
        return [expr.id]
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name):
            if func.id not in PASSING_BUILTINS:
                return []
        elif not isinstance(func, ast.Attribute) or type(func.value) not in _LITERALS:
            return []
    elif cls not in _HOLDING:
        return []
    return [value.id for value in held_values(expr) if isinstance(value, ast.Name)]


def held_values(expr: ast.expr) -> Iterator[ast.expr]:
    """
    The expressions whose value `expr` evaluates to or holds: the items of
    a list or dict, either side of `a if c else b`, ... Without constants.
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
    if set(map(type, children)) == {ast.Constant}:
        return  # Quicker for long lists of labels or data
    for child in children:
        cls = type(child)
        if cls is ast.Constant:
            continue
        if cls is ast.Name:
            yield child
        else:
            yield from held_values(child)
