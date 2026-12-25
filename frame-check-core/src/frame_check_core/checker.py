"""
AST-based checker for validating DataFrame column operations.

This module provides the core `Checker` class that walks Python AST nodes
and validates DataFrame column accesses and assignments. It detects:

- DataFrame creation via pandas functions (e.g., `pd.read_csv()`, `pd.DataFrame()`)
- References to non-existent columns in read operations (e.g., `print(df['X'])`)
- References to non-existent columns in assignments (e.g., `df['C'] = df['X']`)
- References to undeclared DataFrames

The checker uses a `Tracker` to maintain the known state of each DataFrame's
columns and validates operations against this state.

Example:
    >>> import ast
    >>> from frame_check_core.checker import Checker, format_diagnostic
    >>>
    >>> code = '''
    ... import pandas as pd
    ... df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    ... df['C'] = df['A'] + df['B']
    ... '''
    >>>
    >>> checker = Checker()
    >>> checker.visit(ast.parse(code))
    >>> for diag in checker.diagnostics:
    ...     print(format_diagnostic(diag, "example.py"))
"""

import ast
import dataclasses
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from typing import Any, Self

from frame_check_core import diagnostic
from frame_check_core.attributes import may_be_column
from frame_check_core.call_binding import bind_arguments
from frame_check_core.diagnostic.region import CodeRegion
from frame_check_core.extractors import extract, extract_single_column_ref

# Ensure pandas and dataframe handlers are registered
from frame_check_core.handlers import groupby
from frame_check_core.handlers import pandas as _pandas  # noqa: F401
from frame_check_core.handlers.dataframe import (
    UNNAMED_INDEX,
    df_drop,
    drop_labels,
    reset_index_result,
    set_index_keys,
)
from frame_check_core.handlers.groupby import GroupBy, Indexed
from frame_check_core.handlers.models import (
    DF,
    PD,
    LoopLabels,
    Pending,
    Result,
    Unknown,
    get_result,
    parse_args,
)
from frame_check_core.labels import Label, is_label, literal_label
from frame_check_core.tracker import Relaxed, Strict, Tracker

# Marks a name that has no definition (None is a valid definition)
_MISSING: Any = object()

# Most quiet passes over the outermost loop body (see _visit_loop_body)
_LOOP_PASSES = 3

# The trackers, definitions and named-index flags of some names
type _State = tuple[
    dict[str, Tracker[Strict] | Tracker[Relaxed] | None],
    dict[str, Any],
    set[str],
    set[str],
]


def _same_state(a: _State, b: _State) -> bool:
    """Whether merging `b` into `a` can't change it (a cheap, partial check)."""
    if a[2] != b[2] or a[3] != b[3]:
        return False
    # Tracker ids of `a` by those of `b`: the same aliases in both
    pairs: dict[int, int] = {}
    for name, x in a[0].items():
        y = b[0][name]
        if x is None or y is None:
            if x is not y:
                return False
        elif (
            x.mode != y.mode
            or x.columns != y.columns
            or x.index != y.index
            or x.order != y.order
            or pairs.setdefault(id(y), id(x)) != id(x)
        ):
            return False
    if len(set(pairs.values())) != len(pairs):
        return False
    return all(value is b[1][name] for name, value in a[1].items())


def _irrefutable(pattern: ast.pattern) -> bool:
    """Whether `pattern` matches any subject (`_`, `name`, `_ as x`, `a | _`)."""
    match pattern:
        case ast.MatchAs(pattern=None):
            return True
        case ast.MatchAs(pattern=inner) if inner is not None:
            return _irrefutable(inner)
        case ast.MatchOr(patterns=alternatives):
            return any(_irrefutable(p) for p in alternatives)
    return False


def _state_signature(state: _State) -> tuple[object, ...]:
    """
    A summary of `state` that changes whenever a merge widens it.

    Merging only adds columns and drops trackers, definitions and known
    index names.
    """
    trackers, values, named, named_columns = state
    return (
        {
            name: (len(t.columns), t.index is None, t.order is None)
            for name, t in trackers.items()
            if t is not None
        },
        {name for name, value in values.items() if value is not _MISSING},
        named,
        named_columns,
    )


def format_diagnostic(
    diag: diagnostic.Diagnostic,
    file_path: Path | str = "<unknown>",
) -> str:
    """
    Format a diagnostic with file location prefix.

    Produces output in the standard compiler diagnostic format:
    `file:line:col: message`

    Args:
        diag: The diagnostic to format.
        file_path: Path to the source file (for display purposes).

    Returns:
        A formatted string with location prefix and diagnostic message.

    Example:
        >>> diag = ...  # Diagnostic at line 10, column 4
        >>> format_diagnostic(diag, "my_script.py")
        "my_script.py:10:4: Column 'X' does not exist..."
    """
    loc = diag.region.start
    return f"{file_path}:{loc.row}:{loc.col}: {diag.message}"


def _parameter_names(args: ast.arguments) -> set[str]:
    """Return the names of all parameters in a function signature."""
    names = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _function_locals(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> set[str]:
    """
    Return the names local to a function (excluding global/nonlocal ones).

    Only statements can bind names in a function body (walrus targets
    aside), so walking statement blocks is enough and much cheaper than
    visiting every expression node. A walrus rebinding an enclosing frame
    is then seen as a change to it, which stops tracking it afterwards.
    """
    local_names = _parameter_names(node.args)
    declared: set[str] = set()
    _collect_bound_names(node.body, local_names, declared)
    return local_names - declared


def _walrus_targets(node: ast.AST) -> set[str]:
    """The names bound by walrus operators (`(x := ...)`) inside `node`."""
    return {
        child.target.id for child in ast.walk(node) if isinstance(child, ast.NamedExpr)
    }


def _collect_bound_names(
    stmts: list[ast.stmt], names: set[str], declared: set[str]
) -> None:
    """Add the names bound by `stmts` (and nested blocks) to `names`."""
    for stmt in stmts:
        match stmt:
            case ast.Assign(targets=targets):
                for target in targets:
                    _collect_target_names(target, names)
            case ast.AugAssign(target=target) | ast.AnnAssign(target=target):
                _collect_target_names(target, names)
            case ast.For(target=target) | ast.AsyncFor(target=target):
                _collect_target_names(target, names)
                _collect_bound_names(stmt.body, names, declared)
                _collect_bound_names(stmt.orelse, names, declared)
            case ast.With(items=items) | ast.AsyncWith(items=items):
                for item in items:
                    if item.optional_vars is not None:
                        _collect_target_names(item.optional_vars, names)
                _collect_bound_names(stmt.body, names, declared)
            case ast.If(body=body, orelse=orelse) | ast.While(body=body, orelse=orelse):
                _collect_bound_names(body, names, declared)
                _collect_bound_names(orelse, names, declared)
            case ast.Try() | ast.TryStar():
                _collect_bound_names(stmt.body, names, declared)
                for handler in stmt.handlers:
                    if handler.name is not None:
                        names.add(handler.name)
                    _collect_bound_names(handler.body, names, declared)
                _collect_bound_names(stmt.orelse, names, declared)
                _collect_bound_names(stmt.finalbody, names, declared)
            case ast.Match(cases=cases):
                for case in cases:
                    names.update(
                        child.name
                        for child in ast.walk(case.pattern)
                        if isinstance(child, (ast.MatchAs, ast.MatchStar))
                        and child.name is not None
                    )
                    _collect_bound_names(case.body, names, declared)
            case (
                ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
            ):
                names.add(name)
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                names.update(a.asname or a.name.partition(".")[0] for a in aliases)
            case ast.Global(names=global_names) | ast.Nonlocal(names=global_names):
                declared.update(global_names)


def _collect_target_names(target: ast.expr, names: set[str]) -> None:
    """Add the names bound by an assignment target (`a`, `a, *b`, ...)."""
    match target:
        case ast.Name(id=name):
            names.add(name)
        case ast.Tuple(elts=elts) | ast.List(elts=elts):
            for elt in elts:
                _collect_target_names(elt, names)
        case ast.Starred(value=value):
            _collect_target_names(value, names)


@dataclass(slots=True)
class _CallBudget:
    """Shared across the call tree to bound branching recursion."""

    remaining: int = 1024


@dataclass(frozen=True, slots=True)
class _FrameSchema:
    """Immutable call boundary. Columns include every possible label.

    None in place of a schema means unknown. A union of alternative
    schemas is a partial result: only labels outside the union are errors.
    Order and index names survive only when the paths agree.
    """

    columns: frozenset[Label]
    named_index: bool
    named_columns: bool
    # The names of its index levels, if known exactly (see `_known_index`)
    index: tuple[Label | None, ...] | None = None
    order: tuple[Label, ...] | None = None


def _scope_nodes(body: list[ast.stmt]) -> Iterator[ast.AST]:
    """The nodes of a function body, not descending into nested scopes."""
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            stack.extend(ast.iter_child_nodes(node))


def _always_exits(stmts: list[ast.stmt]) -> bool:
    """
    Whether running `stmts` certainly ends in a `return` or a `raise`.

    That is, a function body ending with them never falls off its end
    (returning None). `with` blocks aren't followed: their context manager
    may suppress an exception (`contextlib.suppress`) and fall through.
    """
    if not stmts:
        return False
    match stmts[-1]:
        case ast.Return() | ast.Raise():
            return True
        case ast.If(body=body, orelse=orelse):
            return _always_exits(body) and _always_exits(orelse)
        case ast.Try(body=body, handlers=handlers):
            return _always_exits(body) and all(_always_exits(h.body) for h in handlers)
    return False


def _binding_counts(tree: ast.AST) -> tuple[dict[str, int], set[str]]:
    """
    How many times each name is bound (or declared global or nonlocal)
    anywhere in `tree`, and the names declared global or nonlocal.
    """
    counts: dict[str, int] = {}
    declared: set[str] = set()
    for node in ast.walk(tree):
        names: list[str] = []
        match node:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                names = [name]
            case ast.ClassDef(name=name):
                names = [name]
            case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                names = [name]
            case ast.arg(arg=name):
                names = [name]
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                names = [a.asname or a.name.partition(".")[0] for a in aliases]
            case ast.Global(names=global_names) | ast.Nonlocal(names=global_names):
                names = list(global_names)
                declared.update(global_names)
            case ast.ExceptHandler(name=str() as name):
                names = [name]
            case ast.MatchAs(name=str() as name) | ast.MatchStar(name=str() as name):
                names = [name]
            case ast.MatchMapping(rest=str() as name):
                names = [name]
        for name in names:
            counts[name] = counts.get(name, 0) + 1
    return counts, declared


def _merge_returns(returns: list[_FrameSchema | None]) -> _FrameSchema | None:
    """
    The frame a function returns, from the frames of its `return`s.

    Like the branches of an `if` (see `Checker._merge_states`), the frame
    has the union of the columns, and its axes may be named if they may be
    in any. Any unknown value makes the result unknown.
    """
    if not returns or None in returns:
        return None
    known = [r for r in returns if r is not None]
    indexes = {r.index for r in known}
    orders = {r.order for r in known}
    return _FrameSchema(
        frozenset().union(*(r.columns for r in known)),
        any(r.named_index for r in known),
        any(r.named_columns for r in known),
        indexes.pop() if len(indexes) == 1 else None,
        orders.pop() if len(orders) == 1 else None,
    )


def _constant_labels(elts: list[ast.expr]) -> list[Label] | None:
    """Return the values of a non-empty list of literal labels, else None."""
    values = []
    for elt in elts:
        if (label := literal_label(elt)) is None:
            return None
        values.append(label)
    return values or None


# Builtins that only read a collection passed to them (`len(cols)`)
_READING_BUILTINS = frozenset(
    {
        "len",
        "sorted",
        "list",
        "tuple",
        "set",
        "frozenset",
        "print",
        "enumerate",
        "zip",
        "reversed",
        "any",
        "all",
        "min",
        "max",
        "str",
        "repr",
    }
)

# Methods of a list or dict that don't change it (`cols.index("a")`)
_READING_METHODS = frozenset({"copy", "index", "count", "keys", "values", "items"})

# pandas methods taking labels, which neither keep nor change a list passed
# to them (`df.drop(columns=cols)`). Methods calling user code (apply, pipe,
# agg, ...) aren't included: the code may change the list.
_LABEL_METHODS = frozenset(
    {
        "drop",
        "sort_values",
        "sort_index",
        "drop_duplicates",
        "dropna",
        "duplicated",
        "nlargest",
        "nsmallest",
        "reindex",
        "filter",
        "groupby",
        "set_index",
        "reset_index",
        "melt",
        "pivot",
        "pivot_table",
        "value_counts",
        "explode",
        "merge",
        "join",
        "isin",
        "astype",
        "rename",
        "fillna",
        "stack",
        "unstack",
        "select_dtypes",
    }
)


@dataclass(slots=True)
class _NameUses:
    """
    How each name is bound and used anywhere in a module or function; see
    `_scan_names`.

    Attributes:
        bindings: How many times each name is bound (assignments, loop
            targets, parameters, imports, ...), in nested scopes too.
        escaped: Names used other than by reading them (see `_scan_names`):
            a list or dict they hold may be changed in place, or shared
            with another name or a function that may change it.
    """

    bindings: Counter[str] = dataclasses.field(default_factory=Counter)
    escaped: set[str] = dataclasses.field(default_factory=set)


# Node types `_scan_names` only walks through
_SCAN_PASSIVE = frozenset(
    {
        ast.Attribute,
        ast.keyword,
        ast.Load,
        ast.Store,
        ast.Del,
        ast.alias,
        ast.arguments,
        ast.Return,
        ast.Starred,
        ast.Dict,
        ast.JoinedStr,
        ast.Slice,
        ast.Module,
        ast.Await,
        ast.Lambda,
    }
)

# The child fields `_scan_names` walks, by node type (no `ctx`, `op`, `ops`)
_SCAN_FIELDS: dict[type, tuple[str, ...]] = {}


def _scan_names(tree: ast.AST) -> _NameUses:
    """
    Find how the names of `tree` are bound and used, for `_NameUses`.

    A list held by a name may change in place without the name being
    rebound: through the name (`cols.append("x")`, `cols[0] = "x"`, `cols
    += [...]`), or through another reference to the same object (`other =
    cols`, `f(cols)`, `{"k": cols}`, `return cols`, ...), possibly in a
    function that runs at any later point. Following every reference is
    out of reach, so this is syntactic and conservative: any use of a name
    other than a known read makes it escaped, wherever it is in the scope
    (nested scopes included).

    Reads are: a subscript key (`df[cols]`, `df.loc[:, cols]`) or the value
    of a subscript read (`cols[0]`), the iterable of a loop or
    comprehension, an argument of a reading builtin (`len`, `sorted`, ...)
    that the file doesn't rebind, of a pandas function (`pd.DataFrame(data,
    columns=cols)`) or of a label-taking pandas method (`df.drop(columns=
    cols)`), the receiver of a non-mutating method (`cols.index("a")`,
    `mapping.items()`), membership and equality tests, an operand of a
    binary operator or unpacking (`cols + ["x"]`, `[*cols]`, which copy),
    an f-string part, and truthiness tests (`if cols:`).
    """
    uses = _NameUses()
    bindings, escaped = uses.bindings, uses.escaped
    # pandas module aliases and names imported from pandas
    modules: set[str] = set()
    functions: set[str] = set()
    reads: set[int] = set()
    # Calls whose arguments are read if the function turns out to be a
    # reading builtin, a pandas function or a function of a pandas module
    calls: list[tuple[str, bool, list[ast.expr]]] = []
    loads: list[ast.Name] = []

    def read(*exprs: ast.expr) -> None:
        for expr in exprs:
            if type(expr) is ast.Starred:
                expr = expr.value
            if type(expr) is ast.Name:
                reads.add(id(expr))

    def bind(name: str) -> None:
        bindings[name] += 1

    def _scan_node(node: ast.AST) -> None:
        match node:
            case ast.Subscript(value=value, slice=key, ctx=ctx):
                read(key)
                if type(key) is ast.Tuple:
                    read(*key.elts)
                if type(ctx) is ast.Load:
                    read(value)
            case ast.Call(func=func, args=args, keywords=keywords):
                arguments = [*args, *(kw.value for kw in keywords)]
                match func:
                    case ast.Name(id=function):
                        calls.append((function, False, arguments))
                    case ast.Attribute(value=receiver, attr=method):
                        if method in _LABEL_METHODS:
                            read(*arguments)
                        if method in _READING_METHODS:
                            read(receiver)
                        if type(receiver) is ast.Name:
                            calls.append((receiver.id, True, arguments))
                # f(*cols) unpacks a copy
                read(*(arg for arg in args if type(arg) is ast.Starred))
            case (
                ast.For(iter=value)
                | ast.AsyncFor(iter=value)
                | ast.comprehension(iter=value)
                | ast.FormattedValue(value=value)
                | ast.Expr(value=value)
                | ast.UnaryOp(op=ast.Not(), operand=value)
                | ast.If(test=value)
                | ast.While(test=value)
                | ast.IfExp(test=value)
                | ast.Assert(test=value)
            ):
                read(value)
            case ast.Compare(left=left, ops=ops, comparators=comparators):
                for op, lhs, rhs in zip(ops, [left, *comparators], comparators):
                    if type(op) is ast.In or type(op) is ast.NotIn:
                        read(rhs)
                    elif isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)):
                        read(lhs, rhs)
            case ast.BinOp(left=left, right=right):
                read(left, right)
            case ast.List(elts=elts) | ast.Tuple(elts=elts) | ast.Set(elts=elts):
                read(*(elt for elt in elts if type(elt) is ast.Starred))
            case ast.Assign(targets=targets, value=value):
                if all(
                    type(t) is ast.Attribute and t.attr in ("columns", "index")
                    for t in targets
                ):
                    # df.columns = cols: pandas makes an Index of a copy
                    read(value)
                if len(targets) > 1:
                    # a = b = []: one list under two names
                    for target in targets:
                        _collect_target_names(target, escaped)
            case ast.NamedExpr(target=ast.Name(id=name)):
                # The value is also the expression's: `x = (cols := [...])`
                escaped.add(name)
            case ast.AugAssign(target=ast.Name(id=name)):
                # cols += [...] extends the list in place
                escaped.add(name)
            case (
                ast.arg(arg=name)
                | ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
                | ast.ExceptHandler(name=str(name))
                | ast.MatchAs(name=str(name))
                | ast.MatchStar(name=str(name))
                | ast.MatchMapping(rest=str(name))
            ):
                bind(name)
            case ast.Import(names=aliases):
                for alias in aliases:
                    bind(alias.asname or alias.name.partition(".")[0])
                    if alias.name == "pandas":
                        modules.add(alias.asname or alias.name)
            case ast.ImportFrom(names=aliases, module=module):
                for alias in aliases:
                    bind(alias.asname or alias.name)
                    if module == "pandas":
                        functions.add(alias.asname or alias.name)

    # A hand-written walk (each parent before its children, like ast.walk,
    # which is much slower)
    stack: list[ast.AST] = [tree]
    pop, push = stack.pop, stack.append
    while stack:
        node = pop()
        t = type(node)
        if t is ast.Name:
            assert isinstance(node, ast.Name)
            if type(node.ctx) is ast.Load:
                loads.append(node)
            else:
                bindings[node.id] += 1
            continue
        if t is ast.Constant:
            continue
        if t not in _SCAN_PASSIVE:
            _scan_node(node)
        fields = _SCAN_FIELDS.get(t)
        if fields is None:
            fields = _SCAN_FIELDS[t] = tuple(
                f for f in t._fields if f not in ("ctx", "op", "ops")
            )
        for name in fields:
            value = getattr(node, name, None)
            if type(value) is list:
                for item in value:
                    if isinstance(item, ast.AST):
                        push(item)
            elif isinstance(value, ast.AST):
                push(value)
    for function, is_module, arguments in calls:
        if is_module:
            if function in modules:
                read(*arguments)
        elif function in functions or (
            function in _READING_BUILTINS and bindings[function] == 0
        ):
            read(*arguments)
    escaped.update(name.id for name in loads if id(name) not in reads)
    return uses


# Statements and expressions in a loop body that may skip what follows for
# some iterations, stop the loop, or run code later
_SKIPPING_NODES = (
    ast.Break,
    ast.Continue,
    ast.Return,
    ast.Raise,
    ast.Try,
    ast.TryStar,
    ast.With,
    ast.AsyncWith,
    ast.Yield,
    ast.YieldFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.Global,
    ast.Nonlocal,
)


def _mentions(node: ast.AST, names: set[str], frames: Iterable[str]) -> bool:
    """
    Whether `node` uses one of `names`, other than as the key of a column
    read on one of `frames` (`df[c]`, see `_reads_every_label`).
    """
    keys = {
        id(child.slice)
        for child in ast.walk(node)
        if isinstance(child, ast.Subscript)
        and isinstance(child.value, ast.Name)
        and child.value.id in frames
    }
    return any(
        isinstance(child, ast.Name) and child.id in names and id(child) not in keys
        for child in ast.walk(node)
    )


def _reads_every_label(
    nodes: list[ast.stmt] | list[ast.expr], targets: set[str], frames: Iterable[str]
) -> bool:
    """
    Whether a loop body (or comprehension element) reads `df[c]` with every
    label its targets `c` take, whenever the read is reached in the code
    shape alone.

    It isn't if a condition depends on a target, directly or through a
    name assigned from it (`if c in df:`, `ok = c in df; if ok:`,
    `mapping[c] and df[c]`), or a nested loop iterates over something
    depending on it, so the read may be skipped for some labels. Nor if
    the body may stop early or skip a part (`break`, `continue`, `return`,
    `raise`, `try`, `with`, `yield`), runs code later (functions, lambdas)
    or rebinds a target.

    A condition reading `df[c]` itself (`if df[c].sum() > 0:`) doesn't
    count when `df` is the only frame read with the targets: the condition
    raises for a label `df` lacks, before any read it guards.
    """
    # The frames read with a target as key, in any form (df[c], df.loc[:,
    # c], df.assign(...)[c])
    read_frames: set[str | None] = set()
    for node in nodes:
        for child in ast.walk(node):
            if isinstance(child, ast.Subscript) and _references_any(
                child.slice, targets
            ):
                root = child.value
                while isinstance(root, (ast.Attribute, ast.Call, ast.Subscript)):
                    root = root.func if isinstance(root, ast.Call) else root.value
                read_frames.add(root.id if isinstance(root, ast.Name) else None)
    frame = next(iter(read_frames)) if len(read_frames) == 1 else None
    frames = {frame} if frame is not None and frame in frames else set()
    tainted = set(targets)
    assignments: list[tuple[list[ast.expr], ast.expr]] = []
    tests: list[ast.AST] = []
    for node in nodes:
        for child in ast.walk(node):
            if isinstance(child, _SKIPPING_NODES):
                return False
            match child:
                case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name in targets:
                    return False
                case ast.Assign(targets=assigned, value=value):
                    assignments.append((assigned, value))
                case (
                    ast.AugAssign(target=target, value=value)
                    | ast.AnnAssign(target=target, value=ast.expr() as value)
                ):
                    assignments.append(([target], value))
                case ast.NamedExpr(target=target, value=value):
                    assignments.append(([target], value))
                case (
                    ast.For(target=target, iter=iterable)
                    | ast.AsyncFor(target=target, iter=iterable)
                ):
                    assignments.append(([target], iterable))
                    tests.append(iterable)
                case (
                    ast.If(test=test)
                    | ast.While(test=test)
                    | ast.IfExp(test=test)
                    | ast.Assert(test=test)
                ):
                    tests.append(test)
                case ast.BoolOp() | ast.GeneratorExp():
                    tests.append(child)
                case ast.Match(subject=subject, cases=cases):
                    tests.append(subject)
                    tests.extend(case.guard for case in cases if case.guard)
                case ast.comprehension(target=target, iter=iterable, ifs=ifs):
                    assignments.append(([target], iterable))
                    tests.append(iterable)
                    tests.extend(ifs)
    # Names assigned from a target, in any order (a loop body repeats)
    changed = True
    while changed:
        changed = False
        for assigned, value in assignments:
            if _mentions(value, tainted, frames):
                names: set[str] = set()
                for target in assigned:
                    # x[c] = ..., x.a = ...: x itself depends on c now
                    while isinstance(target, (ast.Subscript, ast.Attribute)):
                        target = target.value
                    _collect_target_names(target, names)
                if not names <= tainted:
                    tainted |= names
                    changed = True
    return not any(_mentions(test, tainted, frames) for test in tests)


def _root_name(expr: ast.expr) -> str | None:
    """Return the name a frame expression starts from (`df` in `df[...].a()`)."""
    while True:
        match expr:
            case (
                ast.Call(func=ast.Attribute(value=inner))
                | ast.Subscript(value=inner)
                | ast.NamedExpr(value=inner)
            ):
                expr = inner
            case ast.Call(func=ast.Name(id=name)):
                # DataFrame(...) with a name imported from pandas
                return name
            case ast.Name(id=name):
                return name
            case _:
                return None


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


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    """The value of keyword argument `name` of `call`, if passed."""
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _full_slice(expr: ast.expr) -> bool:
    """Whether `expr` is a bare `:` slice."""
    match expr:
        case ast.Slice(lower=None, upper=None, step=None):
            return True
    return False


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


def _scalar(expr: ast.expr) -> bool:
    """Whether `expr` is a scalar literal (`2`, `-1.5`, `"x"`, `True`)."""
    match expr:
        case ast.UnaryOp(op=ast.USub() | ast.UAdd(), operand=operand):
            return isinstance(operand, ast.Constant) and type(operand.value) in (
                int,
                float,
            )
        case ast.Constant(value=value):
            return type(value) in (bool, int, float, str)
    return False


def _operands(expr: ast.expr) -> list[ast.expr] | None:
    """
    The operands of an element-wise operation on frames (`df * 2`, `-df`,
    `df > 0`), or None if `expr` isn't one.

    Matrix products, string formatting (`"%s" % df`), identity and
    membership tests (`df is x`, `"a" in df`) and chained comparisons
    (`0 < df < 1`, which raises) are not element-wise.
    """
    match expr:
        case ast.UnaryOp(operand=operand) if not isinstance(expr.op, ast.Not):
            return [operand]
        case ast.BinOp(left=ast.Constant(value=str()), op=ast.Mod()):
            return None
        case ast.BinOp(left=left, right=right) if not isinstance(expr.op, ast.MatMult):
            return [left, right]
        case ast.Compare(left=left, ops=[op], comparators=[right]) if isinstance(
            op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
        ):
            return [left, right]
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


def _may_be_itself(expr: ast.expr, name: str) -> bool:
    """Whether `expr` may evaluate to the object `name` holds (`df if c else x`)."""
    match expr:
        case ast.Name(id=other):
            return other == name
        case ast.IfExp(body=body, orelse=orelse):
            return _may_be_itself(body, name) or _may_be_itself(orelse, name)
    return False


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


def _literal_strs(expr: ast.expr) -> list[str] | None:
    """The strings of a literal string, or of a list/tuple/set of them."""
    match expr:
        case ast.Constant(value=str(value)):
            return [value]
        case ast.List(elts=elts) | ast.Tuple(elts=elts) | ast.Set(elts=elts):
            values = [
                e.value
                for e in elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
            if len(values) == len(elts):
                return values
    return None


def _literal_labels(expr: ast.expr) -> list[Label] | None:
    """The labels of a literal list/tuple/set of labels (`[0, "A"]`)."""
    match expr:
        case ast.List(elts=elts) | ast.Tuple(elts=elts) | ast.Set(elts=elts):
            values = [label for e in elts if (label := literal_label(e)) is not None]
            if len(values) == len(elts):
                return values
    return None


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


def _not(condition: Callable[[], bool]) -> bool:
    return not condition()


def _label_like(value: Result) -> bool:
    """Whether a definition may be used as labels (a label, list or dict)."""
    return is_label(value) or isinstance(value, (list, dict, Pending))


def _references_any(node: ast.AST, names: set[str]) -> bool:
    """Check whether any of `names` is used anywhere inside `node`."""
    return any(
        isinstance(child, ast.Name) and child.id in names for child in ast.walk(node)
    )


def _references_name(node: ast.AST, name: str) -> bool:
    """Check whether `name` is used anywhere inside `node`."""
    return any(
        isinstance(child, ast.Name) and child.id == name for child in ast.walk(node)
    )


# Exceptions whose handlers catch an AttributeError
_ATTRIBUTE_ERROR_CATCHERS = frozenset({"AttributeError", "Exception", "BaseException"})


def _catches_attribute_error(expr: ast.expr | None) -> bool:
    """
    Whether a handler type or context manager may catch an AttributeError:
    `except (AttributeError, KeyError)`, bare `except:`,
    `pytest.raises(AttributeError)`, `suppress(Exception)`.
    """
    if expr is None:
        return True
    return any(
        (isinstance(child, ast.Name) and child.id in _ATTRIBUTE_ERROR_CATCHERS)
        or (
            isinstance(child, ast.Attribute) and child.attr in _ATTRIBUTE_ERROR_CATCHERS
        )
        for child in ast.walk(expr)
    )


def _registers_extension(expr: ast.expr) -> bool:
    """
    Whether `expr` is (a call of) an extension registration function, e.g.
    `pd.api.extensions.register_dataframe_accessor` or pandas_flavor's
    `register_dataframe_method`.
    """
    if isinstance(expr, ast.Call):
        expr = expr.func
    match expr:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name.startswith("register_")
    return False


def _dynamic_attributes(tree: ast.AST) -> set[str]:
    """
    Names that may be attributes of a frame without being columns or pandas
    attributes, so `df.<name>` mustn't be reported as a missing column.

    That is attributes the code sets (`df.meta = ...`, `setattr(df, "meta",
    ...)`), tests for (`hasattr(df, "meta")`, `getattr(df, "meta", None)`),
    registers as extensions (`@register_dataframe_accessor("geo")`), or reads
    where an AttributeError may be caught (`try: df.meta` / `except
    AttributeError`, `with pytest.raises(AttributeError): df.meta`).
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        match node:
            case ast.Attribute(attr=attr, ctx=ast.Store() | ast.Del()):
                names.add(attr)
            case ast.Call(
                func=ast.Name(id="setattr" | "getattr" | "hasattr" | "delattr")
                | ast.Attribute(attr="__setattr__" | "__getattribute__"),
                args=[_, ast.Constant(value=str(attr)), *_],
            ):
                names.add(attr)
            case ast.Call(args=args) if _registers_extension(node):
                names.update(
                    arg.value
                    for arg in args
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                )
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() if any(
                _registers_extension(d) for d in node.decorator_list
            ):
                # pandas_flavor: @register_dataframe_method def method(df): ...
                names.add(node.name)
            case ast.Try() | ast.TryStar() if any(
                _catches_attribute_error(h.type) for h in node.handlers
            ):
                names.update(_attribute_names(node.body))
            case ast.With() | ast.AsyncWith() if any(
                _catches_attribute_error(item.context_expr) for item in node.items
            ):
                names.update(_attribute_names(node.body))
    return names


def _attribute_names(body: list[ast.stmt]) -> set[str]:
    """The attribute names read anywhere in `body`."""
    return {
        child.attr
        for stmt in body
        for child in ast.walk(stmt)
        if isinstance(child, ast.Attribute)
    }


class Checker(ast.NodeVisitor):
    """
    AST visitor that validates DataFrame column operations.

    Walks the AST and checks that all column references point to columns
    that exist (or will exist) on their respective DataFrames. Collects
    diagnostics for any invalid operations found.

    Attributes:
        diagnostics: List of diagnostics collected during AST traversal.
        dfs: Mapping of DataFrame variable names to their column trackers.
        pandas_aliases: Set of aliases used for pandas (e.g., {'pd', 'pandas'}).
        definitions: Mapping of variable names to their resolved values.

    Example:
        >>> import ast
        >>> checker = Checker()
        >>> checker.visit(ast.parse("import pandas as pd\\ndf = pd.DataFrame({'A': [1]})"))
        >>> 'df' in checker.dfs
        True
    """

    def __init__(self) -> None:
        """
        Initialize the checker with empty state.

        Creates empty diagnostics list, DataFrame trackers, and import
        tracking. DataFrames are discovered dynamically by analyzing
        pandas function calls like `pd.read_csv()` or `pd.DataFrame()`.
        """
        self._dispatch: dict[type[ast.AST], Callable[[Checker, ast.AST], None]] = {}
        # Subscript and attribute nodes not to check as column reads (already
        # checked in an assignment, deleted columns, called methods)
        self._skip_subscripts: set[int] = set()
        # The reads done by `df["a"] += 1`, by the id of their target
        self._augmented_reads: dict[int, ast.Subscript] = {}
        # Names `df.<name>` may read without being a column (see
        # _dynamic_attributes). Share the lazy scan with helper scopes.
        self._dynamic_attributes: Callable[[], set[str]] = set
        # _eval_frame results by node id, so each expression's diagnostics
        # are reported once however many code paths evaluate it
        self._frames: dict[int, tuple[str, set[Label]] | None] = {}
        # _eval_grouped results by node id
        self._grouped: dict[int, tuple[str, str, GroupBy | Indexed] | None] = {}
        # Method calls already run through a handler (see visit_Call)
        self._evaluated_calls: set[int] = set()
        self.diagnostics: list[diagnostic.Diagnostic] = []
        self.dfs: dict[str, Tracker[Strict] | Tracker[Relaxed]] = {}
        self.pandas_aliases: set[str] = set()
        # Frames whose index may carry names (see _index_may_be_named)
        self._named_index: set[str] = set()
        # Frames whose columns axis may be named or a MultiIndex
        # (see _columns_may_be_named)
        self._named_columns: set[str] = set()
        # Names imported from pandas: local name -> pandas name
        # (`from pandas import DataFrame, read_csv as rc`)
        self.pandas_names: dict[str, str] = {}
        self.definitions: dict[str, Result] = {}
        # Every name bound anywhere (loop targets, parameters, imports, ...)
        self._bound: set[str] = set()
        # Enclosing-scope frames whose diagnostics are suppressed (see _report)
        self._quiet: set[str] = set()
        # Depth of enclosing try/with blocks, where a `raise` may be caught
        # (try handlers, pytest.raises, contextlib.suppress) and continue
        self._may_be_caught = 0
        # Depth of enclosing loops (see _visit_loop_body)
        self._loop_depth = 0
        # For each enclosing try body: the names it mentions, and the states
        # they reached so far, which its handlers may start from (see
        # visit_Try)
        self._try_states: list[tuple[set[str], list[_State]]] = []
        # Targets of the walrus operators visited so far, in order
        self._walrus_bound: list[str] = []
        # Functions defined in this module whose returned frame is known, by
        # the name they are bound to in the current scope (see
        # _visit_function)
        self._functions: dict[str, _FrameSchema] = {}
        self._helpers: dict[str, ast.FunctionDef] = {}
        # Pure, single-frame transformations can reuse a summary across
        # expressions. The per-expression cache also covers impure calls.
        self._summaries: dict[tuple[ast.FunctionDef, _FrameSchema], _FrameSchema] = {}
        self._eligible: dict[ast.FunctionDef, bool] = {}
        self._active: tuple[ast.FunctionDef, ...] = ()
        self._budget = _CallBudget()
        self._calls: dict[int, _FrameSchema | None] = {}
        self._call_alias: dict[int, str] = {}
        self._inputs: set[str] = set()
        self._effects: list[dict[str, _FrameSchema | None]] = []
        self._returned_aliases: list[str | None] = []
        # The frames returned so far by the function being visited (None
        # for an unknown value), or None outside a function whose result
        # is inferred
        self._returns: list[_FrameSchema | None] | None = None
        # Ids of the statements directly in the current module or function
        # body (not in a nested block), whose definitions always run
        self._direct: set[int] = set()
        # The module visited, and the names bound once in it and declared
        # global or nonlocal in it (see _module_names)
        self._module: ast.Module | None = None
        self._module_name_sets: tuple[set[str], set[str]] | None = None
        # The enclosing module and function scopes, innermost last, with
        # their local names (None for the module: every name)
        self._scopes: list[tuple[ast.AST, set[str] | None]] = []
        # How the names of a scope are used, by scope node id (see
        # _name_uses)
        self._uses: dict[int, _NameUses] = {}
        # Names declared global or nonlocal so far (see visit_Global)
        self._declared: set[str] = set()
        # The labels of the outermost loop during its quiet passes, if its
        # reads are checked (see _widen_for_loop)
        self._widened_labels: LoopLabels | None = None

    @classmethod
    def check(cls, code: str | Path | ast.Module) -> Self:
        """
        Check the given code for DataFrame column access issues.

        This is the main entry point for the Checker. Parses the provided
        code, analyzes it for potential column access errors in pandas
        DataFrames, and generates diagnostics.

        Args:
            code: The code to check. Can be a string of Python code,
                a file path to a Python file or a AST module object.

        Returns:
            An instance of Checker with the analysis completed and
            diagnostics generated.

        Example:
            >>> checker = Checker.check("import pandas as pd\\ndf = pd.DataFrame({'A': [1]})")
            >>> len(checker.dfs)
            1
        """
        checker = cls()
        if isinstance(code, Path):
            source = code.read_text()
            tree = ast.parse(source, filename=str(code))
        elif isinstance(code, ast.Module):
            tree = code
        else:
            tree = ast.parse(code)
        checker.visit(tree)
        return checker

    def visit(self, node: ast.AST) -> None:
        """
        Dispatch to the `visit_<NodeType>` method, caching the lookup per class.

        `ast.NodeVisitor.visit` builds the method name and resolves it with
        `getattr` for every node; caching by node class avoids that work.
        """
        cls = node.__class__
        try:
            visitor = self._dispatch[cls]
        except KeyError:
            visitor = getattr(
                type(self), "visit_" + cls.__name__, type(self).generic_visit
            )
            self._dispatch[cls] = visitor
        if self._try_states:
            self._visit_in_try(visitor, node)
        else:
            visitor(self, node)

    def _visit_in_try(
        self, visitor: Callable[["Checker", ast.AST], None], node: ast.AST
    ) -> None:
        """
        Visit `node` inside a try block, recording the state after statements.

        An exception may interrupt the block after any statement, so a
        handler may see the state at any of these points (see `visit_Try`).
        A function body runs later, in its own scope, so its statements
        aren't points of the block.
        """
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            saved, self._try_states = self._try_states, []
            try:
                visitor(self, node)
            finally:
                self._try_states = saved
        else:
            visitor(self, node)
        if isinstance(node, ast.stmt):
            for names, states in self._try_states:
                self._add_try_state(names, states)

    def _add_try_state(self, names: set[str], states: list[_State]) -> None:
        """
        Append a copy of the current state of `names`, unless unchanged.

        Aliases (names sharing a tracker) share the copy.
        """
        trackers, values, named, named_columns = self._save_state(names)
        copies: dict[int, Tracker[Strict] | Tracker[Relaxed]] = {}
        for name, tracker in trackers.items():
            if tracker is not None:
                if (copy := copies.get(id(tracker))) is None:
                    copy = copies[id(tracker)] = tracker.copy()
                trackers[name] = copy
        state: _State = (trackers, values, named, named_columns)
        if not states or not _same_state(states[-1], state):
            states.append(state)

    def generic_visit(self, node: ast.AST) -> None:
        """
        Visit all child nodes.

        Same as `ast.NodeVisitor.generic_visit`, without its `iter_fields`
        generator, which is the single largest cost of a check.
        """
        visit = self.visit
        # These common nodes have fixed children. Avoid visiting context
        # and operator tokens, which cannot contain column reads.
        if isinstance(node, ast.Attribute):
            visit(node.value)
            return
        if isinstance(node, ast.Call):
            # A method name is never a column read. Walk its receiver
            # directly, preserving the mutation check in visit_Attribute.
            if isinstance(node.func, ast.Attribute):
                self._forget_mutated(node.func.value)
                visit(node.func.value)
            else:
                visit(node.func)
            for arg in node.args:
                visit(arg)
            for keyword in node.keywords:
                visit(keyword.value)
            return
        if isinstance(node, ast.Assign):
            for target in node.targets:
                visit(target)
            visit(node.value)
            return
        if isinstance(node, ast.BinOp):
            visit(node.left)
            visit(node.right)
            return
        if isinstance(node, ast.Subscript):
            visit(node.value)
            visit(node.slice)
            return
        for field in node._fields:
            value = getattr(node, field, None)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        visit(item)
            elif isinstance(value, ast.AST):
                visit(value)

    def _skip_leaf(self, node: ast.AST) -> None:
        """Leaf nodes can't contain column references, so don't descend."""

    # `ast.NodeVisitor.visit_Constant` runs deprecation shims on every
    # constant.
    visit_Constant = _skip_leaf

    def visit_Module(self, node: ast.Module) -> None:
        """
        Visit a module, whose top-level definitions always run. Defer the
        attribute scan until an ambiguous attribute needs checking. Its scope is the outermost
        (see `_name_uses`).
        """
        self._direct = {id(stmt) for stmt in node.body}
        self._module = node
        self._module_name_sets = None
        self._dynamic_attributes = cache(partial(_dynamic_attributes, node))
        self._scopes, self._uses = [(node, None)], {}
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global | ast.Nonlocal) -> None:
        """
        A name declared global or nonlocal may be rebound by any call to the
        function: its value is unknown from now on, in every scope (see
        `_visit_scope`, `_assign_name`). Before the function is defined, it
        can't have been called.
        """
        self._declared.update(node.names)
        for name in node.names:
            self.definitions.pop(name, None)

    visit_Nonlocal = visit_Global

    def _scope_of(self, name: str) -> ast.AST | None:
        """The innermost enclosing module or function scope `name` is local to."""
        for node, local_names in reversed(self._scopes):
            if local_names is None or name in local_names:
                return node
        return None

    def _name_uses(self, scope: ast.AST | None) -> _NameUses | None:
        """
        How the names of `scope` (see `_scope_of`) are bound and used (see
        `_scan_names`), or None outside a module.

        A local name of a function can only be used in it, so only the
        function is scanned. Scans are done when first needed, since they
        walk the whole scope: only for names holding labels or collections
        of them, when they are used (see `Pending`).
        """
        if scope is None:
            return None
        uses = self._uses.get(id(scope))
        if uses is None:
            uses = self._uses[id(scope)] = _scan_names(scope)
        return uses

    def _definition(self, name: str) -> Result:
        """The definition of `name` (None if it has none), resolved (see `Pending`)."""
        value = self.definitions.get(name)
        if isinstance(value, Pending):
            value = value.resolve()
        return value

    def _bound_once(self, name: str, scope: ast.AST | None) -> bool:
        """Whether `name` is bound at most once in `scope` (and isn't global)."""
        uses = self._name_uses(scope)
        return (
            uses is not None and uses.bindings[name] <= 1 and name not in self._declared
        )

    def _escaped(self, name: str, scope: ast.AST | None) -> bool:
        """Whether a list held by `name` may change in place; see `_scan_names`."""
        uses = self._name_uses(scope)
        return uses is None or name in uses.escaped or name in self._declared

    def visit_Name(self, node: ast.Name) -> None:
        """Record bound names; don't descend into the `ctx` child."""
        if type(node.ctx) is ast.Store:
            self._bound.add(node.id)
            self._functions.pop(node.id, None)
        elif type(node.ctx) is ast.Del:
            self._functions.pop(node.id, None)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """A class rebinds its name; its methods aren't inferred."""
        self._functions.pop(node.name, None)
        self.generic_visit(node)

    def _call_helper(self, call: ast.Call) -> _FrameSchema | None:
        """Analyze a local helper once per expression in this invocation."""
        key = id(call)
        if key in self._calls:
            return self._calls[key]
        receiver: ast.expr | None = None
        match call:
            case ast.Call(func=ast.Name(id=name)):
                pass
            case ast.Call(
                func=ast.Attribute(value=receiver, attr="pipe"),
                args=[ast.Name(id=name), *_],
            ):
                pass
            case _:
                return None
        fn = self._helpers.get(name)
        if fn is None or name not in self._module_names()[0]:
            return None
        if fn not in self._eligible:
            self._eligible[fn] = not any(
                isinstance(n, (ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal))
                or isinstance(n, (ast.Try, ast.TryStar))
                and n.finalbody
                for n in _scope_nodes(fn.body)
            )
        if not self._eligible[fn]:
            return None
        self._calls[key] = None
        args = bind_arguments(fn, call, receiver)
        if args is None:
            return None
        frames = {}
        sources = {}
        for param, arg in args.items():
            if not self._is_frame_root(_root_name(arg)):
                continue
            if (frame := self._eval_frame(arg)) is None:
                continue
            source = (
                arg.id if isinstance(arg, ast.Name) else self._call_alias.get(id(arg))
            )
            if source in self._quiet:
                return None
            if source is not None and source in self.dfs:
                sources[param] = source
            frames[param] = _FrameSchema(
                frozenset(frame[1]),
                self._index_may_be_named(arg),
                self._columns_may_be_named(arg),
                self._known_index(arg),
                self._column_order(arg, frame[1]),
            )
        if (
            not frames
            or any(source not in self.dfs for source in sources.values())
            or (receiver is not None and next(iter(args)) not in frames)
        ):
            return None
        cache_key = None
        if len(args) == 1 and len(fn.body) == 1 and isinstance(fn.body[0], ast.Return):
            cache_key = (fn, next(iter(frames.values())))
            if cache_key in self._summaries:
                self._calls[key] = self._summaries[cache_key]
                return self._calls[key]
        if fn in self._active or len(self._active) >= 12 or self._budget.remaining <= 0:
            # Unknown effects: don't keep stale columns on escaping arguments.
            for source in sources.values():
                self._untrack(source)
            return None

        self._budget.remaining -= 1
        child = self._helper_scope(fn, args, frames, sources)
        for stmt in fn.body:
            child.visit(stmt)
            if isinstance(stmt, (ast.Return, ast.Raise)):
                break
        for diag in child.diagnostics:
            if diag not in self.diagnostics:
                self.diagnostics.append(diag)
        exits = _always_exits(fn.body)
        if not exits:
            child._record_exit(None)
        self._apply_effects(child, sources)
        result = _merge_returns(child._returns) if exits and child._returns else None
        if result is not None and child._returned_aliases:
            aliases = set(child._returned_aliases)
            if len(aliases) == 1 and (anchor_name := aliases.pop()) is not None:
                self._call_alias[key] = sources[anchor_name[1:]]
            elif len(aliases) > 1:
                # A subsequent write through the result may change any of
                # these inputs. Do not retain potentially stale aliases.
                for anchor in aliases:
                    if anchor is not None:
                        self._untrack(sources[anchor[1:]])
        # Cache only receiver-method chains with no external references.
        # Calls into other helpers may mutate inputs or depend on scope.
        if (
            cache_key is not None
            and result is not None
            and not child.diagnostics
            and key not in self._call_alias
            and isinstance(fn.body[0], ast.Return)
            and not isinstance(fn.body[0].value, ast.Name)
            and all(
                (not isinstance(n, ast.Name) or n.id in frames)
                and (
                    not isinstance(n, ast.Call)
                    or isinstance(n.func, ast.Attribute)
                    and n.func.attr in _INDEX_PRESERVING_METHODS
                )
                for n in ast.walk(fn.body[0])
            )
        ):
            self._summaries[cache_key] = result
        self._calls[key] = result
        return result

    def _helper_scope(
        self,
        fn: ast.FunctionDef,
        args: dict[str, ast.expr],
        frames: dict[str, _FrameSchema],
        sources: dict[str, str],
    ) -> "Checker":
        """Isolate expression caches and local bindings for a single call."""
        child = Checker()
        child._budget = self._budget
        child._eligible = self._eligible
        child._active = (*self._active, fn)
        child._module = self._module
        child._module_name_sets = self._module_name_sets
        child._dynamic_attributes = self._dynamic_attributes
        local = _function_locals(fn)
        child._scopes = [(fn, local)]
        child._bound = self._bound | local
        child._helpers = {n: f for n, f in self._helpers.items() if n not in local}
        child._functions = {n: r for n, r in self._functions.items() if n not in local}
        child.pandas_aliases = self.pandas_aliases - local
        child.pandas_names = {
            n: v for n, v in self.pandas_names.items() if n not in local
        }
        child._returns = []
        # Hidden aliases retain the original arguments even when the body
        # rebinds its parameters. Equal objects passed twice share a tracker.
        owners: dict[int, str] = {}
        for param, arg in args.items():
            if param not in frames:
                child.definitions[param] = get_result(arg, self.definitions)
                continue
            schema = frames[param]
            if param in sources:
                owner = owners.setdefault(id(self.dfs[sources[param]]), param)
                if owner != param:
                    child._bind_alias(param, owner)
                    continue
            tracker = Tracker.new_with_columns(param, list(schema.columns))
            tracker.index = schema.index
            tracker.order = schema.order
            child.dfs[param] = tracker
            if schema.named_index:
                child._named_index.add(param)
            if schema.named_columns:
                child._named_columns.add(param)
            if param in sources:
                child._bind_alias("@" + param, param)
                child._inputs.add("@" + param)

        return child

    def _apply_effects(self, child: "Checker", sources: dict[str, str]) -> None:
        """Merge all normal exits for each caller-owned input object."""
        for anchor in child._inputs:
            source = sources[anchor[1:]]
            effect = _merge_returns([state[anchor] for state in child._effects])
            if effect is None:
                self._untrack(source)
            elif source in self.dfs:
                original = self.dfs[source]
                original.set_columns(set(effect.columns))
                original.index = effect.index
                original.order = effect.order
                for alias in [source, *self._aliases(source)]:
                    for flags, named in (
                        (self._named_index, effect.named_index),
                        (self._named_columns, effect.named_columns),
                    ):
                        if named:
                            flags.add(alias)
                        else:
                            flags.discard(alias)

    def _record_exit(self, value: ast.expr | None) -> None:
        """Snapshot in-place effects before the visitor moves to another path."""
        if not self._inputs:
            return
        state: dict[str, _FrameSchema | None] = {}
        alias = None
        for name in self._inputs:
            tracker = self.dfs.get(name)
            state[name] = None
            if tracker is not None:
                state[name] = _FrameSchema(
                    frozenset(tracker.columns),
                    name in self._named_index,
                    name in self._named_columns,
                    tracker.index,
                    tracker.order,
                )
                returned_name = (
                    value.id
                    if isinstance(value, ast.Name)
                    else self._call_alias.get(id(value))
                )
                if returned_name is not None and self.dfs.get(returned_name) is tracker:
                    alias = name
        self._effects.append(state)
        self._returned_aliases.append(alias)

    def visit_Return(self, node: ast.Return) -> None:
        """Record the frame returned, for the function's result."""
        self.generic_visit(node)
        if self._returns is None:
            return
        value = node.value
        returned = None
        if isinstance(value, ast.Name):
            if (tracker := self.dfs.get(value.id)) is not None:
                returned = _FrameSchema(
                    frozenset(tracker.columns),
                    value.id in self._named_index,
                    value.id in self._named_columns,
                    self._known_index(value),
                    tracker.order,
                )
        elif value is not None and (frame := self._eval_frame(value)) is not None:
            returned = _FrameSchema(
                frozenset(frame[1]),
                self._index_may_be_named(value),
                self._columns_may_be_named(value),
                self._known_index(value),
                self._column_order(value, frame[1]),
            )
        self._returns.append(returned)
        if self._active and self._scopes[-1][0] is self._active[-1]:
            self._record_exit(value)

    def _forget_mutated(self, expr: ast.expr) -> None:
        """
        Forget the value of a list or dict that `expr` may change in place.

        `expr` is the container part of a mutation, e.g. `rows` in
        `rows.append(...)` or `rows[0]["x"] = 1`. Its definition would
        otherwise keep describing the container before the change, and
        frames built from it (`pd.DataFrame(rows)`) would get stale columns.
        """
        while isinstance(expr, (ast.Attribute, ast.Subscript)):
            expr = expr.value
        if isinstance(expr, ast.Name) and isinstance(
            self.definitions.get(expr.id), (list, dict, Pending)
        ):
            del self.definitions[expr.id]

    def visit_Attribute(self, node: ast.Attribute) -> None:
        """
        Validate attribute-style column reads (`df.price`).

        Also, a method or attribute of a list or dict (`rows.append`) may
        change it.
        """
        self._forget_mutated(node.value)
        if type(node.ctx) is ast.Load and id(node) not in self._skip_subscripts:
            self._check_attribute_read(node)
        self.generic_visit(node)

    def _may_read_column(self, node: ast.Attribute) -> bool:
        """Whether `<frame>.<name>` may only be the column `name`."""
        return may_be_column(node.attr) and node.attr not in self._dynamic_attributes()

    def _check_attribute_read(self, node: ast.Attribute) -> None:
        """
        Report `df.X` when `X` is neither a column nor a DataFrame attribute.

        `DataFrame.__getattr__` returns the column `X`, if any, and raises
        AttributeError otherwise. Called methods (`df.X()`) aren't checked:
        libraries may add methods to DataFrames.
        """
        if not may_be_column(node.attr):
            return
        value = node.value
        if isinstance(value, ast.Name):
            tracker = self.dfs.get(value.id)
            if tracker is None or tracker.try_get(node.attr) is None:
                return
            label, columns = value.id, list(tracker.columns)
        else:
            # Chains: df.assign(A=1).A, df[mask].A
            if not isinstance(
                value, (ast.Call, ast.Subscript, ast.NamedExpr)
            ) or not self._is_frame_root(_root_name(value)):
                return
            frame = self._eval_frame(value)
            if frame is None or node.attr in frame[1]:
                return
            label, columns = frame[0], list(frame[1])
        if node.attr in self._dynamic_attributes():
            return
        self._report(
            _root_name(value),
            diagnostic.wrong_read(
                col_name=node.attr,
                node=node,
                df_name=label,
                available_cols=columns,
            ),
        )

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        """
        `x += ...` changes `x`, in place for a list (`rows += [...]`).

        It reads `x` first: `df["a"] += 1` raises KeyError without a column
        `a`, so subscripts are validated like reads.
        """
        target = node.target
        if isinstance(target, ast.Name):
            self.definitions.pop(target.id, None)
            return self.generic_visit(node)
        self._forget_mutated(target)
        if isinstance(target, ast.Subscript):
            self.visit(self._as_read(target))
            self.visit(node.value)
            return
        self.generic_visit(node)
        if _columns_target(target):
            # df.columns += "_x": the new names aren't known
            result = ast.BinOp(left=target, op=node.op, right=node.value)
            self._apply_columns_assignment(target, ast.copy_location(result, node))

    def _as_read(self, target: ast.Subscript) -> ast.Subscript:
        """
        The read that `target += ...` does: `target` in a `Load` context.

        Kept as long as the checker, which recognizes visited nodes by `id`.
        """
        read = self._augmented_reads.get(id(target))
        if read is None:
            read = ast.Subscript(target.value, target.slice, ast.Load())
            self._augmented_reads[id(target)] = ast.copy_location(read, target)
        return read

    def visit_arg(self, node: ast.arg) -> None:
        """Record function and lambda parameters as bound names."""
        self._bound.add(node.arg)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """
        Analyze a function body in its own scope.

        Parameters and names assigned in the body are local and shadow
        frames of the enclosing scope. Enclosing frames stay visible but
        quiet, since the function may run after they changed, and columns
        the body may add to them are merged back afterwards.

        Args:
            node: The function definition AST node.
        """
        self._bound.add(node.name)
        inferable = self._may_infer_return(node)
        local_names = _function_locals(node)
        # The enclosing frames, before the merge of the body's changes into
        # them may untrack some (see _visit_scope)
        outer_frames = set(self.dfs)
        saved_returns, saved_direct = self._returns, self._direct
        self._returns = [] if inferable else None
        self._direct = {id(stmt) for stmt in node.body}
        try:
            self._visit_scope(node, local_names, deferred=True)
            returns = self._returns
        finally:
            self._returns, self._direct = saved_returns, saved_direct

        if (
            isinstance(node, ast.FunctionDef)
            and not node.decorator_list
            and id(node) in self._direct
            and len(self._scopes) == 1
            and (node.args.args or node.args.posonlyargs or node.args.kwonlyargs)
        ):
            self._helpers[node.name] = node
        result = None if returns is None else _merge_returns(returns)
        if (
            result is not None
            and isinstance(node, ast.FunctionDef)
            and node.name not in self._module_names()[1]
            and self._independent_body(node, local_names, outer_frames)
        ):
            self._functions[node.name] = result
        else:
            self._functions.pop(node.name, None)

    visit_AsyncFunctionDef = visit_FunctionDef

    def _may_infer_return(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        """
        Whether the frame a function returns may be inferred from its body.

        As a fallback when call-site analysis is unavailable, calls get the frame
        it returns, when that is known whatever the call. The body is
        analysed once, at the definition, with the parameters unknown, so a
        result built from them requires a separate call-site analysis.

        Only plain functions defined unconditionally, directly in a module
        or function body, qualify: not decorated (the decorator may replace
        the function), async, methods, nor conditional definitions (`if c:
        def mk(): ...`). Their body must always end in a `return` or
        `raise`. Recursive calls are unknown, since the function isn't
        known yet while its body is analysed. See also `_independent_body`,
        checked after the body is visited (a cheap check first rules out
        most functions: those returning an unknown value).
        """
        return (
            isinstance(node, ast.FunctionDef)
            and not node.decorator_list
            and id(node) in self._direct
            and _always_exits(node.body)
        )

    def _independent_body(
        self, node: ast.FunctionDef, local_names: set[str], outer_frames: set[str]
    ) -> bool:
        """
        Whether a function's result can't depend on when it is called.

        Not a generator, without `global`/`nonlocal` declarations, and
        without `finally` blocks, which may change a frame after it is
        returned.

        The body runs when the function is called, not when it is defined,
        and the fallback summary is shared across calls. So a result
        must not depend on anything of the enclosing scope that may change
        in between: frames (`return base.copy()` or a frame merged with
        one: `base` may gain or lose columns before the call), and values
        known at the definition (`COLS = ["a"]` may be extended before the
        call). The body must not even mention them, so results are built
        only from literals, readers and constructors in the body, and other
        such functions (see `_visit_scope`).
        """
        for child in _scope_nodes(node.body):
            if isinstance(
                child, (ast.Yield, ast.YieldFrom, ast.Await, ast.Global, ast.Nonlocal)
            ) or (isinstance(child, (ast.Try, ast.TryStar)) and child.finalbody):
                return False
        return not any(
            isinstance(child, ast.Name)
            and child.id not in local_names
            and (child.id in outer_frames or self.definitions.get(child.id) is not None)
            for stmt in node.body
            for child in ast.walk(stmt)
        )

    def _module_names(self) -> tuple[set[str], set[str]]:
        """
        The names bound exactly once in the module, and those declared
        `global` or `nonlocal` anywhere in it.

        Computed on first use, as only modules with inferred functions
        need them.
        """
        if self._module_name_sets is None:
            counts: dict[str, int] = {}
            declared: set[str] = set()
            if self._module is not None:
                counts, declared = _binding_counts(self._module)
            once = {name for name, count in counts.items() if count == 1}
            self._module_name_sets = (once, declared)
        return self._module_name_sets

    def visit_Lambda(self, node: ast.Lambda) -> None:
        """
        Analyze a lambda with its parameters shadowing enclosing frames.

        Walrus targets in a lambda are local to it, too.
        """
        local_names = _parameter_names(node.args) | _walrus_targets(node.body)
        self._visit_scope(node, local_names, deferred=False)

    def _visit_comprehension(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> None:
        """
        Analyze a comprehension with its targets shadowing enclosing frames.

        A walrus inside it (`[y for x in xs if (y := f(x))]`) binds in the
        enclosing scope, once per item (or never). Its targets are unknown
        inside the comprehension until bound, and afterwards in the
        enclosing scope.
        """
        local_names = {
            child.id
            for generator in node.generators
            for child in ast.walk(generator.target)
            if isinstance(child, ast.Name)
        }
        walrus_names = _walrus_targets(node)
        self._visit_scope(
            node,
            local_names | walrus_names,
            deferred=False,
            loop_labels=self._comprehension_labels(node, local_names),
        )
        for name in walrus_names:
            self._forget(name)

    def _comprehension_labels(
        self,
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        local_names: set[str],
    ) -> dict[str, LoopLabels]:
        """
        The comprehension targets taking known labels, whose reads are checked
        for each (`[df[c] for c in ["a", "b"]]`).

        Only when every element is computed (not in a generator expression,
        which may be consumed partly, as in `any(...)`), and conditions and
        nested iterables don't depend on the targets (see
        `_reads_every_label`). Comprehensions can't assign columns, so
        unchecked targets are left unknown.
        """
        if isinstance(node, ast.GeneratorExp):
            return {}
        labels: dict[str, LoopLabels] = {}
        for generator in node.generators:
            if _references_any(generator.iter, local_names):
                continue
            loop = self._loop_target(generator.iter, generator.target)
            if loop is not None:
                labels[loop[0]] = LoopLabels(tuple(loop[1]), checked=True)
        if not labels:
            return {}
        parts: list[ast.expr] = (
            [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        )
        conditions = [
            expr
            for generator in node.generators
            for expr in (*generator.ifs, generator.iter)
        ]
        if not _reads_every_label(parts, set(labels), self.dfs) or any(
            _mentions(expr, set(labels), self.dfs) for expr in conditions
        ):
            return {}
        return labels

    def _element_labels(self, elts: list[ast.expr]) -> list[Label] | None:
        """The labels of literal (or named) elements, e.g. `["a", B]`."""
        labels = []
        for elt in elts:
            value = get_result(elt, self.definitions)
            if not is_label(value):
                return None
            labels.append(value)
        return labels

    def _collection_labels(
        self, expr: ast.expr, *, mapping: bool
    ) -> list[Label] | None:
        """
        The labels held by a literal or named collection of labels (a dict's
        keys), e.g. `["a", "b"]`, `{"a", "b"}`, `cols`, or a dict only if
        `mapping`.

        Lists that may change in place have no definition (see
        `_assign_name`); neither must dicts, whose definitions are kept.
        """
        match expr:
            case ast.List(elts=elts) | ast.Tuple(elts=elts) | ast.Set(elts=elts):
                if mapping:
                    return None
                return self._element_labels(elts)
            case ast.Dict(keys=keys):
                if any(key is None for key in keys):
                    # {**other}
                    return None
                return self._element_labels([key for key in keys if key is not None])
            case ast.Name(id=name):
                value = self._definition(name)
                if isinstance(value, list) and not mapping:
                    elements = value
                elif isinstance(value, dict) and not self._escaped(
                    name, self._scope_of(name)
                ):
                    elements = list(value)
                else:
                    return None
                if all(is_label(e) for e in elements):
                    return elements
        return None

    def _loop_target(
        self, iterable: ast.expr, target: ast.expr
    ) -> tuple[str, list[Label]] | None:
        """
        The name a loop binds to each label of a known collection, and the labels.

        `for c in ["a", "b"]`, `for c in cols`, `for c in {"a": 1}` (and
        `.keys()`), `for c, v in mapping.items()`, `for i, c in
        enumerate(cols)`.
        """
        match iterable, target:
            case (
                ast.Call(
                    func=ast.Attribute(value=source, attr="items"), args=[], keywords=[]
                ),
                ast.Tuple(elts=[ast.Name(id=name), _]),
            ):
                labels = self._collection_labels(source, mapping=True)
            case (
                ast.Call(
                    func=ast.Attribute(value=source, attr="keys"), args=[], keywords=[]
                ),
                ast.Name(id=name),
            ):
                labels = self._collection_labels(source, mapping=True)
            case (
                ast.Call(func=ast.Name(id="enumerate"), args=[source], keywords=[]),
                ast.Tuple(elts=[_, ast.Name(id=name)]),
            ):
                labels = self._collection_labels(source, mapping=False)
                if labels is None:
                    labels = self._collection_labels(source, mapping=True)
                if labels is not None and (
                    (uses := self._name_uses(self._scope_of("enumerate"))) is None
                    or uses.bindings["enumerate"] != 0
                ):
                    # Not the builtin
                    return None
            case source, ast.Name(id=name):
                labels = self._collection_labels(source, mapping=False)
                if labels is None:
                    labels = self._collection_labels(source, mapping=True)
            case _:
                return None
        if labels is None:
            return None
        return name, labels

    def _forget(self, name: str) -> None:
        """Make `name` hold an unknown value (no schema, no definition)."""
        self.dfs.pop(name, None)
        self.definitions.pop(name, None)
        self._functions.pop(name, None)
        # Its index and columns axis may be named
        self._named_index.add(name)
        self._named_columns.add(name)

    visit_ListComp = _visit_comprehension
    visit_SetComp = _visit_comprehension
    visit_DictComp = _visit_comprehension
    visit_GeneratorExp = _visit_comprehension

    def _visit_scope(
        self,
        node: ast.AST,
        local_names: set[str],
        *,
        deferred: bool,
        loop_labels: dict[str, LoopLabels] | None = None,
    ) -> None:
        """
        Visit `node` in a nested scope where `local_names` shadow outer frames.

        Args:
            node: The scope's AST node.
            local_names: Names local to the scope.
            deferred: Whether the scope's code may run later (functions). If
                so, enclosing frames are visible as quiet copies, and columns
                the scope may add are merged into them afterwards. Otherwise
                (lambdas, comprehensions) they are checked as usual.
                Definitions of enclosing names are only visible in deferred
                scopes for names bound once: others may be rebound before
                the code runs.
            loop_labels: Definitions of comprehension targets taking known
                labels (see `_visit_comprehension`).
        """
        saved_dfs, saved_definitions, saved_quiet = (
            self.dfs,
            self.definitions,
            self._quiet,
        )
        visible = {n: t for n, t in saved_dfs.items() if n not in local_names}
        copies = {}
        if deferred:
            # Aliases share their copy
            copied: dict[int, Tracker[Strict] | Tracker[Relaxed]] = {}
            for n, t in visible.items():
                if id(t) not in copied:
                    copied[id(t)] = t.copy()
                copies[n] = copied[id(t)]
            visible = dict(copies)
            self._quiet = (saved_quiet - local_names) | copies.keys()
        else:
            self._quiet = saved_quiet - local_names
        self.dfs = visible
        self.definitions = {
            k: v for k, v in saved_definitions.items() if k not in local_names
        }
        saved_functions = self._functions
        # A function body may run after enclosing functions are rebound, so
        # only those bound once in the whole module (by their definition)
        # are known in it
        if deferred and saved_functions:
            bound_once = self._module_names()[0]
            self._functions = {
                k: v
                for k, v in saved_functions.items()
                if k not in local_names and k in bound_once
            }
        else:
            self._functions = {
                k: v for k, v in saved_functions.items() if k not in local_names
            }
        if deferred:
            # Checked when used, as it scans the scope (see _name_uses)
            for k, v in self.definitions.items():
                if _label_like(v):
                    scope = self._scope_of(k)
                    self.definitions[k] = Pending(
                        v,
                        ("bound once", k, id(scope)),
                        partial(self._bound_once, k, scope),
                    )
            self._scopes.append((node, local_names))
        if loop_labels:
            self.definitions.update(loop_labels)
        try:
            self.generic_visit(node)
        finally:
            if deferred:
                self._scopes.pop()
            # Names declared global or nonlocal inside (see visit_Global)
            for name in self._declared:
                saved_definitions.pop(name, None)
            inner_dfs = self.dfs
            self.dfs, self.definitions, self._quiet, self._functions = (
                saved_dfs,
                saved_definitions,
                saved_quiet,
                saved_functions,
            )

        # Columns the function may add are kept, and removals ignored, so
        # the enclosing frame is a superset of what it may be after a call.
        for name, copy in copies.items():
            if inner_dfs.get(name) is not copy:
                # Rebound through `global`, or changed in place in a way we
                # can't follow (e.g. df.columns = load()): unknown now
                saved_dfs.pop(name, None)
                continue
            outer = saved_dfs[name]
            for column in copy.columns.keys() - outer.columns.keys():
                outer.try_add(column)
            if copy.index != outer.index:
                # The function may change the index
                outer.index = None

    def _is_frame_root(self, name: str | None) -> bool:
        """Whether a chain starting at `name` can evaluate to a frame."""
        return name is not None and (
            name in self.dfs
            or name in self.pandas_aliases
            or name in self.pandas_names
            or name in self._helpers
            or name in self._functions
        )

    def _report(self, frame_name: str | None, diag: diagnostic.Diagnostic) -> None:
        """
        Record a diagnostic about the frame named `frame_name`.

        Frames from an enclosing scope seen inside a function body are quiet:
        the function may run after the frame changed, so their state there
        is uncertain.
        """
        if frame_name not in self._quiet:
            self.diagnostics.append(diag)

    def _is_known(self, name: str) -> bool:
        """Whether `name` refers to a variable the code binds somewhere."""
        return name in self.definitions or name in self._bound

    def visit_Import(self, node: ast.Import) -> None:
        """
        Track pandas imports.

        Detects `import pandas` or `import pandas as pd` style imports
        and records the alias used to reference pandas.

        Args:
            node: The import AST node.
        """
        for alias in node.names:
            if alias.name == "pandas":
                # import pandas or import pandas as pd
                self.pandas_aliases.add(alias.asname or alias.name)
            self._bound.add(alias.asname or alias.name.partition(".")[0])
            self._functions.pop(alias.asname or alias.name.partition(".")[0], None)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """
        Track pandas imports from 'from' statements.

        Records names imported with `from pandas import DataFrame, read_csv`
        so calls like `DataFrame(...)` are handled like `pd.DataFrame(...)`.

        Args:
            node: The import-from AST node.
        """
        for alias in node.names:
            local_name = alias.asname or alias.name
            self._bound.add(local_name)
            self._functions.pop(local_name, None)
            if node.module == "pandas" and alias.name != "*":
                self.pandas_names[local_name] = alias.name
        self.generic_visit(node)

    def _try_create_dataframe(self, target: str, value: ast.expr) -> bool:
        """
        Attempt to detect and register a DataFrame creation, `target = value`.

        Handles patterns like:
        - `df = pd.read_csv("file.csv", usecols=["A", "B"])`
        - `df = pd.DataFrame({"col1": [1], "col2": [2]})`

        Returns:
            True if a DataFrame was created and registered, False otherwise.
        """
        if not self._is_pandas_call(value):
            return False

        frame = self._eval_frame(value)
        if frame is None:
            return False

        # Register the new DataFrame
        self.dfs[target] = Tracker.new_with_columns(target, columns=list(frame[1]))
        self.dfs[target].order = self._column_order(value, frame[1])
        self._update_named_index(target, value)
        self._update_named_columns(target, value)
        return True

    def _is_pandas_call(self, expr: ast.expr) -> bool:
        """Whether `expr` is a call like `pd.read_csv(...)`."""
        return (
            isinstance(expr, ast.Call) and self._pandas_function(expr.func) is not None
        )

    def _pandas_function(self, func: ast.expr) -> tuple[str, str] | None:
        """
        Resolve the function of a call to a pandas function, if it is one.

        Handles `pd.read_csv`, `pd.DataFrame.from_dict`, and names imported
        from pandas (`read_csv`, `DataFrame.from_dict`).

        Returns:
            (label for diagnostics, registry name) or None.
        """
        match func:
            case ast.Attribute(value=ast.Name(id=module), attr=name) if (
                module in self.pandas_aliases
            ):
                return f"{module}.{name}", name
            case ast.Attribute(
                value=ast.Attribute(value=ast.Name(id=module), attr="DataFrame"),
                attr=constructor,
            ) if module in self.pandas_aliases:
                return f"{module}.DataFrame.{constructor}", f"DataFrame.{constructor}"
            case ast.Name(id=local) if local in self.pandas_names:
                return local, self.pandas_names[local]
            case ast.Attribute(value=ast.Name(id=local), attr=constructor) if (
                self.pandas_names.get(local) == "DataFrame"
            ):
                return f"{local}.{constructor}", f"DataFrame.{constructor}"
        return None

    def _call_pandas(
        self, call: ast.Call, label: str, function_name: str
    ) -> set[Label] | None:
        """
        Run the registered handler for a pandas function call.

        Args:
            call: The call AST node, e.g. for `pd.read_csv(...)`.
            label: How the call is referred to in diagnostics (e.g. 'pd.merge').
            function_name: The pandas function being called.

        Returns:
            The created frame's columns, or None if they can't be determined.
        """
        function = PD.get_method(function_name)
        if function is None:
            return None
        # Errors are reported once, however many times the call is run
        report = id(call) not in self._evaluated_calls
        self._evaluated_calls.add(id(call))
        created_df, error = function(
            call.args, call.keywords, self.definitions, self._frame_arg
        )
        if function_name in _INDEX_KEY_METHODS and self._may_have_named_index(call):
            # Keys may name index levels, which aren't tracked
            error = None
        if (
            function_name == "melt"
            and created_df is not None
            and self._melt_var_name_from_columns(call, offset=1)
        ):
            frame = call.args[0] if call.args else _keyword(call, "frame")
            if frame is None or self._columns_may_be_named(frame):
                created_df = None
        if report and error is not None and error.frame is not None:
            self._report(
                error.frame,
                diagnostic.missing_columns(
                    action=f"{label}()",
                    missing_cols=error.missing,
                    node=call,
                    df_name=error.frame,
                    available_cols=error.available or [],
                ),
            )
        return None if created_df is None else created_df.columns

    def _call_method(
        self, label: str, columns: Iterable[Label], call: ast.Call, method_name: str
    ) -> tuple[DF, DF | None, DF | None] | None:
        """
        Run the registered handler for `method_name` on a frame's columns.

        Reports any error returned by the handler as a diagnostic.

        Args:
            label: How the frame is referred to in diagnostics (e.g. 'df').
            columns: The frame's columns before the call.
            call: The method call AST node.
            method_name: The DataFrame method being called.

        Returns:
            The (original, updated, returned) frames, or None if the method
            has no registered handler.
        """
        if method_name not in DF.func_registry:
            return None
        method = DF(columns).get_method(method_name)
        if method is None:
            return None
        # Errors are reported once, however many times the call is run (by
        # visit_Call, then when its result is bound)
        report = id(call) not in self._evaluated_calls
        self._evaluated_calls.add(id(call))

        updated_df, returned_df, error = method(
            call.args, call.keywords, self.definitions, self._frame_arg
        )
        if method_name in _INDEX_KEY_METHODS and self._may_have_named_index(call):
            # Keys may name index levels, which aren't tracked
            error = None
        if (
            method_name == "melt"
            and returned_df is not None
            and isinstance(call.func, ast.Attribute)
            and self._melt_var_name_from_columns(call, offset=0)
            and self._columns_may_be_named(call.func.value)
        ):
            # The variable column is named after the columns axis
            returned_df = None
        index = None
        if method_name == "reset_index" and isinstance(call.func, ast.Attribute):
            index = self._known_index(call.func.value)
        if index is not None and index != UNNAMED_INDEX:
            # The index level names it turns into columns are known (the
            # handler assumes an unnamed index)
            argsv, keywordsv = parse_args(
                call.args, call.keywords, self.definitions, self._frame_arg
            )
            updated, returned, _ = reset_index_result(
                set(method.df.columns), index, argsv, keywordsv
            )
            updated_df = None if updated is None else DF(updated)
            returned_df = None if returned is None else DF(returned)
        elif (
            method_name == "reset_index"
            and index is None
            and self._may_have_named_index(call)
        ):
            # The index level names it turns into columns aren't known
            if returned_df is not None and returned_df.columns != method.df.columns:
                returned_df = None
            if updated_df is not None and updated_df.columns != method.df.columns:
                updated_df = None
        if report and error is not None:
            self._report(
                _root_name(call),
                diagnostic.missing_columns(
                    action=f"{label}.{method_name}()",
                    missing_cols=error.missing,
                    node=call,
                    region=CodeRegion.from_method_call(node=call),
                    df_name=error.frame or label,
                    available_cols=(
                        error.available
                        if error.available is not None
                        else list(method.df.columns)
                    ),
                ),
            )
        return method.df, updated_df, returned_df

    def _frame_arg(self, expr: ast.expr) -> DF | None:
        """Resolve a handler argument to a tracked frame, e.g. `other` in `df.merge(other)`."""
        frame = self._eval_frame(expr)
        return None if frame is None else DF(frame[1], label=frame[0])

    def _eval_frame(self, expr: ast.expr) -> tuple[str, set[Label]] | None:
        """
        Evaluate the columns of a DataFrame-valued expression.

        Handles tracked names (`df`), pandas constructors (`pd.DataFrame(...)`),
        column subsets (`df[["A", "B"]]`) and method chains rooted at either
        (`df.assign(A=1).drop(columns="B")`).
        In-place effects on the intermediate frames of a chain are
        discarded, like at runtime. Results are cached per node.

        Args:
            expr: The expression to evaluate.

        Returns:
            A (label, columns) pair, where the label describes the expression
            for diagnostics, or None if it isn't a known DataFrame.
        """
        key = id(expr)
        if key in self._frames:
            return self._frames[key]
        frame = self._frames[key] = self._eval_frame_uncached(expr)
        return frame

    def _eval_frame_uncached(self, expr: ast.expr) -> tuple[str, set[Label]] | None:
        """Evaluate `expr` without the cache; see `_eval_frame`."""
        match expr:
            case ast.Name(id=name):
                tracker = self.dfs.get(name)
                if tracker is None:
                    return None
                return name, set(tracker.columns)
            case ast.NamedExpr(value=value):
                # (df := pd.read_csv(...)).drop(...)
                return self._eval_frame(value)
            case ast.Call(func=func) if (
                pandas_function := self._pandas_function(func)
            ) is not None:
                # pd.DataFrame({...}), pd.read_csv(...), DataFrame.from_dict(...)
                label, function_name = pandas_function
                columns = self._call_pandas(expr, label, function_name)
                if columns is None:
                    return None
                return f"{label}(...)", columns
            case ast.Call(func=ast.Attribute(attr=method_name)) if (
                window := _window_aggregation(expr)
            ) is not None:
                # df.rolling(3).mean(): non-numeric columns raise, or are
                # dropped (numeric_only=True), so the columns are a superset
                frame = self._eval_frame(window[0])
                if frame is None:
                    return None
                return f"{frame[0]}.{window[1]}(...).{method_name}(...)", frame[1]
            case ast.Call() if (summary := self._call_helper(expr)) is not None:
                return f"{_root_name(expr)}(...)", set(summary.columns)
            case ast.Call(func=ast.Name(id=name)) if name in self._functions:
                # mk(...), a function defined in the module
                return f"{name}(...)", set(self._functions[name].columns)
            case ast.Call(func=ast.Attribute(value=inner, attr=method_name)):
                if (grouped := self._eval_grouped(expr)) is not None:
                    # df.groupby("k"), df.groupby("k").sum(), s.reset_index()
                    match grouped:
                        case (str(label), _, Indexed(columns=frozenset() as cols)):
                            return label, set(cols)
                    return None
                frame = self._eval_frame(inner)
                if frame is None:
                    return None
                label, columns = frame
                result = self._call_method(label, columns, expr, method_name)
                if result is None or result[2] is None:
                    return None
                return f"{label}.{method_name}(...)", result[2].columns
            case ast.Subscript(
                value=ast.Attribute(value=inner, attr="iloc"), slice=key
            ):
                # df.iloc[:5], df.iloc[rows, :]. Positional column selections
                # aren't mapped to names: column order isn't tracked.
                if not _iloc_keeps_columns(key):
                    return None
                frame = self._eval_frame(inner)
                if frame is None:
                    return None
                return f"{frame[0]}.iloc[...]", frame[1]
            case ast.Subscript(
                value=ast.Attribute(value=inner, attr="loc") | inner, slice=key
            ) if _row_mask(key) and not (
                isinstance(inner, ast.Attribute) and inner.attr in ("at", "iat")
            ):
                # Row selections: df[df["a"] > 0], df.loc[mask], df[:5]
                frame = self._eval_frame(inner)
                if frame is None:
                    return None
                return f"{frame[0]}[...]", frame[1]
            case ast.Subscript(value=inner, slice=ast.List(elts=elts)):
                # df[["A", "B"]]
                frame = self._eval_frame(inner)
                if frame is None:
                    return None
                return self._select(frame, elts, expr, "[[...]]")
            case ast.Subscript(value=inner, slice=ast.Name() as key) if (
                names := self._named_list(key)
            ) is not None:
                # cols = ["A", "B"]; df[cols]
                frame = self._eval_frame(inner)
                if frame is None:
                    return None
                return self._select_labels(frame, names, expr, "[[...]]")
            case ast.Subscript(
                value=ast.Attribute(value=inner, attr="loc"),
                slice=ast.Tuple(elts=[row_selector, col_selector]),
            ):
                # df.loc[rows, ["A", "B"]] / df.loc[rows, :]
                frame = self._eval_frame(inner)
                if frame is None:
                    return None
                match col_selector:
                    case ast.List(elts=elts):
                        return self._select(frame, elts, expr, ".loc[...]")
                    case ast.Name() if (
                        names := self._named_list(col_selector)
                    ) is not None:
                        return self._select_labels(frame, names, expr, ".loc[...]")
                    case ast.Name() | ast.JoinedStr() if (
                        names := self._key_labels(col_selector)
                    ) is not None:
                        # df.loc[rows, c]: a Series; see the literal case below
                        if _selects_rows(row_selector):
                            self._select_labels(frame, names, expr, ".loc[...]")
                        return None
                    case ast.Slice(lower=None, upper=None, step=None):
                        return f"{frame[0]}.loc[...]", frame[1]
                    case ast.Constant() if literal_label(col_selector) is not None:
                        # df.loc[rows, "A"]: a Series, but "A" must exist.
                        # Unless `rows` may be a scalar: with a MultiIndex,
                        # df.loc["x", "A"] is the row ("x", "A")
                        if _selects_rows(row_selector):
                            self._select(frame, [col_selector], expr, ".loc[...]")
                        return None
                if isinstance(inner, ast.Name):
                    # A boolean mask over the frame's own columns:
                    # df.loc[:, ~df.columns.str.startswith("tmp")]
                    kept = _column_mask(col_selector, inner.id, frame[1])
                    if kept is not None:
                        return f"{frame[0]}.loc[...]", kept
                return None
            case _ if (operands := _operands(expr)) is not None:
                return self._eval_operation(expr, operands)
            case _:
                return None

    def _eval_operation(
        self, expr: ast.expr, operands: list[ast.expr]
    ) -> tuple[str, set[Label]] | None:
        """
        Evaluate an element-wise operation on frames and scalars (`df * 2`,
        `df + other`, `~mask`, `df > 0`).

        Scalars keep the columns, and frames align on the union of their
        columns. Any other operand (a Series aligning on the columns, an
        unknown value) gives unknown columns.
        """
        columns: set[Label] = set()
        frames = 0
        for operand in operands:
            if _scalar(operand):
                continue
            frame = self._eval_frame(operand)
            if frame is None:
                return None
            frames += 1
            columns |= frame[1]
        if not frames:
            return None
        label = ast.unparse(expr)
        return (label if len(label) <= 40 else "(...)"), columns

    def _eval_grouped(
        self, expr: ast.expr
    ) -> tuple[str, str, GroupBy | Indexed] | None:
        """
        Evaluate a GroupBy, or a groupby result whose index names are known.

        That is `df.groupby("k")` and its selections (`[["a"]]`, `["a"]`),
        their aggregations (`.sum()`, `.agg(...)`, `.size()`), counts
        (`df["a"].value_counts()`) and the frames made of such results with
        `reset_index()` and `to_frame()`. Unknown labels in selections and
        aggregations raise KeyError, so they are reported (once). Results
        are cached per node.

        Returns:
            A (label, frame label, value) triple, where the label describes
            the expression and the frame label the grouped frame, for
            diagnostics, or None if `expr` isn't such a value.
        """
        key = id(expr)
        if key in self._grouped:
            return self._grouped[key]
        result = self._grouped[key] = self._eval_grouped_uncached(expr)
        return result

    def _eval_grouped_uncached(
        self, expr: ast.expr
    ) -> tuple[str, str, GroupBy | Indexed] | None:
        """Evaluate `expr` without the cache; see `_eval_grouped`."""
        match expr:
            case ast.Call(func=ast.Attribute(value=inner, attr="groupby")):
                frame = self._eval_frame(inner)
                if frame is None:
                    return None
                label, columns = frame
                # Reports a missing key
                self._call_method(label, columns, expr, "groupby")
                args, keywords = parse_args(expr.args, expr.keywords, self.definitions)
                gb = groupby.groupby_of(columns, args, keywords)
                return f"{label}.groupby(...)", label, gb
            case ast.Subscript(value=inner, slice=key, ctx=ast.Load()):
                match self._eval_grouped(inner):
                    case (str(label), str(frame_label), GroupBy() as gb) if (
                        gb.selection is None
                    ):
                        pass
                    case _:
                        return None
                single = literal_label(key)
                series = True
                if single is not None:
                    labels = [single]
                elif isinstance(key, ast.List):
                    if (listed := _constant_labels(key.elts)) is None:
                        return None
                    labels, series = listed, False
                elif (named := self._named_list(key)) is not None:
                    # cols = ["a", "b"]; df.groupby("k")[cols]
                    labels, series = named, False
                elif (keyed := self._key_labels(key)) is not None:
                    # c = "a" or `for c in ["a", "b"]`: df.groupby("k")[c]
                    labels = keyed
                else:
                    return None
                missing = [col for col in labels if col not in gb.columns]
                if missing and id(expr) not in self._evaluated_calls:
                    self._evaluated_calls.add(id(expr))
                    self._report(
                        _root_name(expr),
                        diagnostic.missing_columns(
                            action=f"{label}[...]",
                            missing_cols=missing,
                            node=expr,
                            df_name=frame_label,
                            available_cols=list(gb.columns),
                        ),
                    )
                if missing or (series and len(labels) > 1):
                    # A loop variable selects a different column each time
                    return None
                return (
                    f"{label}[...]",
                    frame_label,
                    groupby.select(gb, labels, series=series),
                )
            case ast.Call(func=ast.Attribute(value=inner, attr=method)):
                return self._eval_grouped_call(expr, inner, method)
        return None

    def _eval_grouped_call(
        self, call: ast.Call, receiver: ast.expr, method: str
    ) -> tuple[str, str, GroupBy | Indexed] | None:
        """`_eval_grouped` for `receiver.method(...)`."""
        gb: GroupBy | None = None
        if method in groupby.METHODS:
            match self._eval_grouped(receiver):
                case (str(label), str(frame_label), GroupBy() as gb):
                    pass
            if gb is not None:
                args, keywords = parse_args(call.args, call.keywords, self.definitions)
                value, missing = groupby.aggregate(gb, method, args, keywords)
                if missing and id(call) not in self._evaluated_calls:
                    self._evaluated_calls.add(id(call))
                    available = gb.selection if gb.selection is not None else gb.columns
                    self._report(
                        _root_name(call),
                        diagnostic.missing_columns(
                            action=f"{label}.{method}()",
                            missing_cols=missing,
                            node=call,
                            region=CodeRegion.from_method_call(node=call),
                            df_name=frame_label,
                            available_cols=list(available),
                        ),
                    )
                if value is None:
                    return None
                return f"{label}.{method}(...)", frame_label, value

        if method in ("reset_index", "to_frame"):
            match self._eval_grouped(receiver):
                case (str(label), str(frame_label), Indexed() as indexed):
                    pass
                case _:
                    return None
            args, keywords = parse_args(call.args, call.keywords, self.definitions)
            if method == "reset_index":
                result = groupby.reset_index(indexed, args, keywords)
            else:
                result = groupby.to_frame(indexed, args, keywords)
            if result is None:
                return None
            return f"{label}.{method}(...)", frame_label, result

        if method == "value_counts":
            args, keywords = parse_args(call.args, call.keywords, self.definitions)
            match receiver:
                case ast.Subscript(value=frame_expr, slice=key) if (
                    column := literal_label(key)
                ) is not None:
                    # df["a"].value_counts()
                    frame = self._eval_frame(frame_expr)
                    if frame is None or column not in frame[1]:
                        return None
                    counts = groupby.series_value_counts(column, args, keywords)
                case _:
                    # df.value_counts(subset)
                    frame = self._eval_frame(receiver)
                    if frame is None:
                        return None
                    counts = groupby.frame_value_counts(frame[1], args, keywords)
            if counts is None:
                return None
            return f"{frame[0]}.value_counts(...)", frame[0], counts
        return None

    def _select(
        self,
        frame: tuple[str, set[Label]],
        elts: list[ast.expr],
        node: ast.expr,
        suffix: str,
    ) -> tuple[str, set[Label]] | None:
        """
        Select the columns listed in `elts` from `frame`.

        Selecting unknown labels raises KeyError, so they are reported.

        Returns:
            The selected frame, or None if the labels aren't all literal
            labels.
        """
        col_names = _constant_labels(elts)
        if col_names is None:
            return None
        return self._select_labels(frame, col_names, node, suffix)

    def _select_labels(
        self,
        frame: tuple[str, set[Label]],
        col_names: list[Label],
        node: ast.expr,
        suffix: str,
    ) -> tuple[str, set[Label]]:
        """`_select` with the labels already resolved."""
        label, columns = frame
        if missing := [col for col in col_names if col not in columns]:
            self._report(
                _root_name(node),
                diagnostic.missing_columns(
                    action=f"{label}{suffix}",
                    missing_cols=missing,
                    node=node,
                    df_name=label,
                    available_cols=list(columns),
                ),
            )
        return f"{label}{suffix}", set(col_names)

    def _bind_frame(
        self, target: str, value: ast.expr, columns: Iterable[Label]
    ) -> None:
        """
        Bind the columns of a DataFrame-valued expression to `target`.

        For `df = df...` (the value is derived from the target itself), the
        existing tracker is diffed instead of rebuilt, which also keeps
        column dependencies.
        """
        order = self._column_order(value, columns)
        tracker = self.dfs.get(target)
        if tracker is not None and _root_name(value) == target:
            self._unshare(target).set_columns(set(columns))
        else:
            self.dfs[target] = Tracker.new_with_columns(target, columns=list(columns))
        self._update_named_index(target, value)
        self._update_named_columns(target, value)
        self.dfs[target].order = order

    def _column_order(
        self, expr: ast.expr, columns: Iterable[Label]
    ) -> tuple[Label, ...] | None:
        """Only explicit, unique labels establish positional information."""
        match expr:
            case ast.Name(id=name) if name in self.dfs:
                return self.dfs[name].order
            case ast.Call() if (summary := self._calls.get(id(expr))) is not None:
                return summary.order
            case ast.Call(
                func=ast.Attribute(value=inner, attr="copy" | "head" | "tail")
            ):
                return self._column_order(inner, columns)
            case ast.Call(func=func, args=args) if (
                pd := self._pandas_function(func)
            ) and pd[1] == "DataFrame":
                explicit = _keyword(expr, "columns")
                data = args[0] if args else _keyword(expr, "data")
                if isinstance(explicit, ast.List):
                    keys = explicit.elts
                elif explicit is None and len(args) < 3 and isinstance(data, ast.Dict):
                    keys = [k for k in data.keys if k is not None]
                    if len(keys) != len(data.keys):
                        return None
                else:
                    return None
            case ast.Subscript(slice=ast.List(elts=keys)):
                pass
            case _:
                return None
        labels = _constant_labels(keys)
        if (
            labels is None
            or len(labels) != len(set(labels))
            or set(labels) != set(columns)
        ):
            return None
        return tuple(labels)

    def _update_named_index(self, target: str, value: ast.expr) -> None:
        """
        Record whether the frame bound to `target` may have a named index,
        and the names of its index levels if they are known.
        """
        tracker = self.dfs.get(target)
        if tracker is not None:
            tracker.index = self._known_index(value)
        if self._index_may_be_named(value):
            self._named_index.add(target)
        else:
            self._named_index.discard(target)

    def _known_index(self, expr: ast.expr) -> tuple[Label | None, ...] | None:
        """
        The names of the index levels of the frame `expr` evaluates to, if
        known exactly (None for an unnamed level).

        `set_index` with label keys names them after the keys, `reset_index`
        restores an unnamed index, and `_INDEX_PRESERVING_METHODS` and row or
        column selections keep the receiver's. A frame that can't have a
        named index (see `_index_may_be_named`) has a single unnamed level.
        Like there, only the spine is walked.
        """
        match expr:
            case ast.Name(id=name):
                tracker = self.dfs.get(name)
                if tracker is not None and tracker.index is not None:
                    return tracker.index
                if tracker is None or name in self._named_index:
                    return None
                return UNNAMED_INDEX
            case ast.NamedExpr(value=value):
                return self._known_index(value)
            case ast.Call() if (summary := self._call_helper(expr)) is not None:
                return summary.index
            case ast.Call(func=ast.Name(id=name)) if name in self._functions:
                # mk(...), a function defined in the module
                return self._functions[name].index
            case ast.Call(keywords=keywords) if any(kw.arg is None for kw in keywords):
                # **kwargs may hold anything
                return None
            case ast.Call(func=ast.Attribute(value=inner, attr="set_index")):
                keys = expr.args[0] if expr.args else _keyword(expr, "keys")
                if keys is None or len(expr.args) > 1:
                    return None
                labels, complete = set_index_keys(get_result(keys, self.definitions))
                if not complete:
                    # A Series or array key: its name isn't known
                    return None
                append = _keyword(expr, "append")
                if append is None or (
                    isinstance(append, ast.Constant) and append.value is False
                ):
                    return tuple(labels)
                if not (isinstance(append, ast.Constant) and append.value is True):
                    return None
                base = self._known_index(inner)
                return None if base is None else (*base, *labels)
            case ast.Call(func=ast.Attribute(attr="reset_index")):
                if expr.args or _keyword(expr, "level") is not None:
                    # Only some levels are moved
                    return None
                return UNNAMED_INDEX
            case ast.Call(func=ast.Attribute(value=inner, attr=method)) if (
                method in _INDEX_PRESERVING_METHODS
            ):
                if _keyword(expr, "ignore_index") is not None:
                    return None
                return self._known_index(inner)
            case (
                ast.Subscript(value=ast.Attribute(value=inner, attr="loc" | "iloc"))
                | ast.Subscript(value=inner)
            ) if not (isinstance(inner, ast.Attribute) and inner.attr in ("at", "iat")):
                return self._known_index(inner)
        return None if self._index_may_be_named(expr) else UNNAMED_INDEX

    def _index_may_be_named(self, expr: ast.expr) -> bool:
        """
        Whether the frame `expr` evaluates to may have a named index.

        Its index levels can then be used as keys in groupby, merge, join or
        sort_values, and reset_index adds columns named after them. The
        index isn't tracked, so this is conservative: a constructor with a
        non-literal `index=` or data that may be a Series
        (`pd.DataFrame({"a": s})`), `read_*(index_col=...)`, readers of
        formats storing the index (parquet, pickle, ...), an index-changing
        method, or any frame derived from such a frame.

        Only the frame's spine is walked (the receiver chain down to its
        root, plus frame arguments of merges), not every subexpression.
        """
        while True:
            match expr:
                case ast.Call(func=func, args=args, keywords=keywords) if (
                    pandas_function := self._pandas_function(func)
                ) is not None:
                    return self._pandas_call_may_name_index(
                        pandas_function[1], args, keywords
                    )
                case ast.Call() if (summary := self._call_helper(expr)) is not None:
                    return summary.named_index
                case ast.Call(func=ast.Name(id=name)) if name in self._functions:
                    return self._functions[name].named_index
                case ast.Call(
                    func=ast.Attribute(value=inner, attr=method),
                    args=args,
                    keywords=keywords,
                ):
                    if method in _INDEX_CHANGING_METHODS or method in (
                        "groupby",
                        "value_counts",
                    ):
                        # Aggregations are indexed by the group keys,
                        # counts by the counted columns
                        return True
                    if (
                        method == "reset_index"
                        and not args
                        and all(kw.arg not in ("level", None) for kw in keywords)
                    ):
                        # Every level is moved out: a default index
                        return False
                    if method in _COMBINING_METHODS and self._any_named_frame(
                        args, keywords
                    ):
                        return True
                    expr = inner
                case ast.Subscript(value=inner) | ast.Attribute(value=inner):
                    expr = inner
                case ast.Name(id=name):
                    return name in self._named_index
                case _ if (operands := _operands(expr)) is not None:
                    # Aligned on the union of the frames' indexes
                    return any(self._index_may_be_named(op) for op in operands)
                case _:
                    return False

    def _pandas_call_may_name_index(
        self, name: str, args: list[ast.expr], keywords: list[ast.keyword]
    ) -> bool:
        """`_index_may_be_named` for a pandas function call."""
        if name in _INDEX_RESTORING_READERS:
            return True
        if name == "concat" and (
            any(kw.arg in ("keys", "names") for kw in keywords)
            or isinstance(
                args[0]
                if args
                else next((kw.value for kw in keywords if kw.arg == "objs"), None),
                ast.Dict,
            )
        ):
            # The keys (a dict's keys) make an outer index level, and
            # reset_index names its columns level_0, level_1 or `names`
            return True
        if name == "read_json":
            # orient="table" restores the index with its names
            orient = next((kw.value for kw in keywords if kw.arg == "orient"), None)
            if orient is not None and not (
                isinstance(orient, ast.Constant) and orient.value != "table"
            ):
                return True
        if name in _DATA_CONSTRUCTORS:
            data = args[0] if args else None
            data = next((kw.value for kw in keywords if kw.arg == "data"), data)
            if data is not None and self._data_may_name_index(data):
                return True
        index_args = {kw.arg: kw.value for kw in keywords}
        if name == "DataFrame" and len(args) > 1:
            index_args["index"] = args[1]
        for key in ("index", "index_col"):
            value = index_args.get(key)
            if value is not None and not _unnamed_index(value):
                return True
        # Built from other frames: pd.DataFrame(df), pd.merge(a, b), pd.concat([a, b])
        return self._any_named_frame(args, keywords)

    @staticmethod
    def _inplace_index_naming(expr: ast.expr) -> str | None:
        """
        The frame whose index an in-place call may name, if it is one.

        `df.index.rename("k", inplace=True)`, `df.index.set_names(...,
        inplace=True)`, `df.rename_axis("k", inplace=True)`, ...
        """
        match expr:
            case ast.Call(func=ast.Attribute(value=receiver, attr=method)):
                pass
            case _:
                return None
        inplace = next((kw.value for kw in expr.keywords if kw.arg == "inplace"), None)
        if inplace is None or (
            isinstance(inplace, ast.Constant) and inplace.value is False
        ):
            return None
        if method in _INDEX_NAMING_METHODS:
            return _index_attribute_root(receiver)
        if method in _INDEX_CHANGING_METHODS and isinstance(receiver, ast.Name):
            return receiver.id
        return None

    def _data_may_name_index(self, data: ast.expr) -> bool:
        """
        Whether constructor `data` may give the frame a named index.

        Literals and plain sequences can't; values taken from tracked frames (`df`,
        `{"a": df["x"]}`) carry the frame's index; anything else may be a
        Series with a named index.
        """
        match data:
            case ast.Dict(keys=keys, values=values):
                # A dict of columns is indexed like its Series values
                return None in keys or any(self._data_may_name_index(v) for v in values)
            case ast.Name(id=name) if name not in self.dfs:
                return not (
                    name in self.definitions and _known_data(self._definition(name))
                )
        if _index_free(data):
            return False
        if _root_name(data) in self.dfs:
            return self._index_may_be_named(data)
        return True

    def _any_named_frame(
        self, args: list[ast.expr], keywords: list[ast.keyword]
    ) -> bool:
        """Whether a frame passed in `args`/`keywords` may have a named index."""
        return self._any_frame(args, keywords, self._index_may_be_named)

    def _update_named_columns(self, target: str, value: ast.expr) -> None:
        """Record whether the frame bound to `target` may have named columns."""
        if self._columns_may_be_named(value):
            self._named_columns.add(target)
        else:
            self._named_columns.discard(target)

    def _columns_may_be_named(self, expr: ast.expr) -> bool:
        """
        Whether the columns axis of the frame `expr` evaluates to may be
        named, or be a MultiIndex.

        `melt` then names its variable column(s) after the axis. Like
        `_index_may_be_named`, only the spine is walked. Frames built by
        DataFrame constructors from literals have an unnamed flat axis;
        frames read from files (a parquet or pickle file can store the
        name, `header=[0, 1]` reads a MultiIndex), `concat(keys=...)` and
        methods like rename_axis or set_axis may not.
        """
        while True:
            match expr:
                case ast.Call(func=func, args=args, keywords=keywords) if (
                    pandas_function := self._pandas_function(func)
                ) is not None:
                    name = pandas_function[1]
                    if name.startswith("read_") or (
                        name == "concat" and any(kw.arg == "keys" for kw in keywords)
                    ):
                        return True
                    return self._any_frame(args, keywords, self._columns_may_be_named)
                case ast.Call() if (summary := self._call_helper(expr)) is not None:
                    return summary.named_columns
                case ast.Call(func=ast.Name(id=name)) if name in self._functions:
                    return self._functions[name].named_columns
                case ast.Call(
                    func=ast.Attribute(value=inner, attr=method),
                    args=args,
                    keywords=keywords,
                ):
                    if method in _COLUMNS_AXIS_METHODS:
                        return True
                    if method in _COMBINING_METHODS and self._any_frame(
                        args, keywords, self._columns_may_be_named
                    ):
                        return True
                    expr = inner
                case ast.Attribute(attr="T"):
                    return True
                case ast.Subscript(value=inner) | ast.Attribute(value=inner):
                    expr = inner
                case ast.Name(id=name):
                    return name in self._named_columns
                case _ if (operands := _operands(expr)) is not None:
                    return any(self._columns_may_be_named(op) for op in operands)
                case _:
                    return False

    def _any_frame(
        self,
        args: list[ast.expr],
        keywords: list[ast.keyword],
        predicate: Callable[[ast.expr], bool],
    ) -> bool:
        """Whether `predicate` holds for a frame passed in `args`/`keywords`."""
        for value in [*args, *(kw.value for kw in keywords)]:
            elements = (
                value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
            )
            if any(predicate(e) for e in elements):
                return True
        return False

    def _melt_var_name_from_columns(self, call: ast.Call, offset: int) -> bool:
        """
        Whether `melt` takes its variable column name from the columns axis.

        That is when `var_name` is omitted or None. `offset` is the number
        of positional arguments before `id_vars` (1 for `pd.melt(df, ...)`).
        """
        var_name = _keyword(call, "var_name")
        if var_name is None and len(call.args) > offset + 2:
            var_name = call.args[offset + 2]
        return var_name is None or get_result(var_name, self.definitions) is None

    def _may_have_named_index(self, call: ast.Call) -> bool:
        """Whether a frame used in `call` may have a named index."""
        # The receiver, untracked as a variable when inline:
        # pd.read_parquet(...).query(...), df.rename_axis("k").query(...)
        if isinstance(call.func, ast.Attribute) and self._index_may_be_named(
            call.func.value
        ):
            return True
        return any(
            isinstance(node, ast.Name) and node.id in self._named_index
            for node in ast.walk(call)
        )

    def _try_dataframe_method(self, call: ast.expr, target: str | None) -> bool:
        """
        Attempt to detect and handle DataFrame method calls.

        Handles patterns like:
        - `df = df.assign(new_col=values)` (returns a new DataFrame)
        - `df.insert(1, "new_col", values)` (modifies `df` in place)
        - `s = df.pop("col")` (modifies `df` in place, returns a Series)
        - `df = df.assign(A=1).assign(B=2)` (method chains)

        In-place changes are applied to the source DataFrame's tracker, while
        a returned DataFrame is bound to `target`.

        Args:
            call: The expression that may be a DataFrame method call.
            target: Name the call result is assigned to, or None for a
                standalone expression statement.

        Returns:
            True if a DataFrame method was handled, False otherwise.
        """
        # Match: <frame>.method(...)
        match call:
            case ast.Call(func=ast.Attribute(value=source, attr=method_name)):
                pass
            case _:
                return False

        if method_name == "pipe" and self._helpers:
            return False
        if (grouped := self._eval_grouped(call)) is not None:
            # A GroupBy, or an aggregation (only frames are bound)
            if target is not None:
                match grouped:
                    case (_, _, Indexed(columns=frozenset() as cols)):
                        self._bind_frame(target, call, cols)
                    case _:
                        self.dfs.pop(target, None)
            return True

        tracker = None
        columns: Iterable[Label]
        if isinstance(source, ast.Name):
            tracker = self.dfs.get(source.id)
            if tracker is None:
                return False
            label, columns = source.id, tracker.columns.keys()
        else:
            # Method chain: the source is an intermediate frame
            frame = self._eval_frame(source)
            if frame is None:
                return False
            label, columns = frame

        # For df = df.drop(...), update only the removed keys. Materializing
        # and diffing two complete schemas per step is quadratic on wide frames.
        if (
            tracker is not None
            and target == label
            and DF.func_registry.get(method_name) is df_drop
            and all(
                kw.arg in ("columns", "labels", "axis", "errors")
                for kw in call.keywords
            )
        ):
            args, kwargs = parse_args(call.args, call.keywords, self.definitions)
            removed = drop_labels(args, kwargs)
            if removed and all(col in tracker.columns for col in removed):
                self._unshare(label).drop_known(removed)
                return True

        # The index names after an in-place call (e.g. set_index("a",
        # inplace=True)), computed from the frame before it
        inplace = _keyword(call, "inplace")
        index = (
            self._known_index(call)
            if tracker is not None and inplace is not None
            else None
        )
        result = self._call_method(label, columns, call, method_name)
        if result is None:
            return False
        original_df, updated_df, returned_df = result

        if tracker is not None:
            if updated_df is None:
                # Changed in place in a way we can't follow: stop tracking
                self._untrack(label)
            elif updated_df.columns != original_df.columns:
                tracker.set_columns(updated_df.columns)
            if updated_df is not None and not (
                inplace is None
                or (isinstance(inplace, ast.Constant) and inplace.value is False)
            ):
                tracker.index = index

        if target is None:
            return True

        if returned_df is not None:
            self._bind_frame(target, call, returned_df.columns)
        else:
            # The target now holds a non-DataFrame result (e.g. a Series or
            # None); stop tracking it so it can't produce false positives.
            self.dfs.pop(target, None)
        return True

    def visit_Call(self, node: ast.Call) -> None:
        """
        Check DataFrame method calls in any expression position.

        Calls not already handled as a statement or assignment, such as
        `return df.drop(columns="X")` or `print(df.sort_values("X"))`, are
        evaluated so errors in their arguments are reported. Their in-place
        effects are not applied, which keeps the frame a superset.

        Args:
            node: The call AST node.
        """
        if self._helpers and (
            isinstance(node.func, ast.Name)
            and node.func.id in self._helpers
            or isinstance(node.func, ast.Attribute)
            and node.func.attr == "pipe"
        ):
            # Python evaluates the receiver and arguments before the body
            # can mutate any frame referenced by those expressions.
            self.generic_visit(node)
            self._call_helper(node)
            return
        # A scalar selection on a named frame produces a Series. Visiting
        # its children checks the label. An enclosing chain can still ask
        # _eval_grouped for the result of e.g. value_counts().
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Subscript)
            and isinstance(node.func.value.value, ast.Name)
            and isinstance(node.func.value.slice, ast.Constant)
        ):
            self.generic_visit(node)
            return
        if (
            isinstance(node.func, ast.Attribute)
            and id(node) not in self._evaluated_calls
            and self._is_frame_root(_root_name(node))
        ):
            # Only chains rooted at a tracked frame or pandas can produce a
            # frame; skipping the rest is cheap (np.where(...), s.str.lower())
            self._eval_frame(node)
        self.generic_visit(node)

    def _apply_unpacked_column_assignment(self, target: ast.Tuple | ast.List) -> None:
        """
        Add the columns written by `df["a"], df["b"] = ...`.

        The targets are writes, so they're excluded from read validation.
        """
        for element in target.elts:
            if isinstance(element, ast.Starred):
                element = element.value
            ref = extract_single_column_ref(element)
            if ref is None:
                continue
            tracker = self.dfs.get(ref.df_name)
            if tracker is None:
                continue
            for column in ref.col_names:
                tracker.try_add(column)
            self._skip_subscripts.add(id(ref.node))

    def _apply_dynamic_column_assignment(self, target: ast.expr) -> None:
        """
        Handle `df[key] = ...` where `key` isn't a literal label.

        A key that resolves to labels through definitions (`name = "x"`)
        adds them. A key derived from the frame itself (a boolean row mask
        like `df[df["A"] > 0] = 0`) adds no columns. Any other key (a loop
        variable, a call) may add any column, so the frame stops being
        tracked.
        """
        match target:
            case ast.Subscript(value=ast.Name(id=df_name), slice=key):
                pass
            case _:
                return
        tracker = self.dfs.get(df_name)
        if tracker is None:
            return

        if (loop := self._loop_labels_of(key)) is not None:
            # for c in ["a", "b"]: df[c] = ...: every label is added by some
            # iteration (or none, if the loop never runs); see _widen_for_loop
            if loop is not self._widened_labels:
                for column in loop.labels:
                    tracker.try_add(column)
            return

        labels = get_result(key, self.definitions)
        if is_label(labels):
            labels = [labels]
        if isinstance(labels, list) and labels and all(is_label(c) for c in labels):
            for column in labels:
                if is_label(column):
                    tracker.try_add(column)
        elif not _references_name(key, df_name):
            self._untrack(df_name)

    def _apply_indexer_assignment(self, target: ast.expr) -> None:
        """
        Add the columns created by `df.loc[rows, cols] = ...` or `df.at[i, col] = ...`.

        pandas enlarges the frame with new column labels. A slice (`:`)
        selects existing columns. A selector that can't be resolved may add
        unknown columns, so the frame stops being tracked, unless it is
        derived from the frame itself (e.g. a mask over `df.columns`).
        """
        match target:
            case ast.Subscript(
                value=ast.Attribute(value=ast.Name(id=df_name)),
                slice=ast.Tuple(elts=[_, col_selector]),
            ):
                pass
            case _:
                return
        tracker = self.dfs.get(df_name)
        if tracker is None or isinstance(col_selector, ast.Slice):
            return

        if (loop := self._loop_labels_of(col_selector)) is not None:
            # Like df[c] = ... (see _apply_dynamic_column_assignment)
            if loop is not self._widened_labels:
                for column in loop.labels:
                    tracker.try_add(column)
            return

        labels = get_result(col_selector, self.definitions)
        if is_label(labels):
            labels = [labels]
        if isinstance(labels, list) and all(is_label(c) for c in labels):
            for column in labels:
                if is_label(column):
                    tracker.try_add(column)
        elif not _references_name(col_selector, df_name):
            self._untrack(df_name)

    def _apply_columns_assignment(self, target: ast.expr, value: ast.expr) -> None:
        """
        Replace a frame's columns for `df.columns = [...]`.

        Names that can't be resolved statically (`df.columns.str.lower()`,
        a comprehension, ...) stop tracking the frame. A length mismatch
        raises at runtime, but isn't reported: the tracked columns can be a
        superset of the real ones, so the count isn't reliable.
        """
        if not isinstance(target, ast.Attribute) or not isinstance(
            target.value, ast.Name
        ):
            return
        df_name = target.value.id
        tracker = self.dfs.get(df_name)
        if tracker is None:
            return

        names = get_result(value, self.definitions)
        if isinstance(names, list) and all(is_label(n) for n in names):
            tracker.set_columns({n for n in names if is_label(n)})
            # A new flat, unnamed columns axis
            self._named_columns.discard(df_name)
        else:
            self._untrack(df_name)

    def _aliases(self, name: str) -> list[str]:
        """
        The other names bound to the same frame as `name` (`df2 = df`).

        Aliases share one tracker, so in-place changes through any of them
        (`df2["b"] = 1`, `del df2["a"]`) apply to all.
        """
        tracker = self.dfs.get(name)
        if tracker is None:
            return []
        return [n for n, t in self.dfs.items() if t is tracker and n != name]

    def _with_aliases(self, names: set[str]) -> set[str]:
        """`names` and the aliases of the frames among them."""
        trackers = {id(t) for n in names if (t := self.dfs.get(n)) is not None}
        if not trackers:
            return names
        return names | {n for n, t in self.dfs.items() if id(t) in trackers}

    def _untrack(self, name: str) -> None:
        """Stop tracking a frame changed in place in an unknown way, under every name."""
        for alias in self._aliases(name):
            del self.dfs[alias]
        self.dfs.pop(name, None)

    def _unshare(self, name: str) -> "Tracker[Strict] | Tracker[Relaxed]":
        """
        The tracker of `name`, made its own when `name` is rebound to a new
        frame derived from the old one (`df = df[mask]`), so the aliases
        keep the old frame.
        """
        tracker = self.dfs[name]
        if self._aliases(name):
            tracker = self.dfs[name] = tracker.copy()
        return tracker

    def _mark_named(self, flags: set[str], name: str) -> None:
        """Flag the axis of a frame named in place, under every name."""
        flags.add(name)
        flags.update(self._aliases(name))
        if flags is self._named_index and (tracker := self.dfs.get(name)):
            # Its index names aren't known anymore
            tracker.index = None

    def _bind_alias(self, target: str, source: str) -> None:
        """Make `target` refer to the same object as `source` (`df2 = df`)."""
        tracker = self.dfs.get(source)
        if tracker is None:
            self.dfs.pop(target, None)
        else:
            self.dfs[target] = tracker
        value = self.definitions.get(source, _MISSING)
        if value is _MISSING:
            self.definitions.pop(target, None)
        else:
            self.definitions[target] = value
        for flags in (self._named_index, self._named_columns):
            if source in flags:
                flags.add(target)
            else:
                flags.discard(target)

    def _bind_unpacked(self, target: ast.Tuple | ast.List, value: ast.expr) -> None:
        """
        Rebind the names of an unpacking target (`x, y = df, other`).

        Names unpacked from tracked frames in a literal tuple become their
        aliases; the right-hand side is evaluated before anything is bound
        (`df, df2 = df2, df` swaps). Other names hold unknown values now.
        """
        sources: list[ast.expr | None] = [None] * len(target.elts)
        if (
            isinstance(value, (ast.Tuple, ast.List))
            and len(value.elts) == len(target.elts)
            and not any(isinstance(e, ast.Starred) for e in value.elts)
        ):
            sources = list(value.elts)
        # (name, (tracker, may have a named index, named columns) or None)
        bound: list[tuple[str, tuple[Any, bool, bool] | None]] = []
        for element, source in zip(target.elts, sources, strict=True):
            if not isinstance(element, ast.Name):
                names: set[str] = set()
                _collect_target_names(element, names)
                bound.extend((name, None) for name in names)
                continue
            frame = None
            if isinstance(source, ast.Name) and source.id in self.dfs:
                frame = (
                    self.dfs[source.id],
                    source.id in self._named_index,
                    source.id in self._named_columns,
                )
            bound.append((element.id, frame))
        for name, frame in bound:
            self.definitions.pop(name, None)
            if frame is None:
                self.dfs.pop(name, None)
                continue
            self.dfs[name] = frame[0]
            for flags, named in (
                (self._named_index, frame[1]),
                (self._named_columns, frame[2]),
            ):
                if named:
                    flags.add(name)
                else:
                    flags.discard(name)

    def visit_If(self, node: ast.If) -> None:
        """
        Visit each branch from the same incoming state, then merge the results.

        A frame's columns after the `if` are the union of its columns in every
        branch that can fall through (a missing `else` is an empty branch). A
        frame that isn't tracked in all of them is not tracked afterwards, as
        its schema is unknown. Branches that certainly don't reach the code
        after the `if` (a `return`, or a `raise` outside any try/with) are
        left out of the merge; see `_branch_exits`. Diagnostics inside a
        branch are reported against that branch's own state.

        Only names mentioned in the branches (and their aliases, which
        in-place changes affect) can change, so only those are saved,
        restored and merged.

        Args:
            node: The if statement AST node.
        """
        self.visit(node.test)
        branches = (node.body, node.orelse)
        names = self._with_aliases(
            {
                child.id
                for branch in branches
                for stmt in branch
                for child in ast.walk(stmt)
                if type(child) is ast.Name
            }
        )
        before = self._save_state(names)
        outcomes = []
        for branch in branches:
            self._load_state(names, before)
            for stmt in branch:
                self.visit(stmt)
            outcomes.append((self._branch_exits(branch), self._save_state(names)))

        # Branches that exit don't flow on; if none flows on, the code after
        # the `if` is unreachable and any merge will do
        live = [state for exits, state in outcomes if not exits] or [
            state for _, state in outcomes
        ]
        self._merge_states(names, before, live)

    def _save_state(self, names: set[str]) -> _State:
        """The trackers, definitions and named-axis flags of `names`."""
        return (
            {name: self.dfs.get(name) for name in names},
            {name: self.definitions.get(name, _MISSING) for name in names},
            names & self._named_index,
            names & self._named_columns,
        )

    def _load_state(self, names: set[str], state: _State) -> None:
        """
        Make `state` current for `names`, with copies of its trackers.

        Aliases (names sharing a tracker) share the copy.
        """
        dfs, definitions, named = self.dfs, self.definitions, self._named_index
        trackers, values, named_names, named_columns_names = state
        copies: dict[int, Tracker[Strict] | Tracker[Relaxed]] = {}
        for name, tracker in trackers.items():
            if tracker is None:
                dfs.pop(name, None)
            elif (copy := copies.get(id(tracker))) is not None:
                dfs[name] = copy
            else:
                dfs[name] = copies[id(tracker)] = tracker.copy()
        for name, value in values.items():
            if value is _MISSING:
                definitions.pop(name, None)
            else:
                definitions[name] = value
        named -= names
        named |= named_names
        self._named_columns -= names
        self._named_columns |= named_columns_names

    def _merge_states(
        self, names: set[str], before: _State, states: list[_State]
    ) -> None:
        """
        Make the merge of the alternative `states` of `names` current.

        A frame keeps the union of its columns, if it's tracked in every
        state; `before`'s tracker (the one held before the alternatives
        diverged) is reused. Names stay aliases if they are in every state.
        A definition is kept if it's the same in every state, and an index
        or columns axis may be named if it may be in any.
        """
        dfs, definitions, named = self.dfs, self.definitions, self._named_index
        named_columns = self._named_columns
        named -= names
        named_columns -= names
        # Names by the trackers they have in each state: aliases throughout
        groups: dict[tuple[int, ...], list[str]] = {}
        # (state index, tracker id) of names untracked in some state only
        dropped: set[tuple[int, int]] = set()
        for name in names:
            trackers = [state[0][name] for state in states]
            dfs.pop(name, None)
            if None not in trackers:
                groups.setdefault(tuple(map(id, trackers)), []).append(name)
            else:
                dropped.update(
                    (index, id(t)) for index, t in enumerate(trackers) if t is not None
                )

            values = [state[1][name] for state in states]
            definitions.pop(name, None)
            first = values[0]
            if first is not _MISSING and all(
                value is first or (value is not _MISSING and value == first)
                for value in values
            ):
                definitions[name] = first
        for state in states:
            named |= state[2]
            named_columns |= state[3]

        # Names that are aliases in some states only may or may not see each
        # other's in-place changes afterwards: they stop being tracked. So do
        # aliases, in some state, of a name that isn't tracked afterwards
        owners: dict[tuple[int, int], tuple[int, ...]] = {}
        partial: set[tuple[int, ...]] = set()
        for key in groups:
            for index, tracker_id in enumerate(key):
                owner = owners.setdefault((index, tracker_id), key)
                if owner != key:
                    partial.update((owner, key))
                if (index, tracker_id) in dropped:
                    partial.add(key)
        reused: set[int] = set()
        for key, group in sorted(groups.items(), key=lambda item: min(item[1])):
            if key in partial:
                continue
            # Tracked in every state (see `groups`)
            outcomes = [t for state in states if (t := state[0][group[0]]) is not None]
            columns = self._merge_trackers(outcomes)
            # `before`'s tracker is reused, so the enclosing function scope
            # can still recognise it (see `_visit_scope`), unless aliases
            # split up and another group got it
            base = before[0][group[0]]
            if base is None or id(base) in reused:
                base = outcomes[0]
            if columns is None or base.mode != outcomes[0].mode:
                # Outcomes of different modes can't be combined
                continue
            reused.add(id(base))
            orders = {t.order for t in outcomes}
            base.order = orders.pop() if len(orders) == 1 else None
            base.columns = columns
            indexes = {t.index for t in outcomes}
            base.index = indexes.pop() if len(indexes) == 1 else None
            for name in group:
                dfs[name] = base

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        """
        Visit a for loop; see `_visit_loop_body`.

        A target taking each label of a known collection (`for c in ["a",
        "b"]`, see `_loop_target`) is a `LoopLabels` in the body: `df[c] =
        ...` adds every label (each is added by some iteration), and reads
        `df[c]` check every label, unless the body may skip them for some
        (see `_reads_every_label`). The body is visited once, from the
        widened state any iteration may start in, so a column added by an
        earlier iteration (`df[c] = 1; df[c]`) isn't reported, and the state
        after the loop has every added label. A loop over an empty literal
        doesn't run: the state after it is the state before.
        """
        loop = self._loop_target(node.iter, node.target)
        # The body may change the items (`for row in rows: row["x"] = 1`),
        # unless they are labels
        if loop is None or not isinstance(node.iter, ast.Name):
            self._forget_mutated(node.iter)
        self.visit(node.iter)
        self.visit(node.target)
        # The target takes each item in turn: whatever it was before, its
        # value is unknown in the body (`for name in cols: df[name] = 1`),
        # and a frame it held is no longer its frame (`for df2 in frames:`
        # rebinds an alias of df, without changing df)
        targets: set[str] = set()
        _collect_target_names(node.target, targets)
        for name in targets:
            self._forget(name)
        if loop is None:
            self._visit_loop_body(node.body)
        else:
            name, labels = loop
            checked = _reads_every_label(node.body, {name}, self.dfs)
            loop_labels = LoopLabels(tuple(labels), checked=checked)
            self.definitions[name] = loop_labels
            if labels:
                self._visit_loop_body(node.body, loop_labels)
            else:
                # Never runs: visited like an `if` branch that isn't taken
                names = self._with_aliases(
                    {
                        c.id
                        for s in node.body
                        for c in ast.walk(s)
                        if type(c) is ast.Name
                    }
                    | {name}
                )
                before = self._save_state(names)
                self._load_state(names, before)
                self._visit_loop_body(node.body)
                self._merge_states(names, before, [before])
            if isinstance(self.definitions.get(name), LoopLabels):
                # The last label, or its value before an empty loop
                del self.definitions[name]
        for stmt in node.orelse:
            self.visit(stmt)

    visit_AsyncFor = visit_For

    def visit_While(self, node: ast.While) -> None:
        """
        Visit a while loop; see `_visit_loop_body`.

        Walrus targets in the test (`while (chunk := read()) is not None`)
        are rebound before every iteration and after the last one, from
        states that aren't followed, so they are unknown after the body.
        """
        self.visit(node.test)
        self._visit_loop_body(node.body)
        for name in _walrus_targets(node.test):
            self._forget(name)
        for stmt in node.orelse:
            self.visit(stmt)

    def _visit_loop_body(
        self, body: list[ast.stmt], labels: LoopLabels | None = None
    ) -> None:
        """
        Visit a loop body, starting from the state any iteration may start in.

        A later iteration sees what earlier ones did, e.g. a column the
        first iteration adds in an `if` branch that a later one reads in
        the `else`. So the body is first visited quietly, and what it does
        is merged into the state before the loop, like the branches of an
        `if` (an iteration may or may not have run). The body is then
        visited for real from that widened state, reporting each problem
        once.

        A quiet pass from which a write failed (a missing dependency) is
        repeated from the widened state, up to `_LOOP_PASSES` times, since
        the column may exist on a later iteration. Only the outermost loop
        does quiet passes, which already cover the loops nested in it, so
        nesting doesn't multiply the cost.

        `labels` are those of the loop's target, if known (see visit_For).
        """
        if self._loop_depth == 0:
            self._widen_for_loop(body, labels)
        self._loop_depth += 1
        try:
            for stmt in body:
                self.visit(stmt)
        finally:
            self._loop_depth -= 1

    def _widen_for_loop(
        self, body: list[ast.stmt], labels: LoopLabels | None = None
    ) -> None:
        """
        Widen the current state with the effects of `body`; see `_visit_loop_body`.

        Columns the loop adds with its target's `labels` (`for c in ["a",
        "b"]: df[c] = df[c] * 2`) aren't part of the widening when every
        iteration runs the whole body (`labels.checked`): an iteration only
        adds its own label, so a read of `df[c]` before the assignment fails
        for a label missing before the loop. Reads of the other labels
        (`df["a"]`) fail in the first iteration then.
        """
        nodes = [child for stmt in body for child in ast.walk(stmt)]
        names = {child.id for child in nodes if type(child) is ast.Name}
        if names.isdisjoint(self.dfs):
            # Loops that don't mention a tracked frame can't widen one
            return
        names = self._with_aliases(names)
        node_ids = {id(child) for child in nodes}
        current = self._save_state(names)
        self._loop_depth += 1
        saved_labels = self._widened_labels
        self._widened_labels = labels if labels is not None and labels.checked else None
        try:
            for _ in range(_LOOP_PASSES):
                mark = len(self.diagnostics)
                self._load_state(names, current)
                for stmt in body:
                    self.visit(stmt)
                after = self._save_state(names)

                # Forget the quiet pass: its diagnostics, and the per-node
                # caches that would stop the real pass from reporting them
                failed = len(self.diagnostics) > mark
                del self.diagnostics[mark:]
                for key in node_ids:
                    self._frames.pop(key, None)
                    self._calls.pop(key, None)
                    self._call_alias.pop(key, None)
                    self._grouped.pop(key, None)
                    self._evaluated_calls.discard(key)
                    self._skip_subscripts.discard(key)

                signature = _state_signature(current)
                self._merge_states(names, current, [current, after])
                current = self._save_state(names)
                if not failed or _state_signature(current) == signature:
                    break
        finally:
            self._loop_depth -= 1
            self._widened_labels = saved_labels

    def _branch_exits(self, branch: list[ast.stmt]) -> bool:
        """
        Whether control certainly doesn't reach the code after the `if`.

        Only `return`, and `raise` outside any try/with block. A `raise` that
        may be caught, `break` (continues after the loop) and `continue`
        (next iteration) can still reach code that reads the frame, so those
        branches stay in the merge; merging more outcomes only widens it.
        """
        if not branch:
            return False
        match branch[-1]:
            case ast.Return():
                return True
            case ast.Raise():
                return self._may_be_caught == 0
        return False

    def visit_Try(self, node: ast.Try | ast.TryStar) -> None:
        """
        Visit a try statement, merging the states it may end in.

        The body may be interrupted after any statement, so each handler
        starts from the merge of the states at every point of the body
        (before it, and after each statement, nested ones included). The
        `else` block continues from the end of the body. After the
        statement, the state is the merge of the body-and-else outcome and
        each handler's, leaving out those that certainly don't fall through
        (see `_branch_exits`; a `raise` in a handler or `else` isn't caught
        by the same try).

        `finally` may run from any state reached in the statement, so it's
        checked from the merge of all of them. The state after it is that of
        a quiet visit of `finally` from the outcomes that fall through.

        Args:
            node: The try statement AST node.
        """
        names = {child.id for child in ast.walk(node) if type(child) is ast.Name}
        names.update(h.name for h in node.handlers if h.name is not None)
        before = self._save_state(names)
        self._load_state(names, before)
        reached: list[_State] = []
        self._add_try_state(names, reached)
        self._try_states.append((names, reached))
        try:
            self._may_be_caught += 1
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                self._may_be_caught -= 1
            in_body = list(reached)

            for stmt in node.orelse:
                self.visit(stmt)
            exits = self._branch_exits(node.body) or self._branch_exits(node.orelse)
            outcomes = [(exits, self._save_state(names))]

            if node.handlers:
                self._merge_states(names, before, in_body)
                caught = self._save_state(names)
            for handler in node.handlers:
                self._load_state(names, caught)
                if handler.name is not None:
                    # `except E as e` rebinds e
                    self.dfs.pop(handler.name, None)
                    self.definitions.pop(handler.name, None)
                    self._functions.pop(handler.name, None)
                self.visit(handler)
                outcomes.append(
                    (self._branch_exits(handler.body), self._save_state(names))
                )
        finally:
            self._try_states.pop()

        live = [state for exits, state in outcomes if not exits] or [
            state for _, state in outcomes
        ]
        self._merge_states(names, before, live)
        if node.finalbody:
            self._visit_finally(node.finalbody, names, before, reached)

    visit_TryStar = visit_Try

    def _visit_finally(
        self,
        finalbody: list[ast.stmt],
        names: set[str],
        before: _State,
        reached: list[_State],
    ) -> None:
        """
        Visit a `finally` block; see `visit_Try`.

        The current state is that after the rest of the try statement. The
        block is first visited quietly from it to find the state afterwards,
        then for real from the merge of every state in `reached`.
        """
        mark = len(self.diagnostics)
        for stmt in finalbody:
            self.visit(stmt)
        after: list[_State] = []
        self._add_try_state(names, after)

        # Forget the quiet pass, as in _widen_for_loop
        del self.diagnostics[mark:]
        for stmt in finalbody:
            for child in ast.walk(stmt):
                key = id(child)
                self._frames.pop(key, None)
                self._calls.pop(key, None)
                self._call_alias.pop(key, None)
                self._grouped.pop(key, None)
                self._evaluated_calls.discard(key)
                self._skip_subscripts.discard(key)

        self._merge_states(names, before, reached)
        for stmt in finalbody:
            self.visit(stmt)
        self._merge_states(names, before, after)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        """Visit a with statement, where a `raise` may be caught."""
        self._may_be_caught += 1
        try:
            self.generic_visit(node)
        finally:
            self._may_be_caught -= 1

    visit_AsyncWith = visit_With

    def visit_Match(self, node: ast.Match) -> None:
        """
        Visit each case from the state after the subject, then merge them.

        Outcomes merge like the branches of an `if` (see `visit_If`). Unless
        a case always matches (`case _:` or a bare capture, without guard),
        no case may match, and the state before the cases is merged too.

        A failing guard or a later sub-pattern may leave names bound by an
        earlier pattern, so every name any pattern captures is forgotten
        before the cases.

        Args:
            node: The match statement AST node.
        """
        self.visit(node.subject)
        captured = {
            child.name
            for case in node.cases
            for child in ast.walk(case.pattern)
            if isinstance(child, (ast.MatchAs, ast.MatchStar)) and child.name
        } | {
            child.rest
            for case in node.cases
            for child in ast.walk(case.pattern)
            if isinstance(child, ast.MatchMapping) and child.rest
        }
        for name in captured:
            self._bound.add(name)
            self._functions.pop(name, None)
            self.dfs.pop(name, None)
            self.definitions.pop(name, None)

        names = captured | {
            child.id
            for case in node.cases
            for child in ast.walk(case)
            if type(child) is ast.Name
        }
        before = self._save_state(names)
        outcomes = []
        for case in node.cases:
            self._load_state(names, before)
            self.visit(case.pattern)
            if case.guard is not None:
                self.visit(case.guard)
            for stmt in case.body:
                self.visit(stmt)
            outcomes.append((self._branch_exits(case.body), self._save_state(names)))

        live = [state for exits, state in outcomes if not exits]
        if not any(
            case.guard is None and _irrefutable(case.pattern) for case in node.cases
        ):
            live.append(before)
        self._merge_states(names, before, live or [state for _, state in outcomes])

    @staticmethod
    def _merge_trackers(
        trackers: "list[Tracker[Strict] | Tracker[Relaxed]]",
    ) -> dict[Label, set[Label]] | None:
        """
        The union of the columns of a frame's branch outcomes `trackers`.

        Outcomes of different modes can't be combined (None): the frame is
        dropped.
        """
        if any(tracker.mode != trackers[0].mode for tracker in trackers):
            return None
        merged: dict[Label, set[Label]] = {}
        for tracker in trackers:
            for column, dependencies in tracker.columns.items():
                merged.setdefault(column, set()).update(dependencies)
        return merged

    def visit_Expr(self, node: ast.Expr) -> None:
        """
        Handle standalone expression statements.

        Applies in-place DataFrame method calls such as
        `df.insert(0, "A", values)` or `df.rename(columns=..., inplace=True)`.

        Args:
            node: The expression statement AST node.
        """
        if (name := self._inplace_index_naming(node.value)) is not None:
            self._mark_named(self._named_index, name)
        self._try_dataframe_method(node.value, target=None)
        self._apply_inplace_axis_rename(node.value)
        self.generic_visit(node)

    def _apply_inplace_axis_rename(self, expr: ast.expr) -> None:
        """
        Record in-place renames of a frame's columns axis.

        `df.rename_axis(columns="n", inplace=True)` and
        `df.columns.set_names("n", inplace=True)` (or `.rename`).
        """
        match expr:
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id=name), attr="rename_axis")
            ):
                self._mark_named(self._named_columns, name)
            case ast.Call(
                func=ast.Attribute(
                    value=ast.Attribute(value=ast.Name(id=name), attr="columns"),
                    attr="set_names" | "rename",
                )
            ):
                self._mark_named(self._named_columns, name)

    def visit_Assign(self, node: ast.Assign) -> None:
        """
        Validate an assignment statement; see `_visit_assign`.

        Name targets (`df = (df := load()).assign(...)`, `a = b = value`)
        are bound after the value is visited (see `_assign_name`). Other
        targets (`x, df = (df := load()), 1`) may be visited first, so a
        walrus in the value rebinding them would overwrite them: such names
        become unknown.
        """
        mark = len(self._walrus_bound)
        self._visit_assign(node)
        if len(self._walrus_bound) > mark and not all(
            isinstance(target, ast.Name) for target in node.targets
        ):
            rebound = set(self._walrus_bound[mark:])
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in rebound:
                    self._forget(target.id)

    def _visit_assign(self, node: ast.Assign) -> None:
        """
        Validate assignment statements.

        Handles three types of assignments:
        1. DataFrame creation: `df = pd.read_csv(...)`
        2. DataFrame method calls: `df = df.assign(...)`
        3. Column assignments: `df['col'] = expr` or `df[['a', 'b']] = expr`

        Also tracks simple variable assignments for later resolution.

        Args:
            node: The assignment AST node to validate.

        Note:
            Successfully processed subscript nodes are added to
            `_skip_subscripts` to prevent duplicate diagnostics
            in `visit_Subscript`.
        """
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            self._assign_name(node.targets[0], node.value)
            return

        # Plain df[key] assignments cannot be axis replacements or
        # .loc/.at writes. Avoid rescanning their target for those cases.
        if len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                return self._assign_column(node)

        # df.index = ..., df.index.name = ...: the index may now be named
        for target in node.targets:
            if (name := _index_attribute_root(target)) is not None:
                self._mark_named(self._named_index, name)
            # df.columns.name = ...: melt names its variable column after it
            if (name := _columns_axis_root(target)) is not None:
                self._mark_named(self._named_columns, name)

        # Label-based indexer assignment: df.loc[rows, "col"] = v, df.at[i, "col"] = v
        if indexer_targets := [t for t in node.targets if _indexer_target(t)]:
            # The right-hand side is evaluated before the column exists
            self.generic_visit(node)
            for target in indexer_targets:
                self._apply_indexer_assignment(target)
            return

        # Replacing the schema: df.columns = ["a", "b"]
        if columns_targets := [t for t in node.targets if _columns_target(t)]:
            self.generic_visit(node)
            for target in columns_targets:
                self._apply_columns_assignment(target, node.value)
            return

        # a = b = value: bind `a`, then make `b` the same object
        if len(node.targets) > 1 and all(
            isinstance(target, ast.Name) for target in node.targets
        ):
            first, *rest = node.targets
            single = ast.Assign(targets=[first], value=node.value)
            self._visit_assign(ast.copy_location(single, node))
            for target in rest:
                assert isinstance(target, ast.Name) and isinstance(first, ast.Name)
                self.visit(target)
                self._bind_alias(target.id, first.id)
            return

        # Unpacking into columns: df["a"], df["b"] = ...
        if len(node.targets) == 1 and isinstance(
            node.targets[0], (ast.Tuple, ast.List)
        ):
            self._apply_unpacked_column_assignment(node.targets[0])
            # ... or names: df, df2 = df2, df
            self._bind_unpacked(node.targets[0], node.value)
            return self.generic_visit(node)

        # Handle column assignments: df['col'] = expr or df[['a', 'b']] = expr
        if len(node.targets) != 1:
            return self.generic_visit(node)

        self._assign_column(node)

    def _assign_column(self, node: ast.Assign) -> None:
        """Track a single column target or fall back to ordinary traversal."""
        target = node.targets[0]
        read_refs = extract(node.value)
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and (key := literal_label(target.slice)) is not None
            and (dest := self.dfs.get(target.value.id)) is not None
            and read_refs is None
        ):
            # No dependency expression. A literal target contains no reads.
            dest.try_add(key)
            self._forget_mutated(target.value)
            self.visit(node.value)
            return
        target_ref = extract_single_column_ref(target)
        if target_ref is None:
            self.generic_visit(node)
            self._apply_dynamic_column_assignment(node.targets[0])
            return

        if target_ref.df_name not in self.dfs:
            # A known variable without a tracked schema (e.g. a dict, or
            # pd.read_csv() without usecols) has nothing to check
            if not self._is_known(target_ref.df_name):
                self.diagnostics.append(diagnostic.df_is_not_declared(target_ref.node))
            return self.generic_visit(node)

        tracker = self.dfs[target_ref.df_name]

        if read_refs is not None and not all(
            isinstance(ref.node, ast.Subscript)
            or (ref.df_name in self.dfs and self._may_read_column(ref.node))
            for ref in read_refs
        ):
            # An attribute that may not be a column read (np.pi, obj.value)
            read_refs = None
        if read_refs is None:
            # Unknown RHS pattern - just add the column(s) without dependencies
            for col_name in target_ref.col_names:
                tracker.try_add(col_name)
            self._skip_subscripts.add(id(target_ref.node))
            return self.generic_visit(node)

        # Validate all referenced DataFrames exist; known variables without a
        # tracked schema are skipped
        tracked_refs = []
        for ref in read_refs:
            if ref.df_name in self.dfs:
                tracked_refs.append(ref)
            elif not self._is_known(ref.df_name):
                self.diagnostics.append(diagnostic.df_is_not_declared(ref.node))
                return self.generic_visit(node)
        # Reads on the target frame are checked here and become dependencies;
        # reads on other frames (df["c"] = other["c"]) are checked against
        # their own frame by visit_Subscript
        read_refs = [r for r in tracked_refs if r.df_name == target_ref.df_name]

        # Every column read on the right-hand side, e.g. both in df[["A", "B"]]
        read_cols = [col for ref in read_refs for col in ref.col_names]

        # Try to add the first column with dependencies, report error if missing
        if missing := tracker.try_add(target_ref.col_names[0], depends_on=read_cols):
            write_cols = target_ref.col_names
            self._report(
                target_ref.df_name,
                diagnostic.wrong_assignment(
                    write_col=(
                        write_cols[0]
                        if len(write_cols) == 1
                        else ", ".join(map(str, write_cols))
                    ),
                    missing_cols=missing,
                    write_node=target_ref.node,
                    df_name=target_ref.df_name,
                    available_cols=list(tracker.columns.keys()),
                    read_nodes=[ref.node for ref in read_refs],
                ),
            )
        else:
            # First column added successfully, add the rest
            for col_name in target_ref.col_names[1:]:
                tracker.try_add(col_name, depends_on=read_cols)

        # Mark subscripts as handled to avoid duplicate diagnostics
        self._skip_subscripts.add(id(target_ref.node))
        self._skip_subscripts.update(id(r.node) for r in read_refs)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        """
        Handle `(name := value)` like the assignment `name = value`.

        (In a comprehension, the target is then forgotten; see
        `_visit_comprehension`.)
        """
        assign = ast.Assign(targets=[node.target], value=node.value)
        self.visit_Assign(ast.copy_location(assign, node))
        self._walrus_bound.append(node.target.id)

    def _assign_name(self, target: ast.Name, value: ast.expr) -> None:
        """
        Handle `name = value`.

        The value is visited first, so reads in it are checked against the
        frames as they were before the assignment: in `df =
        df.drop(columns="a").fillna(df["a"].mean())`, `df["a"]` exists.
        """
        var_name = target.id
        # _try_dataframe_method below binds this result and applies the
        # method's effects. Visiting the outer call normally would run the
        # handler twice. Still visit nested expressions in evaluation order.
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and isinstance(value.func.value, ast.Name)
            and value.func.value.id in self.dfs
            and value.func.attr in DF.func_registry
            and value.func.attr != "groupby"
        ):
            definition: Result = Unknown
            self.generic_visit(value)
        else:
            definition = get_result(value, self.definitions)
            self.visit(value)
        self.visit(target)

        # An alias: df2 = df is the same object as df
        if isinstance(value, ast.Name) and value.id in self.dfs:
            self._bind_alias(var_name, value.id)
            return

        if (summary := self._calls.get(id(value))) is not None:
            if (source := self._call_alias.get(id(value))) is not None:
                self._bind_alias(var_name, source)
            else:
                self._bind_frame(var_name, value, summary.columns)
            return

        # DataFrame creation: df = pd.read_csv(...)
        if self._try_create_dataframe(var_name, value):
            return

        # DataFrame method calls: df = df.assign(...)
        if self._try_dataframe_method(value, target=var_name):
            return

        # Column subsets: df2 = df[["A", "B"]], row selections: df[mask],
        # operations: df2 = df * 2, windows: df2 = df.rolling(3).mean()
        if (
            isinstance(value, ast.Subscript)
            or _operands(value) is not None
            or _window_aggregation(value) is not None
        ) and (frame := self._eval_frame(value)) is not None:
            self._bind_frame(var_name, value, frame[1])
            return

        # Frames returned by functions defined in the module: df = mk()
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id in self._functions
            and (frame := self._eval_frame(value)) is not None
        ):
            self._bind_frame(var_name, value, frame[1])
            return

        # Track simple variable assignments for definition resolution. A
        # name declared global or nonlocal may be rebound by any call: its
        # value is unknown. A list of labels may be changed in place, even
        # later or through another reference, unless its name only ever
        # appears in reads (see _scan_names), which is checked when the
        # value is first used (see Pending). (Tuples are resolved as
        # TupleValue lists, but can't change. Other lists, like rows of
        # dicts, are forgotten when changed through their name; see
        # _forget_mutated.)
        if var_name in self._declared:
            definition = Unknown
        elif type(definition) is list and all(is_label(v) for v in definition):
            scope = self._scope_of(var_name)
            definition = Pending(
                definition,
                ("escaped", var_name, id(scope)),
                partial(_not, partial(self._escaped, var_name, scope)),
            )
        self.definitions[var_name] = definition
        # The value couldn't be evaluated. Rebinding a tracked frame to an
        # unrelated value (df = load(), df = pd.get_dummies(df), df =
        # clean(df)) or through a step that may change the columns (df =
        # df.T, df = df[mask].rename(columns=str.upper), df = df.pipe(f))
        # makes its schema stale. Values keeping a subset of the columns
        # (df = df[mask].dropna(), df = df.fillna(0) * 2) keep being
        # tracked; see _keeps_columns.
        if var_name in self.dfs and not _keeps_columns(value, var_name):
            del self.dfs[var_name]
        elif var_name in self.dfs:
            # A new object (df = df[mask]): its aliases keep the old one.
            # Unless it may be the same object (df = df if c else
            # df.dropna()): sharing changes keeps every name's columns a
            # superset of the real ones
            if not _may_be_itself(value, var_name):
                self._unshare(var_name)
            # Its index names aren't known (e.g. df = df.groupby("k").first())
            self.dfs[var_name].index = None
            if self._index_may_be_named(value):
                self._named_index.add(var_name)
            if self._columns_may_be_named(value):
                self._named_columns.add(var_name)

    def visit_Delete(self, node: ast.Delete) -> None:
        """
        Handle column removal via the `del` statement.

        Handles `del df['col']` and `del df['a'], df['b']`, removing the
        columns from the tracked DataFrame.

        Args:
            node: The delete statement AST node.
        """
        for target in node.targets:
            ref = extract_single_column_ref(target)
            if ref is None:
                continue
            tracker = self.dfs.get(ref.df_name)
            if tracker is None:
                continue
            if missing := [c for c in ref.col_names if c not in tracker.columns]:
                self._report(
                    ref.df_name,
                    diagnostic.missing_columns(
                        action="del",
                        missing_cols=missing,
                        node=ref.node,
                        df_name=ref.df_name,
                        available_cols=list(tracker.columns),
                    ),
                )
            tracker.set_columns(tracker.columns.keys() - ref.col_names)
            # Not a read: don't validate the deleted column afterwards
            self._skip_subscripts.add(id(ref.node))
        self.generic_visit(node)

    def _loop_labels_of(self, key: ast.expr) -> LoopLabels | None:
        """The labels of a loop variable taking known labels (see visit_For)."""
        if isinstance(key, ast.Name):
            value = self._definition(key.id)
            if isinstance(value, LoopLabels):
                return value
        return None

    def _key_labels(self, key: ast.expr) -> list[Label] | None:
        """
        The labels a non-literal single-column key stands for.

        That is an f-string whose parts are known (`f"c_{i}"`), a name
        holding a label (`c = "a"`), or a loop variable taking known labels
        (`for c in ["a", "b"]`), each of which is read by some iteration,
        unless the loop may skip the read for some (see `LoopLabels`).
        """
        match key:
            case ast.JoinedStr():
                value = get_result(key, self.definitions)
            case ast.Name(id=name):
                value = self._definition(name)
            case _:
                return None
        if is_label(value):
            return [value]
        if isinstance(value, LoopLabels) and value.checked:
            return list(value.labels)
        return None

    def _named_list(self, key: ast.expr) -> list[Label] | None:
        """
        The labels of a name holding a list of labels (`cols = ["a", "b"]`),
        used as a key selecting columns (`df[cols]`).

        Not tuples (resolved as `TupleValue`): a tuple is a single key
        (`df[("a", "b")]` is the column `("a", "b")`). A list that may be
        changed in place has no definition (see `_assign_name`).
        """
        if not isinstance(key, ast.Name):
            return None
        value = self._definition(key.id)
        if type(value) is list and all(is_label(v) for v in value):
            return value
        return None

    def _check_key_read(self, node: ast.Subscript) -> None:
        """Validate `df[key]`, with a key that resolves (see `_key_labels`)."""
        match node:
            case ast.Subscript(value=ast.Name(id=name), slice=key, ctx=ast.Load()):
                pass
            case _:
                return
        tracker = self.dfs.get(name)
        if tracker is None or (labels := self._key_labels(key)) is None:
            return
        for label in labels:
            if (missing := tracker.try_get(label)) is not None:
                self._report(
                    name,
                    diagnostic.wrong_read(
                        col_name=missing,
                        node=node,
                        df_name=name,
                        available_cols=list(tracker.columns.keys()),
                    ),
                )

    def _check_chained_read(self, node: ast.Subscript) -> None:
        """
        Validate a single-column read on a method chain, e.g. `df.assign(A=1)["A"]`.

        Args:
            node: The subscript AST node whose value is a call.
        """
        col_name = literal_label(node.slice)
        col_names = [col_name] if col_name is not None else None
        if col_names is None:
            col_names = self._key_labels(node.slice)
        if col_names is None:
            return

        frame = self._eval_frame(node.value)
        if frame is None:
            return
        label, columns = frame
        root = _root_name(node.value)
        if root is None and (operands := _operands(node.value)) is not None:
            # (df + other)["a"]: quiet if any frame is
            roots = [_root_name(op) for op in operands]
            root = next((r for r in roots if r in self._quiet), roots[0])
        for col_name in col_names:
            if col_name in columns:
                continue
            self._report(
                root,
                diagnostic.wrong_read(
                    col_name=col_name,
                    node=node,
                    df_name=label,
                    available_cols=list(columns),
                ),
            )

    def visit_Subscript(self, node: ast.Subscript) -> None:
        """
        Validate a column read operation.

        Handles read access of the form `df['col']` in any context
        (function calls, expressions, etc.). Validates that:

        1. The DataFrame is declared
        2. The column exists on the DataFrame

        Skips processing for:
        - Subscripts already handled in `visit_Assign`
        - Non-column subscripts (e.g., `list[0]`)

        Args:
            node: The subscript AST node to validate.
        """
        # A literal key on a plain name has no nested expressions to
        # analyze. Validate directly without allocating a ColumnRef.
        if type(node.value) is ast.Name and type(node.slice) is ast.Constant:
            name = node.value.id
            if type(node.ctx) is not ast.Load:
                self._forget_mutated(node.value)
            elif id(node) not in self._skip_subscripts and name in self.dfs:
                label = literal_label(node.slice)
                tracker = self.dfs[name]
                if label is not None and tracker.try_get(label) is not None:
                    self._report(
                        name,
                        diagnostic.wrong_read(
                            col_name=label,
                            node=node,
                            df_name=name,
                            available_cols=list(tracker.columns),
                        ),
                    )
            return

        if type(node.ctx) is not ast.Load:
            # rows["x"] = 1, del rows[0]: the container changes in place
            self._forget_mutated(node.value)

        # Skip if already handled in visit_Assign
        if id(node) in self._skip_subscripts:
            return self.generic_visit(node)

        # A scalar read: df.at[row, "A"] raises KeyError unless "A" is a
        # column (whatever the index, even a MultiIndex)
        match node:
            case ast.Subscript(
                value=ast.Attribute(value=inner, attr="at"),
                slice=ast.Tuple(elts=[_, column]),
                ctx=ast.Load(),
            ) if (
                labels := (
                    [label]
                    if (label := literal_label(column)) is not None
                    else self._key_labels(column)
                )
            ) is not None:
                # Also a name or loop variable holding labels (see _key_labels)
                if (frame := self._eval_frame(inner)) is not None:
                    self._select_labels(frame, labels, node, ".at[...]")
                return self.generic_visit(node)

        # Selections on a GroupBy: df.groupby("k")[["a", "b"]]
        if isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Call):
            self._eval_grouped(node)

        # Column subsets: df[["A", "B"]], df.loc[:, ["A"]] (validated while
        # evaluating). Only reads: assigning to df.loc[:, [...]] may add columns.
        if isinstance(node.ctx, ast.Load) and (
            isinstance(node.slice, ast.List)
            or (
                type(node.slice) is ast.Name
                and self._named_list(node.slice) is not None
            )
            or (
                isinstance(node.slice, ast.Tuple)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "loc"
            )
        ):
            self._eval_frame(node)
            return self.generic_visit(node)

        # Chained read: df.assign(A=1)["A"], (df := load(...))["A"],
        # df[df["A"] > 0]["B"] (not df[mask]["B"] = 1, which sets a column on
        # a copy)
        if isinstance(node.value, (ast.Call, ast.NamedExpr)) or (
            isinstance(node.ctx, ast.Load)
            and (
                (isinstance(node.value, ast.Subscript) and _row_mask(node.value.slice))
                or _operands(node.value) is not None
            )
        ):
            self._check_chained_read(node)
            return self.generic_visit(node)

        ref = extract_single_column_ref(node)
        if ref is None:
            if type(node.slice) in (ast.Name, ast.JoinedStr):
                self._check_key_read(node)
            return self.generic_visit(node)

        if ref.df_name not in self.dfs:
            # DataFrame not declared - might be a non-DataFrame subscript, skip silently
            return self.generic_visit(node)

        tracker = self.dfs[ref.df_name]

        # Only validate single-column reads for now
        if len(ref.col_names) != 1:
            return self.generic_visit(node)

        # Not a truthiness test: column 0 is a valid missing label
        if (missing := tracker.try_get(ref.col_names[0])) is not None:
            self._report(
                ref.df_name,
                diagnostic.wrong_read(
                    col_name=missing,
                    node=ref.node,
                    df_name=ref.df_name,
                    available_cols=list(tracker.columns.keys()),
                ),
            )

        self.generic_visit(node)


if __name__ == "__main__":
    file_path = "example.py"
    py = """
import pandas as pd

df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
df['C'] = df['A'] + df['B']
df['D'] = df['X']  # Error: X doesn't exist
df['E'] = df['A']
print(df['Y'])  # Error: Y doesn't exist
    """

    checker = Checker.check(py)
    for diag in checker.diagnostics:
        print(format_diagnostic(diag, file_path))
