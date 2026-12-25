"""Find how names are used, to know which hold constant labels."""

import ast
import dataclasses
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from frame_check_core.analysis.syntax import _collect_target_names
from frame_check_core.labels import Label, literal_label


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


def _references_any(node: ast.AST, names: set[str]) -> bool:
    """Check whether any of `names` is used anywhere inside `node`."""
    return any(
        isinstance(child, ast.Name) and child.id in names for child in ast.walk(node)
    )
