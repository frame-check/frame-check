"""Small questions about the syntax of the checked code."""

import ast
from collections.abc import Callable, Iterable
from typing import Any

from frame_check_core.labels import Label, literal_label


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


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    """The value of keyword argument `name` of `call`, if passed."""
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _full_slice(expr: ast.expr) -> bool:
    """Whether `expr` is a bare `:` slice."""
    match expr:
        case ast.Slice(lower=None, upper=None, step=None):
            return True
    return False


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


def _may_be_itself(expr: ast.expr, name: str) -> bool:
    """Whether `expr` may evaluate to the object `name` holds (`df if c else x`)."""
    match expr:
        case ast.Name(id=other):
            return other == name
        case ast.IfExp(body=body, orelse=orelse):
            return _may_be_itself(body, name) or _may_be_itself(orelse, name)
    return False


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


def _not(condition: Callable[[], bool]) -> bool:
    return not condition()


def _names_in(nodes: Iterable[ast.AST]) -> set[str]:
    """The names used anywhere in `nodes`."""
    names: set[str] = set()
    # Like ast.walk, but quicker, as this runs for every branch
    pending: list[Any] = list(nodes)
    while pending:
        node = pending.pop()
        cls = type(node)
        if cls is ast.Name:
            names.add(node.id)
        elif cls is ast.Attribute:
            pending.append(node.value)
        elif cls is ast.Call:
            pending.append(node.func)
            pending += node.args
            pending += node.keywords
        elif cls is ast.Subscript:
            pending.append(node.value)
            pending.append(node.slice)
        elif cls is ast.BinOp:
            pending.append(node.left)
            pending.append(node.right)
        elif cls is not ast.Constant:
            for field in node._fields:
                value = getattr(node, field, None)
                if type(value) is list:
                    pending += [item for item in value if isinstance(item, ast.AST)]
                elif isinstance(value, ast.AST):
                    pending.append(value)
    return names


def _references_name(node: ast.AST, name: str) -> bool:
    """Check whether `name` is used anywhere inside `node`."""
    return any(
        isinstance(child, ast.Name) and child.id == name for child in ast.walk(node)
    )


# Nodes binding names, besides ast.Name (see _binding_counts)
_BINDING_NODES = frozenset(
    {
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.arg,
        ast.Import,
        ast.ImportFrom,
        ast.Global,
        ast.Nonlocal,
        ast.ExceptHandler,
        ast.MatchAs,
        ast.MatchStar,
        ast.MatchMapping,
    }
)


def _binding_counts(tree: ast.AST) -> tuple[dict[str, int], set[str]]:
    """
    How many times each name is bound (or declared global or nonlocal)
    anywhere in `tree`, and the names declared global or nonlocal.
    """
    counts: dict[str, int] = {}
    declared: set[str] = set()
    # Like ast.walk, but quicker: most nodes have no names
    pending: list[Any] = [tree]
    while pending:
        node = pending.pop()
        cls = type(node)
        if cls is ast.Name:
            if type(node.ctx) is not ast.Load:
                counts[node.id] = counts.get(node.id, 0) + 1
            continue
        if cls is ast.Constant:
            continue
        for field in node._fields:
            value = getattr(node, field, None)
            if type(value) is list:
                pending += [item for item in value if isinstance(item, ast.AST)]
            elif isinstance(value, ast.AST):
                pending.append(value)
        if cls not in _BINDING_NODES:
            continue
        names: list[str] = []
        match node:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                names = [name]
            case ast.ClassDef(name=name):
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
