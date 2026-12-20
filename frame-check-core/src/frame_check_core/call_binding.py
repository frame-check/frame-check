"""Bind arguments to a local helper without executing user code."""

import ast


def _literal_default(value: ast.expr) -> bool:
    # Defaults are evaluated at definition time and reused across calls.
    # Only immutable literals are safe to evaluate again in the caller.
    return isinstance(value, ast.Constant) or (
        isinstance(value, ast.Tuple) and all(map(_literal_default, value.elts))
    )


def bind_arguments(
    fn: ast.FunctionDef, call: ast.Call, receiver: ast.expr | None = None
) -> dict[str, ast.expr] | None:
    """Map parameters to expressions, or return None for unsupported or invalid calls.

    For a pipeline, pass the original `receiver.pipe(fn, ...)` call and its
    receiver. Pandas passes the receiver in place of the function argument.
    """
    args = fn.args
    if args.vararg or args.kwarg:
        return None

    values = call.args
    if any(isinstance(value, ast.Starred) for value in values):
        return None
    if receiver is not None:
        if not values:
            return None
        values = [receiver, *values[1:]]

    positional = args.posonlyargs + args.args
    if len(values) > len(positional):
        return None
    bound = {param.arg: value for param, value in zip(positional, values)}
    by_name = {param.arg for param in args.args + args.kwonlyargs}
    for keyword in call.keywords:
        name = keyword.arg
        if name is None or name not in by_name or name in bound:
            return None
        bound[name] = keyword.value

    # Positional defaults align with the last N parameters. Keyword-only
    # defaults already include a None placeholder for each required argument.
    required = len(positional) - len(args.defaults)
    defaults = [None] * required + args.defaults + args.kw_defaults
    for param, default in zip(positional + args.kwonlyargs, defaults, strict=True):
        if param.arg not in bound:
            if default is None or not _literal_default(default):
                return None
            bound[param.arg] = default
    return bound
