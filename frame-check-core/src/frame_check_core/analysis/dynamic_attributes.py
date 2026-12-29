"""Find attributes a module may add to frames, which aren't columns."""

import ast

# Exceptions whose handlers catch an AttributeError
_ATTRIBUTE_ERRORS = frozenset({"AttributeError", "Exception", "BaseException"})
# ... or a KeyError
KEY_ERRORS = frozenset({"KeyError", "LookupError", "Exception", "BaseException"})


def catches(expr: ast.expr | None, exceptions: frozenset[str]) -> bool:
    """
    Whether a handler type or context manager may catch one of `exceptions`:
    `except (AttributeError, KeyError)`, bare `except:`,
    `pytest.raises(AttributeError)`, `suppress(Exception)`.
    """
    if expr is None:
        return True
    return any(
        (isinstance(child, ast.Name) and child.id in exceptions)
        or (isinstance(child, ast.Attribute) and child.attr in exceptions)
        for child in ast.walk(expr)
    )


class _AnyName(set[str]):
    """Every name: `setattr(df, name, value)` may set any attribute."""

    def __contains__(self, name: object) -> bool:
        return True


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
            case ast.Call(
                func=ast.Name(id="setattr"), args=[ast.Name(id=target), name, _]
            ) if target not in ("self", "cls") and not isinstance(name, ast.Constant):
                return _AnyName()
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
                catches(h.type, _ATTRIBUTE_ERRORS) for h in node.handlers
            ):
                names.update(_attribute_names(node.body))
            case ast.With() | ast.AsyncWith() if any(
                catches(item.context_expr, _ATTRIBUTE_ERRORS) for item in node.items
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
