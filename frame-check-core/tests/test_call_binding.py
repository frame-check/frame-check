"""Argument binding for direct and piped calls."""

import ast

import pytest
from frame_check_core.call_binding import bind_arguments


def bind(signature: str, expression: str) -> dict[str, str] | None:
    fn = ast.parse(f"def f({signature}): pass").body[0]
    call = ast.parse(expression, mode="eval").body
    assert isinstance(fn, ast.FunctionDef) and isinstance(call, ast.Call)
    receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
    result = bind_arguments(fn, call, receiver)
    if result is None:
        return None
    return {name: ast.unparse(value) for name, value in result.items()}


@pytest.mark.parametrize(
    "expression",
    ["f(df, key='a')", "df.pipe(f, key='a')", "f(df, 'a', flag=None)"],
)
def test_defaults(expression):
    assert bind("x, /, key='b', cols=('a', 'b'), *, flag=None", expression) == {
        "x": "df",
        "key": "'a'",
        "cols": "('a', 'b')",
        "flag": "None",
    }


def test_override_nonliteral_default():
    assert bind("x=base, *, y", "f(y=right, x=left)") == {"x": "left", "y": "right"}


@pytest.mark.parametrize(
    ("signature", "expression"),
    [
        ("x, /", "f(x=df)"),
        ("x", "f(df, x=other)"),
        ("x", "f(x=df, x=other)"),
        ("x", "f(df, y=other)"),
        ("x, y", "f(df)"),
        ("x, *, y", "f(df)"),
        ("x, *, y", "f(df, other)"),
        ("x", "f(*frames)"),
        ("x", "f(**kwargs)"),
        ("*frames", "f(df)"),
        ("**kwargs", "f(x=df)"),
        ("x=base", "f()"),
        ("x, *, cols=[]", "f(df)"),
        ("x", "df.pipe()"),
        ("x", "df.pipe(f, x=other)"),
    ],
)
def test_unsupported_binding(signature, expression):
    assert bind(signature, expression) is None
