"""Tests for frames returned by functions defined in the module."""

import pytest
from frame_check_core.checker import Checker

HEADER = "import pandas as pd\n"


@pytest.mark.parametrize(
    ("body", "missing"),
    [
        ('def mk():\n    return pd.DataFrame({"q": [1]})\nd = mk()\nd["zz"]\n', "zz"),
        # Chains and reads on the call itself
        ('def mk():\n    return pd.DataFrame({"q": [1]})\nmk()["zz"]\n', "zz"),
        (
            (
                'def mk():\n    return pd.DataFrame({"q": [1]})\n'
                'mk().assign(r=1)["zz"]\n'
            ),
            "zz",
        ),
        # Arguments are fine when the result doesn't depend on them
        (
            (
                "def mk(n, path):\n"
                '    return pd.read_csv(path, usecols=["a", "b"]).head(n)\n'
                'd = mk(3, "x.csv")\nd["zz"]\n'
            ),
            "zz",
        ),
        # Steps on a local frame are followed
        (
            (
                'def mk():\n    d = pd.DataFrame({"a": [1]})\n    d["b"] = d["a"] * 2\n'
                '    return d.drop(columns="a")\nx = mk()\nx["a"]\n'
            ),
            "a",
        ),
        # A path that raises returns nothing
        (
            (
                "def mk(c):\n    if not c:\n        raise ValueError\n"
                '    return pd.DataFrame({"a": [1]})\nx = mk(1)\nx["zz"]\n'
            ),
            "zz",
        ),
        # Nested functions, and calls in function bodies
        (
            (
                'def outer():\n    def mk():\n        return pd.DataFrame({"a": [1]})\n'
                '    x = mk()\n    return x["zz"]\n'
            ),
            "zz",
        ),
        (
            (
                'def mk():\n    return pd.DataFrame({"a": [1]})\n'
                'def main():\n    x = mk()\n    return x["zz"]\n'
            ),
            "zz",
        ),
        # Functions built on other such functions
        (
            (
                'def a():\n    return pd.DataFrame({"a": [1]})\n'
                'def b():\n    return a().assign(b=1)\nx = b()\nx["zz"]\n'
            ),
            "zz",
        ),
        # The latest definition is used
        (
            (
                'def mk():\n    return pd.DataFrame({"a": [1]})\n'
                'def mk():\n    return pd.DataFrame({"zz": [1]})\nx = mk()\nx["zz"]\nx["a"]\n'
            ),
            "a",
        ),
    ],
)
def test_error_reported(body: str, missing: str):
    fc = Checker.check(HEADER + body)
    assert len(fc.diagnostics) == 1
    assert fc.diagnostics[0].message.startswith(f"Column '{missing}' does not exist")


def test_returns_are_merged():
    """Each return may run: the result has the columns of every one."""
    code = HEADER + (
        "def mk(c):\n"
        "    if c:\n"
        '        return pd.DataFrame({"a": [1]})\n'
        '    return pd.DataFrame({"b": [1]})\n'
        "d = mk(1)\n"
        'd["a"]\n'
        'd["b"]\n'
        'd["zz"]\n'
    )
    fc = Checker.check(code)
    assert set(fc.dfs["d"].columns) == {"a", "b"}
    assert len(fc.diagnostics) == 1
    assert "'zz' does not exist" in fc.diagnostics[0].message


@pytest.mark.parametrize(
    "body",
    [
        # Results built from parameters are unknown
        'def f(df):\n    return df.assign(x=1)\nd = f(pd.DataFrame({"a": [1]}))\nd["a"]\n',
        'def f(x):\n    return pd.DataFrame(x)\nd = f({"z": [1]})\nd["z"]\n',
        'def f(c):\n    return pd.DataFrame(columns=c)\nd = f(["z"])\nd["z"]\n',
        (
            'def f(c):\n    d = pd.DataFrame({"a": [1]})\n    d[c] = 1\n    return d\n'
            'x = f("z")\nx["z"]\n'
        ),
        (
            'def f(m):\n    return pd.DataFrame({"a": [1]}).rename(columns=m)\n'
            'x = f({"a": "z"})\nx["z"]\n'
        ),
        (
            'def f(o):\n    return pd.DataFrame({"a": [1]}).merge(o, on="a")\n'
            'x = f(pd.DataFrame({"a": [1], "z": [2]}))\nx["z"]\n'
        ),
        (
            'def f(o):\n    return pd.concat([pd.DataFrame({"a": [1]}), o])\n'
            'x = f(pd.DataFrame({"z": [2]}))\nx["z"]\n'
        ),
        'def f(g):\n    return pd.DataFrame({"a": [1]}).pipe(g)\nx = f(h)\nx["z"]\n',
        (
            'def f(**kw):\n    return pd.DataFrame({"a": [1]}).assign(**kw)\n'
            'x = f(z=1)\nx["z"]\n'
        ),
        # ... so are results built from enclosing frames and values, which
        # may change between the definition and the call
        (
            'base = pd.DataFrame({"a": [1]})\ndef f():\n    return base.copy()\n'
            'base["n"] = 1\nd = f()\nd["n"]\n'
        ),
        (
            'base = pd.DataFrame({"a": [1]})\ndef f():\n    x = base\n    return x\n'
            'base["n"] = 1\nd = f()\nd["n"]\n'
        ),
        (
            'C = ["a"]\ndef f():\n    return pd.DataFrame(columns=C)\nC.append("b")\n'
            'd = f()\nd["b"]\n'
        ),
        (
            'def outer():\n    base = pd.DataFrame({"a": [1]})\n'
            "    def mk():\n        return base\n"
            '    base["z"] = 1\n    d = mk()\n    d["z"]\n'
        ),
        # Any unknown or missing return value
        'def f(c):\n    if c:\n        return pd.DataFrame({"a": [1]})\nd = f(1)\nd["z"]\n',
        (
            "def f(c):\n    if c:\n        return\n"
            '    return pd.DataFrame({"a": [1]})\nd = f(1)\nd["z"]\n'
        ),
        (
            "def f(c):\n    if c:\n        return load()\n"
            '    return pd.DataFrame({"a": [1]})\nd = f(1)\nd["z"]\n'
        ),
        (
            'def f():\n    while True:\n        return pd.DataFrame({"a": [1]})\n'
            'd = f()\nd["z"]\n'
        ),
        (
            "import contextlib\ndef f():\n    with contextlib.suppress(Exception):\n"
            '        return pd.DataFrame({"a": [1]})\nd = f()\nd["z"]\n'
        ),
        # Generators, recursion
        'def f():\n    yield 1\n    return pd.DataFrame({"a": [1]})\nd = f()\nd["z"]\n',
        (
            "def f(n):\n    if n:\n        return f(n - 1)\n"
            '    return pd.DataFrame({"a": [1]})\nd = f(1)\nd["z"]\n'
        ),
        # A finally block may change the frame after the return
        (
            'def f():\n    d = pd.DataFrame({"a": [1]})\n    try:\n        return d\n'
            '    finally:\n        d["z"] = 1\nd = f()\nd["z"]\n'
        ),
        # Decorated, async functions, methods and lambdas
        (
            "import functools\n@functools.cache\n"
            'def f():\n    return pd.DataFrame({"a": [1]})\nd = f()\nd["z"]\n'
        ),
        'async def f():\n    return pd.DataFrame({"a": [1]})\nd = f()\nd["z"]\n',
        (
            'class C:\n    def f(self):\n        return pd.DataFrame({"a": [1]})\n'
            '    d = f(1)\n    d["z"]\n'
        ),
        'f = lambda: pd.DataFrame({"a": [1]})\nd = f()\nd["z"]\n',
        # Rebinding the name
        'def f():\n    return pd.DataFrame({"a": [1]})\nf = load\nd = f()\nd["z"]\n',
        'def f():\n    return pd.DataFrame({"a": [1]})\nfrom x import f\nd = f()\nd["z"]\n',
        'def f():\n    return pd.DataFrame({"a": [1]})\nclass f: pass\nd = f()\nd["z"]\n',
        'def f():\n    return pd.DataFrame({"a": [1]})\ndel f\nd = f()\nd["z"]\n',
        (
            'def f():\n    return pd.DataFrame({"a": [1]})\nif (f := g):\n    pass\n'
            'd = f()\nd["z"]\n'
        ),
        (
            'def f():\n    return pd.DataFrame({"a": [1]})\n'
            'match v:\n    case f:\n        pass\nd = f()\nd["z"]\n'
        ),
        (
            'def f():\n    return pd.DataFrame({"a": [1]})\n'
            'try:\n    pass\nexcept E as f:\n    pass\nd = f()\nd["z"]\n'
        ),
        (
            'def f():\n    return pd.DataFrame({"a": [1]})\n'
            'def h():\n    global f\n    f = other\nh()\nd = f()\nd["z"]\n'
        ),
        'def f():\n    return pd.DataFrame({"a": [1]})\n[f()["z"] for f in fs]\n',
        'def f():\n    return pd.DataFrame({"a": [1]})\ndef g(f):\n    d = f()\n    d["z"]\n',
        # Conditional definitions
        (
            'def f():\n    return pd.DataFrame({"a": [1]})\nif c:\n'
            '    def f():\n        return pd.DataFrame({"y": [1]})\nd = f()\nd["z"]\n'
        ),
        (
            'try:\n    def f():\n        return pd.DataFrame({"a": [1]})\n'
            'except E:\n    f = None\nd = f()\nd["z"]\n'
        ),
        # A function body may run after the name is rebound
        (
            'def f():\n    return pd.DataFrame({"a": [1]})\n'
            'def g():\n    d = f()\n    d["z"]\nf = other\n'
        ),
        (
            'def f():\n    return pd.DataFrame({"a": [1]})\n'
            'def g():\n    d = f()\n    d["z"]\n'
            'def f():\n    return pd.DataFrame({"z": [1]})\ng()\n'
        ),
        # Columns a nested function adds to the frame are kept
        (
            'def f():\n    d = pd.DataFrame({"a": [1]})\n'
            '    def add():\n        d["z"] = 1\n    add()\n    return d\nx = f()\nx["z"]\n'
        ),
    ],
)
def test_no_false_positive(body: str):
    fc = Checker.check(HEADER + body)
    assert [d.message for d in fc.diagnostics] == []


def test_named_index_is_kept():
    """A returned frame whose index may be named keeps that flag."""
    code = HEADER + (
        "def mk():\n"
        '    return pd.read_parquet("x.parquet", columns=["a"])\n'
        "d = mk()\n"
        'd.groupby("k")\n'
        'd.reset_index()["k"]\n'
        'mk().groupby("k")\n'
    )
    assert Checker.check(code).diagnostics == []


def test_function_without_known_result_is_not_registered():
    code = HEADER + "def f(df):\n    return df\n"
    fc = Checker.check(code)
    assert "f" not in fc._functions
