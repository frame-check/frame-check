"""Tests for frames bound by the walrus operator (`(df := ...)`)."""

import pytest
from frame_check_core.checker import Checker

HEADER = 'import pandas as pd\ndf = pd.DataFrame({"a": [1]})\n'


def messages(body: str) -> list[str]:
    return [d.message for d in Checker.check(HEADER + body).diagnostics]


@pytest.mark.parametrize(
    "body",
    [
        # Rebinding replaces the old schema
        'if (df := pd.DataFrame({"z": [1]})) is not None:\n    print(df["z"])\n',
        '(df := pd.DataFrame({"z": [1]}))\nprint(df["z"])\n',
        'print((df := df.assign(b=1))["b"], df["b"])\n',
        # Rebinding to an unknown value stops tracking
        "if (df := load()) is not None:\n    print(df['z'])\nprint(df['z'])\n",
        # A walrus in a comprehension binds in the enclosing scope, maybe never
        (
            'xs = [1 for c in cs if (df := pd.DataFrame({"z": [c]})) is not None]\n'
            'print(df["z"], df["a"])\n'
        ),
        # ... and may run many times from states that aren't followed
        'xs = [(df := df.drop(columns="a")) for c in cs]\nprint(df["a"])\n',
        # Rebound before every iteration of a while loop
        'while (df := load()) is not None:\n    print(df["z"])\nprint(df["z"])\n',
        # A walrus in a lambda binds a name local to the lambda
        'f = lambda: (df := df.drop(columns="a"))\nprint(df["a"])\n',
        # A walrus in a function binds a local name
        (
            'def f():\n    if (df := pd.DataFrame({"z": [1]})) is not None:\n'
            '        return df["z"]\nprint(df["a"])\n'
        ),
        # The target rebinds a walrus target of its value
        'df = (df := pd.DataFrame({"z": [1]})).assign(b=1)\nprint(df["b"])\n',
        'df = (df := df.assign(b=1)).drop(columns="b")\nprint(df["a"])\n',
    ],
)
def test_no_false_positive(body: str):
    assert messages(body) == []


@pytest.mark.parametrize(
    ("body", "missing"),
    [
        ('if (df := pd.DataFrame({"z": [1]})) is not None:\n    print(df["a"])\n', "a"),
        ('(df := pd.DataFrame({"z": [1]}))\nprint(df["q"])\n', "q"),
        ('print((df := df.assign(b=1))["c"])\n', "c"),
        ('print((other := pd.DataFrame({"z": [1]}))["q"])\n', "q"),
        ('print((other := pd.DataFrame({"z": [1]})).drop(columns="q"))\n', "q"),
        (
            'x = (other := pd.DataFrame({"z": [1]})).assign(b=1)\nprint(other["b"])\n',
            "b",
        ),
        ('if (df2 := df.drop(columns="q")) is not None:\n    pass\n', "q"),
        # The value, walrus included, is visited before the target is bound
        (
            (
                'df = (df := pd.DataFrame({"z": [1]})).assign(b=1)\n'
                'print(df["b"], df["z"], df["q"])\n'
            ),
            "q",
        ),
        (
            (
                'def f():\n    if (local := pd.DataFrame({"z": [1]})) is not None:\n'
                '        return local["q"]\n'
            ),
            "q",
        ),
    ],
)
def test_missing_column_reported_once(body: str, missing: str):
    found = messages(body)
    assert len(found) == 1, found
    assert repr(missing) in found[0]
