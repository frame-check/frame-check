"""Tests for aliases: names bound to the same frame (`df2 = df`)."""

import pytest
from frame_check_core.checker import Checker

HEADER = 'import pandas as pd\ndf = pd.DataFrame({"a": [1]})\n'


def messages(body: str) -> list[str]:
    return [d.message for d in Checker.check(HEADER + body).diagnostics]


@pytest.mark.parametrize(
    "body",
    [
        # In-place changes through an alias apply to every name
        'df2 = df\ndf2["b"] = 1\nprint(df["b"])\n',
        'df2 = df\ndf["b"] = 1\nprint(df2["b"])\n',
        'df2 = df\ndf2.insert(0, "b", 1)\nprint(df["b"])\n',
        'df2 = df\ndf2.loc[:, "b"] = 1\nprint(df["b"])\n',
        'df2 = df\ndf2["b"], df2["c"] = 1, 2\nprint(df["b"], df["c"])\n',
        'df2 = df\ndf2.rename(columns={"a": "b"}, inplace=True)\nprint(df["b"])\n',
        'df2 = df\ndf2.columns = ["b"]\nprint(df["b"])\n',
        'df3 = df2 = df\ndf3["b"] = 1\nprint(df["b"], df2["b"])\n',
        'x, y = df, 1\nx["b"] = 1\nprint(df["b"])\n',
        # Unknown in-place changes stop tracking every name
        "df2 = df\ndf2.columns = load()\nprint(df['b'])\n",
        "df2 = df\ndf2[key()] = 1\nprint(df['b'])\n",
        # The index named through an alias
        'df2 = df\ndf2.index.name = "k"\nprint(df.reset_index()["k"])\n',
        'df2 = df\ndf2.set_index("a", inplace=True)\nprint(df.groupby("a").sum())\n',
        # Aliases in branches and loops
        'df2 = df\nif c:\n    df2["b"] = 1\nelse:\n    df2["b"] = 2\nprint(df["b"])\n',
        'if c:\n    df2 = df\nelse:\n    df2 = df\ndf2["b"] = 1\nprint(df["b"])\n',
        (
            'df2 = df\nfor i in range(3):\n    if i:\n        print(df["b"])\n'
            '    else:\n        df2["b"] = 1\n'
        ),
        'df2 = df\nwhile c():\n    df2["b"] = 1\nprint(df["b"])\n',
        # Aliases in some branches only may or may not share changes
        (
            'df2 = df\nif c:\n    df2 = pd.DataFrame({"z": [1]})\n'
            'df2["b"] = 1\nprint(df["b"])\n'
        ),
        'if c:\n    df2 = df\nelse:\n    df2 = df.copy()\ndf2["b"] = 1\nprint(df["b"])\n',
        'out = df\nfor c in cs:\n    out = out.assign(b=1)\nout["c"] = 1\nprint(df["c"])\n',
        'if c:\n    df2 = df\ndf2["b"] = 1\nprint(df["b"])\n',
        # Aliases through try and match
        (
            'try:\n    df2 = df\n    f()\nexcept E:\n    df2["b"] = 1\n'
            '    print(df["b"])\n'
        ),
        (
            'b = pd.DataFrame({"a": [1]})\ntry:\n    df = b\n    f()\n'
            'except E:\n    df["x"] = 1\n    print(b["x"])\n'
        ),
        (
            'df2 = df\ntry:\n    f(df)\nfinally:\n    print(df2["a"])\n'
            'df2["b"] = 1\nprint(df["b"])\n'
        ),
        (
            'df2 = df\ntry:\n    df2.drop(columns="a", inplace=True)\n    f()\n'
            'except E:\n    print(df["a"])\n'
        ),
        'df2 = df\nmatch v:\n    case df2:\n        pass\ndf2["b"] = 1\nprint(df2["b"])\n',
        # Changes in a function through an alias
        'df2 = df\ndef f():\n    df2["b"] = 1\nf()\nprint(df["b"])\n',
        "df2 = df\ndef f():\n    df2.columns = load()\nf()\nprint(df['b'])\n",
        # Rebinding an alias to a new frame leaves the old one alone
        'df2 = df\ndf = df.drop(columns="a")\nprint(df2["a"])\n',
        'df2 = df\ndf = df[df["a"] > 0]\ndel df["a"]\nprint(df2["a"])\n',
        'df2 = df\ndf = df.assign(b=1)\nprint(df["b"])\n',
        (
            'df2 = df\ndf = df[df["a"] > 0].rename(columns={"a": "b"})\n'
            'print(df2["a"], df["b"])\n'
        ),
        'df2 = df\ndf = df[mask(df)].dropna()\ndel df["a"]\nprint(df2["a"])\n',
        # ... unless it may be the same object
        'df2 = df\ndf = df if c else df.dropna()\ndf["x"] = 1\nprint(df2["x"])\n',
        (
            'df2 = df\ndf = df[df["a"] > 0].rename(columns=str.upper)\n'
            'print(df["A"], df2["a"])\n'
        ),
        # Rebinding through unpacking
        'df2 = pd.DataFrame({"b": [1]})\ndf, df2 = df2, df\nprint(df["b"], df2["a"])\n',
        "df, y = load()\nprint(df['b'])\n",
        "df = other = load()\nprint(df['b'])\n",
    ],
)
def test_no_false_positive(body: str):
    assert messages(body) == []


@pytest.mark.parametrize(
    ("body", "missing"),
    [
        ('df2 = df\ndf2["b"] = 1\nprint(df["q"])\n', "q"),
        ('df2 = df\ndel df2["a"]\nprint(df["a"])\n', "a"),
        ('df2 = df\ndf2.drop(columns="a", inplace=True)\nprint(df["a"])\n', "a"),
        ('df2 = df\ndf2.pop("a")\nprint(df["a"])\n', "a"),
        ('df2 = df\ndf2.columns = ["x"]\nprint(df["a"])\n', "a"),
        ('df2 = df\nprint(df2["q"])\n', "q"),
        ('a = b = df\nb["n"] = 1\nprint(a["n"], df["n"], df["q"])\n', "q"),
        ('a = b = pd.DataFrame({"x": [1]})\nb["n"] = 1\nprint(a["n"], a["q"])\n', "q"),
        ('x, y = df, 1\nprint(x["q"])\n', "q"),
        # Aliases survive try and match
        (
            (
                'df2 = df\ntry:\n    f(df)\nexcept E:\n    print(df2["a"])\n'
                'df2["b"] = 1\nprint(df["b"], df["q"])\n'
            ),
            "q",
        ),
        (
            (
                'df2 = df\nmatch v:\n    case 1:\n        print(df2["a"])\n'
                'df2["b"] = 1\nprint(df["b"], df["q"])\n'
            ),
            "q",
        ),
        # Copies and derived frames aren't aliases
        ('df2 = df.copy()\ndf2["b"] = 1\nprint(df["b"])\n', "b"),
        ('df2 = df.assign(c=1)\ndf2["b"] = 1\nprint(df["b"])\n', "b"),
        ('df2 = df[["a"]]\ndf2["b"] = 1\nprint(df["b"])\n', "b"),
        # A rebound alias is no longer one
        (
            'df2 = df\ndf2 = pd.DataFrame({"z": [1]})\ndf2["b"] = 1\nprint(df["b"])\n',
            "b",
        ),
        ('df2 = df\ndf = df.assign(c=1)\ndf["b"] = 1\nprint(df2["b"])\n', "b"),
        # Aliases split in every branch
        (
            (
                'df2 = df\nif c:\n    df2 = pd.DataFrame({"z": [1]})\nelse:\n'
                '    df2 = pd.DataFrame({"y": [1]})\ndf2["b"] = 1\nprint(df["b"])\n'
            ),
            "b",
        ),
        # Aliases in every branch stay aliases
        ('df2 = df\nif c:\n    df2["b"] = 1\nprint(df["q"])\n', "q"),
        (
            'if c:\n    df2 = df\nelse:\n    df2 = df\ndf2["b"] = 1\nprint(df["b"], df["q"])\n',
            "q",
        ),
        (
            'df2 = df\nfor i in range(3):\n    df2["b"] = 1\nprint(df["b"], df["q"])\n',
            "q",
        ),
    ],
)
def test_missing_column_reported_once(body: str, missing: str):
    found = messages(body)
    assert len(found) == 1, found
    assert repr(missing) in found[0]


def test_aliases_share_one_tracker():
    fc = Checker.check(HEADER + "df2 = df\nx, y = df, 1\n")
    assert fc.dfs["df"] is fc.dfs["df2"] is fc.dfs["x"]
    assert "y" not in fc.dfs
